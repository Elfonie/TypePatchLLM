"""CLI entrypoint (`typepatch`) for canary, daemon, and end-to-end binary auditing."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from eval.audit import generate_audit_report
from serving.client import HeuristicBaselineBackend, LlamaServerBackend, TypePatchBackend
from serving.daemon import analyze_extracted_payload, make_daemon_server


def _build_backend(
    backend_name: str,
    server_url: str,
    model: str,
) -> TypePatchBackend:
    if backend_name == "heuristic":
        return HeuristicBaselineBackend()
    if backend_name == "llama":
        return LlamaServerBackend(base_url=server_url, model=model)
    raise ValueError(f"Unsupported backend {backend_name!r}; expected 'llama' or 'heuristic'")


def _find_analyze_headless(ghidra_home: str | None = None) -> Path:
    candidates: list[Path] = []
    if ghidra_home:
        candidates.append(Path(ghidra_home) / "support" / "analyzeHeadless")
    env_home = os.environ.get("GHIDRA_HOME")
    if env_home:
        candidates.append(Path(env_home) / "support" / "analyzeHeadless")
    which_bin = shutil.which("analyzeHeadless")
    if which_bin:
        candidates.append(Path(which_bin))
    candidates.append(Path.home() / ".local" / "ghidra" / "support" / "analyzeHeadless")

    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "Could not locate Ghidra `analyzeHeadless`. Set GHIDRA_HOME or pass --ghidra-home."
    )


def _ghidra_env() -> dict[str, str]:
    env = dict(os.environ)
    jdk25 = Path("/usr/lib/jvm/java-25-openjdk-amd64")
    if jdk25.is_dir():
        cur_java = env.get("JAVA_HOME", "")
        if not cur_java or "java-25" not in cur_java:
            env["JAVA_HOME"] = str(jdk25)
    return env


def _default_scripts_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "plugins" / "ghidra"


def run_binary_pipeline(
    binary_path: Path,
    out_dir: Path,
    backend: TypePatchBackend,
    workers: int = 8,
    min_confidence: float = 0.0,
    max_functions: int | None = None,
    include_all: bool = False,
    ghidra_home: str | None = None,
    keep_project: bool = False,
) -> dict[str, Any]:
    """Run full Ghidra extract -> infer -> Union-Find stitch -> Ghidra apply -> audit report."""
    binary_path = binary_path.resolve()
    if not binary_path.is_file():
        raise FileNotFoundError(f"Binary not found: {binary_path}")

    analyze_headless = _find_analyze_headless(ghidra_home)
    scripts_dir = _default_scripts_dir()
    if not scripts_dir.is_dir():
        raise FileNotFoundError(f"Ghidra script directory missing: {scripts_dir}")

    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    extracted_path = out_dir / "extracted.json"
    plan_path = out_dir / "plan.json"
    after_path = out_dir / "after.json"
    report_path = out_dir / "report.md"
    proj_dir = out_dir / "ghidra_proj"
    proj_name = "tp_proj"

    shutil.rmtree(proj_dir, ignore_errors=True)
    proj_dir.mkdir(parents=True, exist_ok=True)
    env = _ghidra_env()

    try:
        extract_args = [str(extracted_path)]
        if max_functions is not None:
            extract_args.extend(["--max-functions", str(max_functions)])
        if include_all:
            extract_args.append("--include-all")

        cmd_extract = [
            str(analyze_headless),
            str(proj_dir),
            proj_name,
            "-import",
            str(binary_path),
            "-overwrite",
            "-scriptPath",
            str(scripts_dir),
            "-postScript",
            "TypePatchExtract.java",
            *extract_args,
        ]
        res_ext = subprocess.run(cmd_extract, env=env, text=True, capture_output=True)
        if res_ext.returncode != 0 or not extracted_path.is_file():
            raise RuntimeError(
                f"TypePatchExtract failed (exit={res_ext.returncode}):\n"
                f"STDOUT:\n{res_ext.stdout[-2500:]}\nSTDERR:\n{res_ext.stderr[-2500:]}"
            )

        extracted = json.loads(extracted_path.read_text(encoding="utf-8"))
        plan, results_by_addr = analyze_extracted_payload(
            payload=extracted,
            backend=backend,
            max_workers=workers,
            confidence_threshold=min_confidence,
        )
        plan_path.write_text(
            json.dumps(plan.model_dump(mode="json"), indent=2),
            encoding="utf-8",
        )

        cmd_apply = [
            str(analyze_headless),
            str(proj_dir),
            proj_name,
            "-process",
            binary_path.name,
            "-noanalysis",
            "-scriptPath",
            str(scripts_dir),
            "-postScript",
            "TypePatchApply.java",
            str(plan_path),
            str(after_path),
            "--min-confidence",
            str(min_confidence),
        ]
        res_app = subprocess.run(cmd_apply, env=env, text=True, capture_output=True)
        if res_app.returncode != 0 or not after_path.is_file():
            raise RuntimeError(
                f"TypePatchApply failed (exit={res_app.returncode}):\n"
                f"STDOUT:\n{res_app.stdout[-2500:]}\nSTDERR:\n{res_app.stderr[-2500:]}"
            )

        after_data = json.loads(after_path.read_text(encoding="utf-8"))
        report_md = generate_audit_report(extracted, plan, after_data, results_by_addr)
        report_path.write_text(report_md, encoding="utf-8")

        return {
            "extracted_path": str(extracted_path),
            "plan_path": str(plan_path),
            "after_path": str(after_path),
            "report_path": str(report_path),
            "diagnostics": plan.diagnostics,
            "apply_stats": after_data.get("stats", {}),
        }
    finally:
        if not keep_project:
            shutil.rmtree(proj_dir, ignore_errors=True)


def run_extracted_pipeline(
    extracted_path: Path,
    out_dir: Path,
    backend: TypePatchBackend,
    workers: int = 8,
    min_confidence: float = 0.0,
) -> dict[str, Any]:
    """Run inference + Union-Find stitching + Markdown audit on pre-extracted JSON (no Ghidra)."""
    extracted_path = extracted_path.resolve()
    if not extracted_path.is_file():
        raise FileNotFoundError(f"Extracted JSON not found: {extracted_path}")

    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    extracted = json.loads(extracted_path.read_text(encoding="utf-8"))
    plan, results_by_addr = analyze_extracted_payload(
        payload=extracted,
        backend=backend,
        max_workers=workers,
        confidence_threshold=min_confidence,
    )

    plan_path = out_dir / "plan.json"
    raw_results_path = out_dir / "raw_results.json"
    report_path = out_dir / "report.md"

    plan_path.write_text(
        json.dumps(plan.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )
    raw_results_path.write_text(
        json.dumps(
            {addr: res.model_dump(mode="json") for addr, res in results_by_addr.items()},
            indent=2,
        ),
        encoding="utf-8",
    )
    report_md = generate_audit_report(extracted, plan, None, results_by_addr)
    report_path.write_text(report_md, encoding="utf-8")

    return {
        "extracted_path": str(extracted_path),
        "plan_path": str(plan_path),
        "raw_results_path": str(raw_results_path),
        "report_path": str(report_path),
        "diagnostics": plan.diagnostics,
        "stitched_structs": [
            {
                "name": st.name,
                "size": st.size,
                "fields": [f"{f.off}:{f.ty}" for f in st.fields],
            }
            for st in plan.structs
        ],
    }


def apply_plan_pipeline(
    binary_path: Path,
    plan_path: Path,
    out_dir: Path,
    extracted_path: Path | None = None,
    min_confidence: float = 0.0,
    ghidra_home: str | None = None,
) -> dict[str, Any]:
    """Apply an existing plan.json to a binary via Ghidra headless and emit after.json/report.md."""
    from serving.schema import BinaryPatchPlan

    binary_path = binary_path.resolve()
    plan_path = plan_path.resolve()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    analyze_headless = _find_analyze_headless(ghidra_home)
    scripts_dir = _default_scripts_dir()
    after_path = out_dir / "after.json"
    proj_dir = out_dir / "ghidra_proj"
    shutil.rmtree(proj_dir, ignore_errors=True)
    proj_dir.mkdir(parents=True, exist_ok=True)
    env = _ghidra_env()

    try:
        cmd_apply = [
            str(analyze_headless),
            str(proj_dir),
            "tp_apply",
            "-import",
            str(binary_path),
            "-overwrite",
            "-deleteProject",
            "-scriptPath",
            str(scripts_dir),
            "-postScript",
            "TypePatchApply.java",
            str(plan_path),
            str(after_path),
            "--min-confidence",
            str(min_confidence),
        ]
        res = subprocess.run(cmd_apply, env=env, text=True, capture_output=True)
        if res.returncode != 0 or not after_path.is_file():
            raise RuntimeError(
                f"TypePatchApply failed (exit={res.returncode}):\n"
                f"STDOUT:\n{res.stdout[-2500:]}\nSTDERR:\n{res.stderr[-2500:]}"
            )
        after_data = json.loads(after_path.read_text(encoding="utf-8"))
        out: dict[str, Any] = {
            "after_path": str(after_path),
            "apply_stats": after_data.get("stats", {}),
        }
        if extracted_path is not None:
            extracted = json.loads(extracted_path.resolve().read_text(encoding="utf-8"))
            plan = BinaryPatchPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
            report_path = out_dir / "report.md"
            report_path.write_text(
                generate_audit_report(extracted, plan, after_data, {}),
                encoding="utf-8",
            )
            out["report_path"] = str(report_path)
        return out
    finally:
        shutil.rmtree(proj_dir, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="typepatch", description="TypePatch neuro-symbolic CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_canary = sub.add_parser("canary", help="Run 1-function canary check against inference server")
    p_canary.add_argument("--backend", choices=["llama", "heuristic"], default="llama")
    p_canary.add_argument("--server", default="http://127.0.0.1:8080")
    p_canary.add_argument("--model", default="LFM3-1.7B")

    p_serve = sub.add_parser("serve", help="Run local HTTP daemon for Ghidra TypePatchLive")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--backend", choices=["llama", "heuristic"], default="llama")
    p_serve.add_argument("--server", default="http://127.0.0.1:8080")
    p_serve.add_argument("--model", default="LFM3-1.7B")
    p_serve.add_argument("--workers", type=int, default=8)
    p_serve.add_argument("--confidence-threshold", type=float, default=0.0)

    p_run = sub.add_parser("run-binary", help="Extract, infer, stitch, apply, and audit a binary")
    p_run.add_argument("binary_path", type=Path)
    p_run.add_argument("--out", type=Path, required=True)
    p_run.add_argument("--backend", choices=["llama", "heuristic"], default="llama")
    p_run.add_argument("--server", default="http://127.0.0.1:8080")
    p_run.add_argument("--model", default="LFM3-1.7B")
    p_run.add_argument("--workers", type=int, default=8)
    p_run.add_argument("--min-confidence", type=float, default=0.0)
    p_run.add_argument("--max-functions", type=int, default=None)
    p_run.add_argument("--include-all", action="store_true")
    p_run.add_argument("--ghidra-home", default=None)
    p_run.add_argument("--keep-project", action="store_true")

    p_ext = sub.add_parser(
        "run-extracted",
        help="Run inference, Union-Find stitching, and audit on pre-extracted JSON (no Ghidra)",
    )
    p_ext.add_argument("extracted_json", type=Path)
    p_ext.add_argument("--out", type=Path, default=None)
    p_ext.add_argument("--backend", choices=["llama", "heuristic"], default="llama")
    p_ext.add_argument("--server", default="http://127.0.0.1:8080")
    p_ext.add_argument("--model", default="LFM3-1.7B")
    p_ext.add_argument("--workers", type=int, default=8)
    p_ext.add_argument("--min-confidence", type=float, default=0.0)

    p_app = sub.add_parser(
        "apply-plan",
        help="Apply a precomputed plan.json to a binary via Ghidra headless",
    )
    p_app.add_argument("binary_path", type=Path)
    p_app.add_argument("plan_json", type=Path)
    p_app.add_argument("--out", type=Path, required=True)
    p_app.add_argument("--extracted", type=Path, default=None)
    p_app.add_argument("--min-confidence", type=float, default=0.0)
    p_app.add_argument("--ghidra-home", default=None)

    args = parser.parse_args(argv)

    if args.command == "apply-plan":
        summary = apply_plan_pipeline(
            binary_path=args.binary_path,
            plan_path=args.plan_json,
            out_dir=args.out,
            extracted_path=args.extracted,
            min_confidence=args.min_confidence,
            ghidra_home=args.ghidra_home,
        )
        print(json.dumps(summary, indent=2))
        return 0

    backend = _build_backend(args.backend, args.server, args.model)

    if args.command == "canary":
        res = backend.run_canary()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.command == "serve":
        srv = make_daemon_server(
            host=args.host,
            port=args.port,
            backend=backend,
            max_workers=args.workers,
            confidence_threshold=args.confidence_threshold,
        )
        print(
            f"TypePatch daemon listening on http://{args.host}:{args.port} "
            f"(backend={args.backend}, server={args.server}, workers={args.workers})",
            flush=True,
        )
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
        return 0

    if args.command == "run-binary":
        summary = run_binary_pipeline(
            binary_path=args.binary_path,
            out_dir=args.out,
            backend=backend,
            workers=args.workers,
            min_confidence=args.min_confidence,
            max_functions=args.max_functions,
            include_all=args.include_all,
            ghidra_home=args.ghidra_home,
            keep_project=args.keep_project,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "run-extracted":
        out_dir = args.out or (Path("runs") / args.extracted_json.stem)
        summary = run_extracted_pipeline(
            extracted_path=args.extracted_json,
            out_dir=out_dir,
            backend=backend,
            workers=args.workers,
            min_confidence=args.min_confidence,
        )
        print(json.dumps(summary, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
