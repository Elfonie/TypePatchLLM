"""CLI entrypoint (`typepatch`) for canary, daemon, and end-to-end binary auditing."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from eval.audit import generate_audit_report
from eval.benchmark import run_benchmark_eval
from serving.c_export import write_c_header
from serving.client import HeuristicBaselineBackend, LlamaServerBackend, TypePatchBackend
from serving.daemon import analyze_extracted_payload, make_daemon_server
from serving.go_guard import (
    detect_go_binary,
    detect_go_in_payload,
    detect_rust_binary,
    detect_rust_in_payload,
)
from serving.model_hub import (
    DEFAULT_HF_REPO,
    download_v1_artifacts,
    find_best_gguf,
    find_calibration_file,
    find_llama_server,
    get_cache_dir,
    llama_install_one_liner,
)

DEFAULT_MODEL_NAME = "typepatch-lfm3-1.7b-v2"


def _find_llama_server() -> Path | None:
    return find_llama_server()


def _find_best_gguf(
    explicit: Path | None = None,
    auto_download: bool = False,
) -> Path | None:
    found = find_best_gguf(explicit)
    if found is not None or explicit is not None or not auto_download:
        return found
    arts = download_v1_artifacts(download_gguf=True, download_calib=True)
    return arts.get("gguf")


def _print_llama_install_guidance(err_detail: str) -> None:
    print(f"[typepatch] Error: {err_detail}", file=sys.stderr)
    print(
        f"[typepatch] Install llama-server with one command:\n"
        f"  {llama_install_one_liner()}\n"
        "  (Windows: winget install ggml.llama.cpp | macOS: brew install llama.cpp | "
        "Linux: build from https://github.com/ggml-org/llama.cpp)\n"
        "  Download default TypePatch v1.0 model + calibration: typepatch download",
        file=sys.stderr,
    )


def _is_llama_healthy(server_url: str, timeout: float = 2.0) -> bool:
    try:
        resp = requests.get(f"{server_url.rstrip('/')}/health", timeout=timeout)
        return resp.status_code == 200
    except Exception:
        return False


def _launch_local_llama(
    server_url: str,
    gguf_path: Path | None,
    auto_download: bool = True,
    workers: int = 4,
) -> subprocess.Popen[bytes] | None:
    if _is_llama_healthy(server_url):
        return None
    llama_bin = _find_llama_server()
    if llama_bin is None:
        _print_llama_install_guidance(
            f"llama-server binary not found and {server_url} is not reachable."
        )
        raise FileNotFoundError("llama-server not found")
    try:
        model_file = _find_best_gguf(gguf_path, auto_download=auto_download)
    except Exception as exc:
        _print_llama_install_guidance(f"Failed auto-downloading model artifacts: {exc}")
        raise FileNotFoundError("GGUF auto-download failed") from exc
    if model_file is None:
        _print_llama_install_guidance(
            "No TypePatch .gguf model found locally (~/.cache/typepatch or ./models). "
            "Run: typepatch download"
        )
        raise FileNotFoundError("GGUF model not found")
    if auto_download and gguf_path is None and find_calibration_file() is None:
        with contextlib.suppress(Exception):
            download_v1_artifacts(download_gguf=False, download_calib=True)

    parsed = urlparse(server_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8080
    slots = max(1, workers)
    ctx_size = os.environ.get("TYPEPATCH_CTX_SIZE", str(min(65536, max(16384, slots * 8192))))
    cmd = [
        str(llama_bin),
        "-m",
        str(model_file),
        "--host",
        host,
        "--port",
        str(port),
        "-c",
        ctx_size,
        "-cb",
        "-np",
        str(slots),
        "-fa",
        "on",
        "--cache-reuse",
        "256",
        "--jinja",
    ]
    print(
        f"[typepatch] Launching llama-server ({model_file.name}) on {host}:{port}...",
        file=sys.stderr,
    )
    stderr_log = get_cache_dir() / "llama_server_stderr.log"
    stderr_log.parent.mkdir(parents=True, exist_ok=True)
    log_fh = stderr_log.open("wb")
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=log_fh)
    finally:
        log_fh.close()
    deadline = time.monotonic() + 45.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = ""
            with contextlib.suppress(Exception):
                tail_lines = stderr_log.read_text(encoding="utf-8", errors="replace").splitlines()
                tail = "\n".join(tail_lines[-15:])
            _print_llama_install_guidance(
                f"llama-server exited early with code {proc.returncode}."
                + (f"\nLast stderr:\n{tail}" if tail else "")
            )
            raise RuntimeError("llama-server exited prematurely")
        if _is_llama_healthy(server_url, timeout=1.0):
            return proc
        time.sleep(0.5)

    proc.terminate()
    _print_llama_install_guidance(f"Timed out waiting for {server_url}/health.")
    raise TimeoutError("llama-server health timeout")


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
    bin_names = (
        ["analyzeHeadless.bat", "analyzeHeadless"]
        if os.name == "nt"
        else ["analyzeHeadless"]
    )
    repo_root = Path(__file__).resolve().parent.parent
    candidates: list[Path] = []
    for bin_name in bin_names:
        if ghidra_home:
            candidates.append(Path(ghidra_home) / "support" / bin_name)
        for env_key in ("GHIDRA_INSTALL_DIR", "GHIDRA_HOME"):
            env_home = os.environ.get(env_key)
            if env_home:
                candidates.append(Path(env_home) / "support" / bin_name)
        which_bin = shutil.which(bin_name)
        if which_bin:
            candidates.append(Path(which_bin))
        candidates.append(repo_root / "tools" / "ghidra" / "support" / bin_name)
        candidates.append(Path.home() / ".local" / "ghidra" / "support" / bin_name)

    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "Could not locate Ghidra `analyzeHeadless`. "
        "Set GHIDRA_INSTALL_DIR or GHIDRA_HOME, or pass --ghidra-home."
    )


def _ghidra_env() -> dict[str, str]:
    env = dict(os.environ)
    repo_root = Path(__file__).resolve().parent.parent
    if os.name == "nt":
        ghidra_appdata = get_cache_dir() / "ghidra_appdata"
        ghidra_appdata.mkdir(parents=True, exist_ok=True)
        env["APPDATA"] = str(ghidra_appdata)

    local_jdk = repo_root / "tools" / "jdk-25"
    java_exe = "java.exe" if os.name == "nt" else "java"
    if (local_jdk / "bin" / java_exe).is_file():
        env["JAVA_HOME"] = str(local_jdk)
        env["PATH"] = f"{local_jdk / 'bin'}{os.pathsep}{env.get('PATH', '')}"
        return env
    if local_jdk.is_dir():
        for child in sorted(local_jdk.iterdir()):
            if child.is_dir() and (child / "bin" / java_exe).is_file():
                env["JAVA_HOME"] = str(child)
                env["PATH"] = f"{child / 'bin'}{os.pathsep}{env.get('PATH', '')}"
                return env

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
    two_pass: bool = True,
    rust_comment_only: bool = True,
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
            two_pass=two_pass,
        )
        is_rust = bool(detect_rust_binary(binary_path) or detect_rust_in_payload(extracted))
        plan.diagnostics["is_rust"] = is_rust
        plan.diagnostics["rust_comment_only"] = rust_comment_only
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
            "--rust-comment-only" if rust_comment_only else "--no-rust-comment-only",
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
    two_pass: bool = True,
    rust_comment_only: bool = True,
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
        two_pass=two_pass,
    )
    is_rust = bool(detect_rust_in_payload(extracted))
    plan.diagnostics["is_rust"] = is_rust
    plan.diagnostics["rust_comment_only"] = rust_comment_only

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
    rust_comment_only: bool = True,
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
            "--rust-comment-only" if rust_comment_only else "--no-rust-comment-only",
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

    p_download = sub.add_parser(
        "download",
        help="Download TypePatch v2.0 GGUF + calibration JSON from Hugging Face into cache",
    )
    p_download.add_argument("--repo", default=DEFAULT_HF_REPO)
    p_download.add_argument("--quant", choices=["Q4_K_M", "Q8_0"], default="Q4_K_M")
    p_download.add_argument("--out-dir", type=Path, default=None)
    p_download.add_argument("--force", action="store_true")
    p_download.add_argument("--gguf-only", action="store_true")
    p_download.add_argument("--calib-only", action="store_true")

    p_doctor = sub.add_parser(
        "doctor",
        help="Check Python env, llama-server/GPU, GGUF/calibration, Ghidra 12.2, and MCP clients",
    )
    p_doctor.add_argument("--server", default="http://127.0.0.1:8080")
    p_doctor.add_argument("--daemon-url", default="http://127.0.0.1:8765")
    p_doctor.add_argument("--ghidra-home", default=None)
    p_doctor.add_argument("--json", action="store_true", dest="json_output")

    p_setup = sub.add_parser(
        "setup",
        help="Auto-configure MCP clients (Claude Desktop/Code, Cursor, Codex, Gemini) and Ghidra",
    )
    p_setup.add_argument("--dry-run", action="store_true")
    p_setup.add_argument("--yes", "-y", action="store_true")
    p_setup.add_argument("--ghidra", default=None, help="Path to Ghidra 12.2 install directory")
    p_setup.add_argument("--port", type=int, default=8765)
    p_setup.add_argument("--server", default="http://127.0.0.1:8080")

    p_canary = sub.add_parser("canary", help="Run 1-function canary check against inference server")
    p_canary.add_argument("--backend", choices=["llama", "heuristic"], default="llama")
    p_canary.add_argument("--server", default="http://127.0.0.1:8080")
    p_canary.add_argument("--model", default=DEFAULT_MODEL_NAME)

    p_serve = sub.add_parser("serve", help="Run local HTTP daemon for Ghidra TypePatchLive")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--backend", choices=["llama", "heuristic"], default="llama")
    p_serve.add_argument("--server", default="http://127.0.0.1:8080")
    p_serve.add_argument("--model", default=DEFAULT_MODEL_NAME)
    p_serve.add_argument("--gguf", type=Path, default=None)
    p_serve.add_argument("--no-auto-llama", action="store_true")
    p_serve.add_argument("--no-download", action="store_true")
    p_serve.add_argument("--workers", type=int, default=4)
    p_serve.add_argument("--confidence-threshold", type=float, default=0.0)

    p_sweep = sub.add_parser(
        "sweep",
        help="Recover structs/types for a C/C++/Rust binary and export plan.json + C header",
    )
    p_sweep.add_argument("binary_path", type=Path)
    p_sweep.add_argument("--out", type=Path, default=None)
    p_sweep.add_argument("--json", action="store_true", dest="json_output")
    p_sweep.add_argument("--apply", action="store_true", dest="apply_changes")
    p_sweep.add_argument("--extracted", type=Path, default=None)
    p_sweep.add_argument("--min-confidence", type=float, default=0.0)
    p_sweep.add_argument("--workers", type=int, default=4)
    p_sweep.add_argument("--max-functions", type=int, default=None)
    p_sweep.add_argument("--include-all", action="store_true")
    p_sweep.add_argument("--force-go", action="store_true")
    p_sweep.add_argument(
        "--rust-comment-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Emit Rust field annotations as comments instead of mutating structs (default: on)",
    )
    p_sweep.add_argument("--no-c-header", action="store_true")
    p_sweep.add_argument(
        "--no-two-pass",
        action="store_true",
        help="Disable Pass-2 interprocedural & stitcher propagation",
    )
    p_sweep.add_argument("--backend", choices=["llama", "heuristic"], default="llama")
    p_sweep.add_argument("--server", default="http://127.0.0.1:8080")
    p_sweep.add_argument("--model", default=DEFAULT_MODEL_NAME)
    p_sweep.add_argument("--ghidra-home", default=None)

    p_mcp = sub.add_parser("mcp", help="Run TypePatch MCP server (stdio or Streamable HTTP)")
    p_mcp.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    p_mcp.add_argument("--host", default="127.0.0.1")
    p_mcp.add_argument("--port", type=int, default=8766)
    p_mcp.add_argument("--backend", choices=["llama", "heuristic"], default="llama")
    p_mcp.add_argument("--server", default="http://127.0.0.1:8080")
    p_mcp.add_argument("--model", default=DEFAULT_MODEL_NAME)
    p_mcp.add_argument("--gguf", type=Path, default=None)
    p_mcp.add_argument("--no-auto-llama", action="store_true")
    p_mcp.add_argument("--no-download", action="store_true")
    p_mcp.add_argument("--workers", type=int, default=4)

    p_run = sub.add_parser("run-binary", help="Extract, infer, stitch, apply, and audit a binary")
    p_run.add_argument("binary_path", type=Path)
    p_run.add_argument("--out", type=Path, required=True)
    p_run.add_argument("--backend", choices=["llama", "heuristic"], default="llama")
    p_run.add_argument("--server", default="http://127.0.0.1:8080")
    p_run.add_argument("--model", default=DEFAULT_MODEL_NAME)
    p_run.add_argument("--workers", type=int, default=8)
    p_run.add_argument("--min-confidence", type=float, default=0.0)
    p_run.add_argument("--max-functions", type=int, default=None)
    p_run.add_argument("--include-all", action="store_true")
    p_run.add_argument("--ghidra-home", default=None)
    p_run.add_argument("--keep-project", action="store_true")
    p_run.add_argument(
        "--rust-comment-only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    p_ext = sub.add_parser(
        "run-extracted",
        help="Run inference, Union-Find stitching, and audit on pre-extracted JSON (no Ghidra)",
    )
    p_ext.add_argument("extracted_json", type=Path)
    p_ext.add_argument("--out", type=Path, default=None)
    p_ext.add_argument("--backend", choices=["llama", "heuristic"], default="llama")
    p_ext.add_argument("--server", default="http://127.0.0.1:8080")
    p_ext.add_argument("--model", default=DEFAULT_MODEL_NAME)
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
    p_app.add_argument(
        "--rust-comment-only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    p_eval = sub.add_parser(
        "eval-benchmark",
        help="Score a backend against a ground-truth DWARF/PDB benchmark directory",
    )
    p_eval.add_argument("benchmark_dir", type=Path)
    p_eval.add_argument("--out", type=Path, required=True)
    p_eval.add_argument("--backend", choices=["llama", "heuristic"], default="llama")
    p_eval.add_argument("--server", default="http://127.0.0.1:8080")
    p_eval.add_argument("--model", default=DEFAULT_MODEL_NAME)
    p_eval.add_argument("--workers", type=int, default=8)
    p_eval.add_argument("--min-confidence", type=float, default=0.0)
    p_eval.add_argument("--label", default=None)
    p_eval.add_argument("--compare", type=Path, action="append", default=[])
    p_eval.add_argument(
        "--ghidra-roundtrip",
        action="store_true",
        help="Apply plan.json in headless Ghidra 12.2 and measure raw offset-deref elimination",
    )
    p_eval.add_argument("--ghidra-home", default=None)
    p_eval.add_argument(
        "--no-two-pass",
        action="store_true",
        help="Disable Pass-2 interprocedural & stitcher propagation",
    )

    args = parser.parse_args(argv)

    if args.command == "download":
        try:
            arts = download_v1_artifacts(
                quant=args.quant,
                dest_dir=args.out_dir,
                repo_id=args.repo,
                force=args.force,
                download_gguf=not args.calib_only,
                download_calib=not args.gguf_only,
            )
            payload = {k: str(v) for k, v in arts.items() if v is not None}
            print(json.dumps(payload, indent=2))
            return 0
        except Exception as exc:
            print(f"[typepatch] download failed: {exc}", file=sys.stderr)
            return 1

    if args.command == "doctor":
        from serving.doctor import format_doctor_report, run_doctor

        checks = run_doctor(
            daemon_url=args.daemon_url,
            llama_url=args.server,
            ghidra_home=args.ghidra_home,
        )
        has_fail = any(c.status == "fail" for c in checks)
        if args.json_output:
            print(
                json.dumps(
                    {
                        "ok": not has_fail,
                        "checks": [
                            {
                                "name": c.name,
                                "status": c.status,
                                "detail": c.detail,
                                "fix": c.fix,
                            }
                            for c in checks
                        ],
                    },
                    indent=2,
                )
            )
        else:
            print(format_doctor_report(checks))
        return 1 if has_fail else 0

    if args.command == "setup":
        from serving.setup_wizard import apply_setup_changes, format_setup_plan, plan_setup

        gh_dir = Path(args.ghidra) if args.ghidra else None
        changes, resolved_ghidra = plan_setup(
            ghidra_dir=gh_dir,
            server_url=args.server,
            allow_download=not args.dry_run,
        )
        print(format_setup_plan(changes, resolved_ghidra=resolved_ghidra))
        if args.dry_run:
            print("[typepatch] Dry-run mode: no files modified.")
            return 0
        if not changes:
            return 0
        if not args.yes:
            if not sys.stdin.isatty():
                print(
                    "[typepatch] Non-interactive stdin; pass --yes to apply setup changes.",
                    file=sys.stderr,
                )
                return 1
            ans = input("Apply these TypePatch setup changes? [y/N]: ").strip().lower()
            if ans not in {"y", "yes"}:
                print("[typepatch] Aborted by user.")
                return 0
        applied = apply_setup_changes(changes)
        for line in applied:
            print(f"[typepatch] Applied: {line}")
        if any(str(p).endswith(".zip") for p in applied):
            print(
                "[typepatch] Restart Ghidra 12.2 and enable TypePatchPlugin "
                "under File -> Configure."
            )
        return 0

    if args.command == "apply-plan":
        summary = apply_plan_pipeline(
            binary_path=args.binary_path,
            plan_path=args.plan_json,
            out_dir=args.out,
            extracted_path=args.extracted,
            min_confidence=args.min_confidence,
            ghidra_home=args.ghidra_home,
            rust_comment_only=args.rust_comment_only,
        )
        print(json.dumps(summary, indent=2))
        return 0

    backend = _build_backend(args.backend, args.server, args.model)

    if args.command == "canary":
        res = backend.run_canary()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.command == "serve":
        llama_proc: subprocess.Popen[bytes] | None = None
        if args.backend == "llama" and not _is_llama_healthy(args.server):
            if args.no_auto_llama:
                _print_llama_install_guidance(
                    f"llama-server unreachable at {args.server} (--no-auto-llama set)."
                )
                return 3
            try:
                llama_proc = _launch_local_llama(
                    args.server,
                    args.gguf,
                    auto_download=not args.no_download,
                    workers=args.workers,
                )
            except (FileNotFoundError, RuntimeError, TimeoutError):
                return 3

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
            file=sys.stderr,
            flush=True,
        )
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
            if llama_proc is not None and llama_proc.poll() is None:
                llama_proc.terminate()
                with contextlib.suppress(Exception):
                    llama_proc.wait(timeout=5)
        return 0

    if args.command == "mcp":
        from serving.mcp_server import McpHandler, make_mcp_http_server, serve_mcp_stdio

        llama_proc: subprocess.Popen[bytes] | None = None
        if (
            args.backend == "llama"
            and not _is_llama_healthy(args.server)
            and not args.no_auto_llama
        ):
            with contextlib.suppress(FileNotFoundError, RuntimeError, TimeoutError):
                llama_proc = _launch_local_llama(
                    args.server,
                    args.gguf,
                    auto_download=not args.no_download,
                    workers=args.workers,
                )

        handler = McpHandler(backend=backend, default_workers=args.workers)
        try:
            if args.transport == "stdio":
                return serve_mcp_stdio(handler)
            mcp_srv = make_mcp_http_server(args.host, args.port, handler)
            print(
                f"TypePatch MCP Streamable HTTP listening on http://{args.host}:{args.port}/mcp",
                file=sys.stderr,
                flush=True,
            )
            try:
                mcp_srv.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                mcp_srv.server_close()
            return 0
        finally:
            if llama_proc is not None and llama_proc.poll() is None:
                llama_proc.terminate()
                with contextlib.suppress(Exception):
                    llama_proc.wait(timeout=5)

    if args.command == "sweep":
        from serving.schema import BinaryPatchPlan

        bpath = args.binary_path
        ext_path = args.extracted
        if ext_path is None and not bpath.is_file():
            print(f"[typepatch] Input binary not found: {bpath}", file=sys.stderr)
            return 2
        if ext_path is not None and not ext_path.is_file():
            print(f"[typepatch] Extracted JSON not found: {ext_path}", file=sys.stderr)
            return 2

        if bpath.is_file() and not args.force_go:
            go_chk = detect_go_binary(bpath)
            if go_chk.is_go:
                print(f"[typepatch] {go_chk.message}", file=sys.stderr)
                return 4

        if ext_path is not None and not args.force_go:
            try:
                raw_ext = json.loads(ext_path.read_text(encoding="utf-8"))
                go_chk = detect_go_in_payload(raw_ext)
                if go_chk.is_go:
                    print(f"[typepatch] {go_chk.message}", file=sys.stderr)
                    return 4
            except Exception as exc:
                print(f"[typepatch] Failed reading extracted JSON: {exc}", file=sys.stderr)
                return 2

        if args.backend == "llama" and not _is_llama_healthy(args.server):
            _print_llama_install_guidance(f"Inference server unreachable at {args.server}.")
            return 3

        out_dir = args.out or (bpath.parent / f"{bpath.stem}_typepatch")
        try:
            if ext_path is not None and not args.apply_changes:
                summary = run_extracted_pipeline(
                    extracted_path=ext_path,
                    out_dir=out_dir,
                    backend=backend,
                    workers=args.workers,
                    min_confidence=args.min_confidence,
                    two_pass=not args.no_two_pass,
                    rust_comment_only=args.rust_comment_only,
                )
            elif ext_path is not None and args.apply_changes:
                summary = run_extracted_pipeline(
                    extracted_path=ext_path,
                    out_dir=out_dir,
                    backend=backend,
                    workers=args.workers,
                    min_confidence=args.min_confidence,
                    two_pass=not args.no_two_pass,
                    rust_comment_only=args.rust_comment_only,
                )
                apply_summary = apply_plan_pipeline(
                    binary_path=bpath,
                    plan_path=Path(summary["plan_path"]),
                    out_dir=out_dir,
                    extracted_path=ext_path,
                    min_confidence=args.min_confidence,
                    ghidra_home=args.ghidra_home,
                    rust_comment_only=args.rust_comment_only,
                )
                summary.update(apply_summary)
            else:
                summary = run_binary_pipeline(
                    binary_path=bpath,
                    out_dir=out_dir,
                    backend=backend,
                    workers=args.workers,
                    min_confidence=args.min_confidence,
                    max_functions=args.max_functions,
                    include_all=args.include_all,
                    ghidra_home=args.ghidra_home,
                    keep_project=args.apply_changes,
                    two_pass=not args.no_two_pass,
                    rust_comment_only=args.rust_comment_only,
                )
                if not args.apply_changes:
                    print(
                        "[typepatch] Note: Ghidra project discarded (use --apply to persist).",
                        file=sys.stderr,
                    )

            plan_path = Path(summary["plan_path"])
            plan = BinaryPatchPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
            if not args.no_c_header:
                hdr_path = write_c_header(
                    plan,
                    out_dir / "recovered_types.h",
                    binary_name=bpath.name,
                )
                summary["header_path"] = str(hdr_path)
            summary["status"] = "ok"
            summary["num_structs"] = len(plan.structs)
            summary["num_functions"] = len(plan.functions)
        except Exception as exc:
            print(f"[typepatch] sweep failed: {exc}", file=sys.stderr)
            return 5

        if args.json_output:
            sys.stdout.write(json.dumps(summary) + "\n")
        else:
            print(json.dumps(summary, indent=2))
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
            rust_comment_only=args.rust_comment_only,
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

    if args.command == "eval-benchmark":
        label = args.label or (
            f"{args.backend}:{args.model}" if args.backend == "llama" else "heuristic"
        )
        summary = run_benchmark_eval(
            benchmark_dir=args.benchmark_dir,
            out_dir=args.out,
            backend=backend,
            backend_label=label,
            workers=args.workers,
            min_confidence=args.min_confidence,
            compare_paths=args.compare,
            ghidra_roundtrip=args.ghidra_roundtrip,
            ghidra_home=args.ghidra_home,
            two_pass=not args.no_two_pass,
        )
        print(json.dumps(summary, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
