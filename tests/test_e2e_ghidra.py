"""End-to-end tests running Ghidra 12.2, dynamic llguidance schemas, daemon, and stitcher."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
from pathlib import Path

import pytest
import requests

from serving.cli import (
    _default_scripts_dir,
    _find_analyze_headless,
    _ghidra_env,
    run_binary_pipeline,
)
from serving.client import HeuristicBaselineBackend
from serving.daemon import make_daemon_server
from serving.schema import (
    BinaryPatchPlan,
    FunctionInput,
    build_dynamic_json_schema,
    compile_llguidance_grammar,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_CPP = REPO_ROOT / "examples" / "game_entity.cpp"


def test_e2e_stripped_elf_ghidra_and_daemon(tmp_path: Path) -> None:
    bin_path = tmp_path / "game_entity_stripped"
    subprocess.run(
        ["g++", "-O2", "-s", str(FIXTURE_CPP), "-o", str(bin_path)],
        check=True,
    )

    out_dir = tmp_path / "run_out"
    backend = HeuristicBaselineBackend()
    summary = run_binary_pipeline(
        binary_path=bin_path,
        out_dir=out_dir,
        backend=backend,
        workers=4,
    )

    extracted_path = Path(summary["extracted_path"])
    plan_path = Path(summary["plan_path"])
    after_path = Path(summary["after_path"])
    report_path = Path(summary["report_path"])

    assert extracted_path.is_file()
    assert plan_path.is_file()
    assert after_path.is_file()
    assert report_path.is_file()

    extracted = json.loads(extracted_path.read_text(encoding="utf-8"))
    assert extracted["arch"] == "x64"
    assert extracted["abi"] == "sysv"
    assert extracted["bitness"] == 64

    functions = [FunctionInput.model_validate(item) for item in extracted["functions"]]
    fns_with_accesses = [fn for fn in functions if len(fn.accesses) > 0]
    assert len(fns_with_accesses) >= 4

    # Every extracted function must produce a valid llguidance grammar.
    for fn in functions:
        schema = build_dynamic_json_schema(fn)
        grammar = compile_llguidance_grammar(schema)
        assert len(grammar) > 20

    apply_stats = summary["apply_stats"]
    assert apply_stats["errors"] == []
    assert apply_stats["applied_structs"] >= 3
    assert apply_stats["applied_functions"] >= 4

    after_data = json.loads(after_path.read_text(encoding="utf-8"))
    after_c_all = "\n".join(after_data["after_c"].values())
    assert "->field_" in after_c_all or "->vptr[" in after_c_all

    report_md = report_path.read_text(encoding="utf-8")
    assert "# TypePatch Binary Audit Report" in report_md
    assert "## 3. Before vs. After Decompilation" in report_md

    # Verify local HTTP daemon /health and /analyze_binary against real extracted JSON.
    server = make_daemon_server(
        host="127.0.0.1",
        port=0,
        backend=backend,
        max_workers=2,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        health = requests.get(f"http://127.0.0.1:{port}/health", timeout=10)
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        resp = requests.post(
            f"http://127.0.0.1:{port}/analyze_binary",
            json=extracted,
            timeout=30,
        )
        assert resp.status_code == 200
        daemon_plan = BinaryPatchPlan.model_validate(resp.json())
        assert len(daemon_plan.structs) >= 3
        assert len(daemon_plan.functions) == len(functions)
    finally:
        server.shutdown()
        server.server_close()


def test_ghidra_extract_windows_msvc_pe(tmp_path: Path) -> None:
    xwin_dir = Path(os.environ.get("XWIN_DIR", str(Path.home() / ".local" / "xwin")))
    clang_cl = shutil.which("clang-cl")
    if not clang_cl or not (xwin_dir / "crt" / "include").is_dir():
        pytest.skip("clang-cl or XWIN_DIR Windows SDK not installed")

    exe_path = tmp_path / "game_entity.exe"
    subprocess.run(
        [
            clang_cl,
            "--target=x86_64-pc-windows-msvc",
            "-fuse-ld=lld",
            "/O2",
            "/std:c++17",
            "/EHsc",
            "/D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH",
            "/imsvc",
            str(xwin_dir / "crt" / "include"),
            "/imsvc",
            str(xwin_dir / "sdk" / "include" / "ucrt"),
            "/imsvc",
            str(xwin_dir / "sdk" / "include" / "um"),
            "/imsvc",
            str(xwin_dir / "sdk" / "include" / "shared"),
            str(FIXTURE_CPP),
            f"/Fe:{exe_path}",
            "/link",
            f"/libpath:{xwin_dir / 'crt' / 'lib' / 'x86_64'}",
            f"/libpath:{xwin_dir / 'sdk' / 'lib' / 'ucrt' / 'x86_64'}",
            f"/libpath:{xwin_dir / 'sdk' / 'lib' / 'um' / 'x86_64'}",
        ],
        check=True,
    )

    analyze_headless = _find_analyze_headless()
    scripts_dir = _default_scripts_dir()
    proj_dir = tmp_path / "pe_proj"
    proj_dir.mkdir(parents=True, exist_ok=True)
    extracted_path = tmp_path / "pe_extracted.json"

    try:
        res = subprocess.run(
            [
                str(analyze_headless),
                str(proj_dir),
                "pe_smoke",
                "-import",
                str(exe_path),
                "-overwrite",
                "-deleteProject",
                "-scriptPath",
                str(scripts_dir),
                "-postScript",
                "TypePatchExtract.java",
                str(extracted_path),
                "--max-functions",
                "25",
            ],
            env=_ghidra_env(),
            text=True,
            capture_output=True,
            check=True,
        )
        assert extracted_path.is_file(), res.stdout
        pe_extracted = json.loads(extracted_path.read_text(encoding="utf-8"))
        assert pe_extracted["arch"] == "x64"
        assert pe_extracted["abi"] == "msvc"
        assert pe_extracted["bitness"] == 64
        assert len(pe_extracted["functions"]) >= 1
    finally:
        shutil.rmtree(proj_dir, ignore_errors=True)


def test_cli_run_extracted_fixture(tmp_path: Path) -> None:
    from serving.cli import main as cli_main

    fixture = REPO_ROOT / "examples" / "extracted_game_entity.json"
    assert fixture.is_file()

    out_dir = tmp_path / "run_ext"
    rc = cli_main(
        [
            "run-extracted",
            str(fixture),
            "--out",
            str(out_dir),
            "--backend",
            "heuristic",
        ]
    )
    assert rc == 0
    assert (out_dir / "plan.json").is_file()
    assert (out_dir / "raw_results.json").is_file()
    assert (out_dir / "report.md").is_file()

    report_text = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "Predicted Patch JSON" in report_text
    plan = BinaryPatchPlan.model_validate_json((out_dir / "plan.json").read_text(encoding="utf-8"))
    assert len(plan.structs) >= 3
    assert plan.diagnostics["clean_apply_candidates"] == len(plan.functions)
