"""Tests for TypePatch v1.0 product & AI-agent tooling (CLI, MCP, Go guard, C export)."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import requests

from serving.c_export import export_plan_to_c_header
from serving.cli import main as cli_main
from serving.client import HeuristicBaselineBackend
from serving.daemon import make_daemon_server
from serving.go_guard import detect_go_binary, detect_go_in_payload
from serving.mcp_server import McpHandler, make_mcp_http_server
from serving.schema import (
    BinaryPatchPlan,
    FunctionPatchRecord,
    FunctionSignature,
    NameEntry,
    StitchedStruct,
    StructField,
    StructPatch,
    TypePatchOutput,
)


def _sample_extracted_payload(tmp_path: Path) -> tuple[Path, Path]:
    bin_path = tmp_path / "demo_target.elf"
    bin_path.write_bytes(b"\x7fELF\x02\x01\x01" + b"\x00" * 128)
    ext_path = tmp_path / "demo_extracted.json"
    ext_path.write_text(
        json.dumps(
            {
                "arch": "x64",
                "abi": "sysv",
                "bitness": 64,
                "functions": [
                    {
                        "addr": "0x401000",
                        "name": "FUN_00401000",
                        "arch": "x64",
                        "abi": "sysv",
                        "bitness": 64,
                        "code": "void fn_401000(void *p0) { *(u32 *)(p0 + 0x8) = 42; }",
                        "params": ["p0"],
                        "locals": [],
                        "var_map": {"p0": "param_1"},
                        "accesses": [
                            {"base": "p0", "offset": 0, "size": 8, "raw_type": "ptr", "mode": "R"},
                            {"base": "p0", "offset": 8, "size": 4, "raw_type": "u32", "mode": "W"},
                        ],
                        "flags": ["vtable_slot_call"],
                        "graph": {
                            "callers": [],
                            "callees": [],
                            "strings": ["init widget"],
                            "caller_bindings": [],
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return bin_path, ext_path


def test_go_guard_detects_go_elf_and_allows_c_cpp(tmp_path: Path) -> None:
    go_bin = tmp_path / "go_sample"
    go_bin.write_bytes(
        b"\x7fELF" + b"\x00" * 64 + b".gopclntab\x00.go.buildinfo\x00runtime.gopanic"
    )
    res_go = detect_go_binary(go_bin)
    assert res_go.is_go is True
    assert ".gopclntab" in res_go.indicators
    assert "v1.0" in res_go.message

    cpp_bin = tmp_path / "cpp_sample"
    cpp_bin.write_bytes(b"\x7fELF" + b"\x00" * 64 + b".text\x00.rodata\x00_ZTV6Widget\x00")
    res_cpp = detect_go_binary(cpp_bin)
    assert res_cpp.is_go is False

    go_payload_res = detect_go_in_payload(
        {
            "functions": [
                {"name": "runtime.gopanic", "calls": ["runtime.morestack"]},
                {"name": "main.main", "calls": ["runtime.newobject"]},
            ]
        }
    )
    assert go_payload_res.is_go is True


def test_c_export_renders_valid_padding_and_nested_ptrs() -> None:
    plan = BinaryPatchPlan(
        arch="x64",
        abi="sysv",
        bitness=64,
        structs=[
            StitchedStruct(
                name="Node",
                size=24,
                source_bases=["0x401000:p0"],
                fields=[
                    StructField(off="0x0", sz=8, kind="vtbl", ty="void**"),
                    StructField(off="0x10", sz=8, kind="ptr", ty="Node*", ptr_to="Node"),
                ],
            )
        ],
        functions={
            "0x401000": FunctionPatchRecord(
                addr="0x401000",
                orig_name="FUN_00401000",
                confidence=0.95,
                patch=TypePatchOutput(
                    sig=FunctionSignature(ret="void", cc="__sysv", has_this=True, params=[]),
                    locals=[],
                    structs=[
                        StructPatch(
                            base="p0",
                            name="Node",
                            fields=[
                                StructField(off="0x0", sz=8, kind="vtbl", ty="void**"),
                                StructField(
                                    off="0x10", sz=8, kind="ptr", ty="Node*", ptr_to="Node"
                                ),
                            ],
                        )
                    ],
                    names=[NameEntry(id="0x10", name="next_node")],
                ),
            )
        },
        diagnostics={},
    )
    hdr = export_plan_to_c_header(plan, binary_name="test.elf")
    assert "typedef struct Node Node;" in hdr
    assert "_pad_0x8[8]" in hdr
    assert "Node *next_node;" in hdr
    assert "#endif" in hdr


def test_sweep_json_strict_stdout_stderr_and_exit_codes(
    tmp_path: Path,
    capsys: Any,
) -> None:
    # Missing file -> exit 2
    rc_missing = cli_main(["sweep", str(tmp_path / "does_not_exist"), "--json"])
    assert rc_missing == 2
    out_m = capsys.readouterr()
    assert out_m.out == ""
    assert "not found" in out_m.err.lower()

    # Go binary -> exit 4
    go_bin = tmp_path / "app.exe"
    go_bin.write_bytes(b"MZ" + b"\x00" * 64 + b".gopclntab\x00\xff Go buildinfo:")
    rc_go = cli_main(["sweep", str(go_bin), "--json"])
    assert rc_go == 4
    out_g = capsys.readouterr()
    assert out_g.out == ""
    assert "go binary detected" in out_g.err.lower()

    # Unreachable inference server -> exit 3
    bin_path, ext_path = _sample_extracted_payload(tmp_path)
    rc_srv = cli_main(
        [
            "sweep",
            str(bin_path),
            "--extracted",
            str(ext_path),
            "--backend",
            "llama",
            "--server",
            "http://127.0.0.1:59999",
            "--json",
        ]
    )
    assert rc_srv == 3
    capsys.readouterr()

    # Successful offline heuristic sweep -> exit 0 & single valid JSON on stdout
    out_dir = tmp_path / "sweep_out"
    rc_ok = cli_main(
        [
            "sweep",
            str(bin_path),
            "--extracted",
            str(ext_path),
            "--out",
            str(out_dir),
            "--backend",
            "heuristic",
            "--json",
        ]
    )
    assert rc_ok == 0
    captured = capsys.readouterr()
    parsed = json.loads(captured.out.strip())
    assert parsed["status"] == "ok"
    assert Path(parsed["header_path"]).is_file()
    assert Path(parsed["plan_path"]).is_file()


def test_serve_missing_llama_server_returns_exit_3(
    tmp_path: Path, monkeypatch: Any, capsys: Any
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", "")
    rc = cli_main(["serve", "--backend", "llama", "--server", "http://127.0.0.1:59998"])
    assert rc == 3
    err = capsys.readouterr().err
    assert "llama-server" in err.lower()
    assert "winget install" in err.lower()


def test_daemon_analyze_function_and_go_guard() -> None:
    srv = make_daemon_server("127.0.0.1", 0, HeuristicBaselineBackend(), max_workers=2)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        resp_go = requests.post(
            f"http://127.0.0.1:{port}/analyze_binary",
            json={
                "functions": [
                    {
                        "addr": "0x1",
                        "name": "runtime.gopanic",
                        "code": "void runtime_gopanic() {}",
                        "params": [],
                        "locals": [],
                        "accesses": [],
                        "calls": ["runtime.morestack"],
                    }
                ]
            },
            timeout=5,
        )
        assert resp_go.status_code == 422
        assert resp_go.json()["is_go"] is True

        resp_fn = requests.post(
            f"http://127.0.0.1:{port}/analyze_function",
            json={
                "addr": "0x402000",
                "name": "FUN_00402000",
                "arch": "x64",
                "abi": "sysv",
                "bitness": 64,
                "code": "void fn(void *p0) { *(u32*)(p0 + 0x4) = 1; }",
                "params": ["p0"],
                "locals": [],
                "accesses": [
                    {"base": "p0", "offset": 4, "size": 4, "raw_type": "u32", "mode": "W"}
                ],
            },
            timeout=5,
        )
        assert resp_fn.status_code == 200
        body = resp_fn.json()
        assert "0x402000" in body["functions"]
        assert len(body["structs"]) >= 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_mcp_handler_and_streamable_http(tmp_path: Path) -> None:
    bin_path, ext_path = _sample_extracted_payload(tmp_path)
    handler = McpHandler(backend=HeuristicBaselineBackend(), default_workers=2)

    srv = make_mcp_http_server("127.0.0.1", 0, handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        init_r = requests.post(
            f"http://127.0.0.1:{port}/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            timeout=5,
        )
        assert init_r.status_code == 200
        sid = init_r.headers.get("Mcp-Session-Id")
        assert sid
        assert init_r.json()["result"]["serverInfo"]["name"] == "typepatch"

        tools_r = requests.post(
            f"http://127.0.0.1:{port}/mcp",
            headers={"Mcp-Session-Id": sid},
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            timeout=5,
        )
        tool_names = {x["name"] for x in tools_r.json()["result"]["tools"]}
        assert {"sweep_binary", "recover_function", "get_struct", "apply_plan"} <= tool_names

        sweep_r = requests.post(
            f"http://127.0.0.1:{port}/mcp",
            headers={"Mcp-Session-Id": sid},
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "sweep_binary",
                    "arguments": {
                        "binary_path": str(bin_path),
                        "extracted_json": str(ext_path),
                        "out_dir": str(tmp_path / "mcp_out"),
                    },
                },
            },
            timeout=10,
        )
        assert sweep_r.status_code == 200
        sweep_payload = json.loads(sweep_r.json()["result"]["content"][0]["text"])
        assert sweep_payload["status"] == "ok"
        assert Path(sweep_payload["report_path"]).is_file()
        assert Path(sweep_payload["extracted_path"]).is_file()
        assert sweep_payload["after_path"] is None
        assert sweep_payload["apply_errors"] == []
        assert len(sweep_payload["structs"]) >= 1
        st_name = sweep_payload["structs"][0]["name"]

        get_r = requests.post(
            f"http://127.0.0.1:{port}/mcp",
            headers={"Mcp-Session-Id": sid},
            json={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "get_struct", "arguments": {"struct_name": st_name}},
            },
            timeout=5,
        )
        get_payload = json.loads(get_r.json()["result"]["content"][0]["text"])
        assert get_payload["struct"]["name"] == st_name
        assert f"typedef struct {st_name}" in get_payload["c_typedef"]

        rec_r = requests.post(
            f"http://127.0.0.1:{port}/mcp",
            headers={"Mcp-Session-Id": sid},
            json={
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "recover_function", "arguments": {"func_addr": "0x401000"}},
            },
            timeout=5,
        )
        rec_payload = json.loads(rec_r.json()["result"]["content"][0]["text"])
        assert rec_payload["status"] == "ok"
    finally:
        srv.shutdown()
        srv.server_close()
