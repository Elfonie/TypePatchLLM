"""Unit tests for v2.0.1 resilience, offset handling, context overflow, and async daemon jobs."""

from __future__ import annotations

import json
import threading
import time
from unittest.mock import MagicMock

import requests

from serving.client import (
    HeuristicBaselineBackend,
    LlamaServerBackend,
    _truncate_function_for_ctx,
)
from serving.daemon import analyze_extracted_payload, make_daemon_server
from serving.go_guard import detect_go_in_payload, detect_rust_in_payload
from serving.schema import AccessEntry, FunctionInput, GraphContext
from stitcher.interprocedural import _extract_call_facts, _parse_int_offset
from stitcher.union_find import _extract_ptr_var_links


def _make_big_function(
    addr: str = "0x401000", n_accesses: int = 80, tag: str = ""
) -> FunctionInput:
    accesses = [
        AccessEntry(base=f"p{i % 2}", offset=i * 8, size=8, raw_type="u64", mode="RW")
        for i in range(n_accesses)
    ]
    strings = ([tag] if tag else []) + [f"str_{i}" for i in range(30)]
    return FunctionInput(
        addr=addr,
        name=f"FUN_{addr.removeprefix('0x')}",
        arch="x64",
        abi="sysv",
        bitness=64,
        code="u64 v0 = *(u64 *)(p0 + 0x0);\n" * 800,
        params=["p0", "p1"],
        locals=["v0"],
        accesses=accesses,
        flags=[],
        graph=GraphContext(
            callers=[f"caller_{i}" for i in range(30)],
            callees=[f"callee_{i}" for i in range(30)],
            strings=strings,
        ),
    )


def test_truncate_function_trims_code_accesses_and_graph() -> None:
    fn = _make_big_function(n_accesses=60)
    trimmed = _truncate_function_for_ctx(fn, max_code_chars=500, max_accesses=16, max_graph_items=5)
    assert len(trimmed.code) <= 600
    assert len(trimmed.accesses) == 16
    bases = {a.base for a in trimmed.accesses}
    assert bases == {"p0", "p1"}
    assert len(trimmed.graph.callers) == 5
    assert len(trimmed.graph.callees) == 5
    assert len(trimmed.graph.strings) == 5


def test_llama_backend_shrinks_and_recovers_on_context_overflow() -> None:
    fn = _make_big_function(n_accesses=70)

    resp_400 = MagicMock()
    resp_400.status_code = 400
    resp_400.text = "request (9500 tokens) exceeds the available context size (8192 tokens)"

    def _dynamic_post(url: str, json: dict, timeout: float):  # noqa: A002
        # Fail first request with 400 context overflow, succeed once trimmed to <= 48 accesses.
        if _dynamic_post.calls == 0:
            _dynamic_post.calls += 1
            return resp_400
        _dynamic_post.calls += 1
        user_msg = json["messages"][-1]["content"]
        # Ensure prompt shrank and max_tokens did not blow up upward on 400 retry.
        assert json["max_tokens"] <= 2048
        assert len(user_msg) < len(fn.code)
        # Emit valid minimal schema-compliant response matching trimmed schema fields.
        schema = json["response_format"]["json_schema"]["schema"]
        structs_out = []
        struct_items = schema["properties"]["structs"]
        prefix_structs = struct_items.get("prefixItems") or []
        if prefix_structs:
            for idx, item_schema in enumerate(prefix_structs):
                base_val = item_schema["properties"]["base"].get("const") or (
                    item_schema["properties"]["base"]["enum"][0]
                )
                fld_prefix = item_schema["properties"]["fields"].get("prefixItems") or []
                flds = [
                    {
                        "off": f_item["properties"]["off"].get("const")
                        or f_item["properties"]["off"]["enum"][0],
                        "sz": f_item["properties"]["sz"].get("const")
                        or f_item["properties"]["sz"]["enum"][0],
                        "kind": "data",
                        "ty": "uint64_t",
                        "ptr_to": None,
                        "arr": 1,
                    }
                    for f_item in fld_prefix
                ]
                structs_out.append(
                    {
                        "base": base_val,
                        "name": f"AutoStruct_401000_{idx}",
                        "fields": flds,
                    }
                )
        ok_payload = {
            "sig": {
                "ret": "void",
                "cc": "__sysv",
                "has_this": False,
                "params": [
                    {"id": "p0", "ty": "AutoStruct_401000_0*"},
                    {"id": "p1", "ty": "AutoStruct_401000_1*"},
                ],
            },
            "locals": [],
            "structs": structs_out,
            "names": [],
        }
        import json as _json

        ok_resp = MagicMock()
        ok_resp.status_code = 200
        ok_resp.text = "{}"
        ok_resp.json.return_value = {
            "choices": [{"finish_reason": "stop", "message": {"content": _json.dumps(ok_payload)}}]
        }
        return ok_resp

    _dynamic_post.calls = 0
    backend = LlamaServerBackend(max_tokens=4096, max_code_chars=12000)
    backend.session.post = _dynamic_post  # type: ignore[method-assign]

    res = backend.infer_one(fn)
    assert _dynamic_post.calls == 2
    assert not any("Inference skipped" in err for err in res.validation_errors)


def test_llama_backend_batch_isolates_persistent_context_overflow() -> None:
    fn_bad = _make_big_function(addr="0x401000", n_accesses=1, tag="BAD_OVERFLOW_FN")
    fn_good = _make_big_function(addr="0x402000", n_accesses=1, tag="GOOD_NORMAL_FN")

    valid_good = json.dumps(
        {
            "sig": {
                "ret": "void",
                "cc": "__sysv",
                "has_this": False,
                "params": [
                    {"id": "p0", "ty": "AutoStruct_402000_0*"},
                    {"id": "p1", "ty": "uint64_t"},
                ],
            },
            "locals": [],
            "structs": [
                {
                    "base": "p0",
                    "name": "AutoStruct_402000_0",
                    "fields": [
                        {
                            "off": "0x0",
                            "sz": 8,
                            "kind": "data",
                            "ty": "uint64_t",
                            "ptr_to": None,
                            "arr": 1,
                        }
                    ],
                }
            ],
            "names": [],
        }
    )

    resp_400 = MagicMock()
    resp_400.status_code = 400
    resp_400.text = "exceeds the available context size"
    resp_ok = MagicMock()
    resp_ok.status_code = 200
    resp_ok.text = "{}"
    resp_ok.json.return_value = {
        "choices": [{"finish_reason": "stop", "message": {"content": valid_good}}]
    }

    def _post(url: str, json: dict, timeout: float):  # noqa: A002
        content = json["messages"][-1]["content"]
        if "BAD_OVERFLOW_FN" in content:
            return resp_400
        return resp_ok

    backend = LlamaServerBackend(max_tokens=4096, max_code_chars=12000)
    backend.session.post = _post  # type: ignore[method-assign]

    plan, results_by_addr = analyze_extracted_payload(
        payload={
            "arch": "x64",
            "abi": "sysv",
            "bitness": 64,
            "functions": [
                fn_bad.model_dump(by_alias=True),
                fn_good.model_dump(by_alias=True),
            ],
        },
        backend=backend,
        max_workers=2,
        two_pass=False,
    )
    assert "0x401000" in results_by_addr
    assert "0x402000" in results_by_addr
    assert any("Inference skipped" in e for e in results_by_addr["0x401000"].validation_errors)
    assert results_by_addr["0x402000"].validation_errors == []
    assert plan.diagnostics["skipped_functions"] == 1
    assert plan.diagnostics["skipped_function_addrs"] == ["0x401000"]


def test_daemon_async_job_lifecycle_and_cancel() -> None:
    backend = HeuristicBaselineBackend()
    srv = make_daemon_server("127.0.0.1", 0, backend=backend, max_workers=2)
    port = int(srv.server_address[1])
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        fn = FunctionInput(
            addr="0x401000",
            name="FUN_00401000",
            arch="x64",
            abi="sysv",
            bitness=64,
            code="void fn_401000(u64 p0) { *(u32 *)(p0 + 0x8) = 1; }",
            params=["p0"],
            locals=[],
            accesses=[AccessEntry(base="p0", offset=8, size=4, raw_type="u32", mode="W")],
        )
        start = requests.post(
            f"http://127.0.0.1:{port}/analyze_binary_async",
            json={
                "arch": "x64",
                "abi": "sysv",
                "bitness": 64,
                "functions": [fn.model_dump(by_alias=True)],
            },
            timeout=5,
        )
        assert start.status_code == 202
        job_id = start.json()["job_id"]

        final_job = None
        for _ in range(50):
            poll = requests.get(f"http://127.0.0.1:{port}/jobs/{job_id}", timeout=5)
            assert poll.status_code == 200
            body = poll.json()
            if body["status"] in {"done", "error", "cancelled"}:
                final_job = body
                break
            time.sleep(0.05)

        assert final_job is not None
        assert final_job["status"] == "done"
        assert final_job["total"] == 1
        assert final_job["completed"] == 1
        assert final_job["skipped"] == 0
        assert "0x401000" in final_job["plan"]["functions"]

        # Cancel endpoint works cleanly (404 on unknown job, 200 on known job).
        missing = requests.post(f"http://127.0.0.1:{port}/jobs/doesnotexist/cancel", timeout=5)
        assert missing.status_code == 404
        cancel_known = requests.post(f"http://127.0.0.1:{port}/jobs/{job_id}/cancel", timeout=5)
        assert cancel_known.status_code == 200
    finally:
        srv.shutdown()
        srv.server_close()


def test_go_and_rust_payload_guards_read_nested_graph() -> None:
    go_payload = {
        "functions": [
            {
                "name": "main.main",
                "graph": {
                    "callees": ["runtime.morestack_noctxt"],
                    "strings": ["Go build ID: xyz"],
                },
            }
        ]
    }
    res_go = detect_go_in_payload(go_payload)
    assert res_go.is_go is True

    rust_payload = {
        "functions": [
            {
                "name": "FUN_001000",
                "graph": {
                    "callees": ["core::panicking::panic"],
                    "strings": ["/rustc/abc/library/core/src/slice.rs"],
                },
            }
        ]
    }
    assert detect_rust_in_payload(rust_payload) is True


def test_stitcher_ignores_unsigned_negative_offsets() -> None:
    assert _parse_int_offset("0xfffffffffffffff8") == -1
    assert _parse_int_offset("0xfffffff8") == -1
    assert _parse_int_offset("0x18") == 24

    fn = FunctionInput(
        addr="0x401000",
        name="FUN_00401000",
        arch="x64",
        abi="sysv",
        bitness=64,
        code=(
            "void fn_401000(u64 p0) {\n"
            "    u64 v0 = *(u64 *)(p0 + 0xfffffffffffffff8);\n"
            "    FUN_00402000(*(u64 *)(p0 + 0xfffffffffffffff8));\n"
            "    FUN_00402000(*(u64 *)(p0 + 0x10));\n"
            "}\n"
        ),
        params=["p0"],
        locals=["v0"],
        accesses=[AccessEntry(base="p0", offset=0x10, size=8, raw_type="u64", mode="R")],
    )
    callee = FunctionInput(
        addr="0x402000",
        name="FUN_00402000",
        arch="x64",
        abi="sysv",
        bitness=64,
        code="void fn_402000(u64 p0) {}",
        params=["p0"],
        locals=[],
        accesses=[],
    )
    links = _extract_ptr_var_links(fn)
    assert links == {}

    facts = _extract_call_facts([fn, callee])
    assert all(0 <= edge.offset <= 0x100000 for edge in facts.field_load_edges)
    assert [edge.offset for edge in facts.field_load_edges] == [0x10]
