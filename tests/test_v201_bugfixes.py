"""Targeted unit tests for v2.0.1 bugfixes across serving, stitcher, and eval."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import requests

from eval.audit import generate_audit_report
from eval.bakeoff import extract_think_segment
from eval.benchmark import compute_roundtrip_deref_metrics
from eval.calibrate import classify_calibration_bucket, predict_field_prob
from eval.scorer import (
    _infer_ghidra_param_reg_classes,
    _strip_ns_from_type,
    is_valid_c_type_syntax,
    types_equivalent,
)
from serving.c_export import export_plan_to_c_header
from serving.client import HeuristicBaselineBackend, LlamaServerBackend, _default_cc
from serving.daemon import analyze_single_function_payload, make_daemon_server
from serving.doctor import run_doctor
from serving.mcp_server import McpHandler
from serving.schema import (
    AccessEntry,
    BinaryPatchPlan,
    CallerBinding,
    FunctionInput,
    FunctionPatchRecord,
    FunctionSignature,
    GraphContext,
    NameEntry,
    ParamType,
    StitchedStruct,
    StructField,
    StructPatch,
    TypePatchOutput,
    extract_field_evidence_tags,
    parse_ghidra_decl_sizes,
    validate_patch,
)
from serving.setup_wizard import apply_setup_changes, plan_setup
from stitcher.interprocedural import _iter_balanced_calls, _split_top_level_args
from stitcher.union_find import stitch_binary


def test_v2_prompt_default_and_arm64_msvc_cc() -> None:
    b_def = LlamaServerBackend(model="LFM3-1.7B", prompt_version="auto")
    assert b_def._effective_prompt_version() == "v2"
    b_v1 = LlamaServerBackend(model="typepatch-lfm3-1.7b-v1", prompt_version="auto")
    assert b_v1._effective_prompt_version() == "v1"
    assert _default_cc("msvc", "arm64", bitness=64) == "__aapcs64"


def test_setup_jsonc_codex_claude_detection_and_extension_cleanup(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    appdata = tmp_path / "appdata"
    appdata.mkdir()
    # Empty $HOME must not falsely report Claude Code as detected.
    checks = run_doctor(
        daemon_url="http://127.0.0.1:9",
        llama_url="http://127.0.0.1:9",
        search_dirs=[tmp_path],
        home_dir=home,
        appdata_dir=appdata,
    )
    mcp_chk = next(c for c in checks if c.name == "mcp_clients")
    assert mcp_chk.status == "warn"
    assert mcp_chk.detail.startswith("No ")

    # JSONC comments + trailing comma in Cursor mcp.json and commented Codex header must succeed.
    cursor_cfg = home / ".cursor" / "mcp.json"
    cursor_cfg.parent.mkdir(parents=True)
    cursor_cfg.write_text(
        '{\n  // user comment\n  "mcpServers": { "other": {"command": "echo"}, },\n}\n',
        encoding="utf-8",
    )
    codex_cfg = home / ".codex" / "config.toml"
    codex_cfg.parent.mkdir(parents=True)
    codex_cfg.write_text("# [mcp_servers.typepatch]\nmodel = 'gpt'\n", encoding="utf-8")

    # Old Ghidra extension zip gets replaced cleanly without leaving .bak inside Extensions/Ghidra/.
    fake_ghidra = tmp_path / "ghidra_12_2"
    ext_dir = fake_ghidra / "Extensions" / "Ghidra"
    ext_dir.mkdir(parents=True)
    old_zip = ext_dir / "ghidra_12.2_PUBLIC_20261201_TypePatch.zip"
    old_zip.write_bytes(b"oldzip")

    changes, _ = plan_setup(home_dir=home, appdata_dir=appdata, ghidra_dir=fake_ghidra)
    apply_setup_changes(changes, backup_tag="t201")
    cursor_after = json.loads(cursor_cfg.read_text(encoding="utf-8"))
    assert "other" in cursor_after["mcpServers"]
    assert "typepatch" in cursor_after["mcpServers"]
    assert "[mcp_servers.typepatch]" in codex_cfg.read_text(encoding="utf-8")
    assert not old_zip.is_file()
    assert not any(p.name.endswith(".bak") for p in ext_dir.iterdir())


def test_schema_weird_access_sizes_overlap_and_comment_guard() -> None:
    fn = FunctionInput(
        addr="0x401000",
        name="FUN_00401000",
        arch="x64",
        abi="sysv",
        bitness=64,
        code=(
            "/* WARNING: pointer-like * in comment */\n"
            "int fn_401000(u64 p0) {\n"
            "    return *(int *)(p0 + 0x10);\n"
            "}\n"
        ),
        params=["p0"],
        locals=[],
        accesses=[
            AccessEntry(base="p0", offset=0x0, size=10, raw_type="u8", mode="R"),
            AccessEntry(base="p0", offset=0x10, size=4, raw_type="u32", mode="R"),
        ],
    )
    res = HeuristicBaselineBackend().infer_one(fn)
    assert res.validation_errors == []

    # Returning int with a `*` in a leading block comment must not emit `ptr_ret`.
    tags = extract_field_evidence_tags(fn)
    assert "ptr_ret" not in tags[( "p0", 0x10 )]

    # 3-interval non-adjacent overlap [0,8), [2,4), [4,20) must still fail validation.
    fn_ov = FunctionInput(
        addr="0x401000",
        name="FUN_00401000",
        arch="x64",
        abi="sysv",
        bitness=64,
        code="void fn_401000(u64 p0) {}",
        params=["p0"],
        locals=[],
        accesses=[
            AccessEntry(base="p0", offset=0, size=8, raw_type="u64", mode="R"),
            AccessEntry(base="p0", offset=2, size=2, raw_type="u16", mode="R"),
            AccessEntry(base="p0", offset=4, size=8, raw_type="u64", mode="R"),
        ],
    )
    bad_patch = TypePatchOutput(
        sig=FunctionSignature(
            ret="void",
            cc="__sysv",
            has_this=False,
            params=[ParamType(id="p0", ty="S*")],
        ),
        locals=[],
        structs=[
            StructPatch(
                base="p0",
                name="S",
                fields=[
                    StructField(off="0x0", sz=8, kind="data", ty="uint64_t"),
                    StructField(off="0x2", sz=2, kind="data", ty="uint16_t"),
                    StructField(off="0x4", sz=8, kind="data", ty="uint64_t", arr=2),
                ],
            )
        ],
        names=[],
    )
    errs = validate_patch(fn_ov, bad_patch)
    assert any("overlaps" in e for e in errs)

    # LLP64 MSVC long size is 4B, even on 64-bit.
    sizes_msvc, _ = parse_ghidra_decl_sizes("void f(long p0);", 8, abi="msvc", bitness=64)
    assert sizes_msvc["p0"] == 4


def test_c_export_forward_decls_and_scoped_names() -> None:
    f0 = StructField(off="0x0", sz=8, kind="ptr", ty="ExternalObj*", ptr_to="ExternalObj")
    f1 = StructField(off="0x0", sz=8, kind="data", ty="uint64_t")
    plan = BinaryPatchPlan(
        arch="x64",
        abi="sysv",
        bitness=64,
        structs=[
            StitchedStruct(name="Player", size=16, fields=[f0], source_bases=["0x1:p0"]),
            StitchedStruct(name="Weapon", size=16, fields=[f1], source_bases=["0x1:p1"]),
        ],
        functions={
            "0x1": FunctionPatchRecord(
                addr="0x1",
                orig_name="fn_1",
                patch=TypePatchOutput(
                    sig=FunctionSignature(ret="void", cc="__sysv", has_this=False, params=[]),
                    structs=[
                        StructPatch(base="p0", name="Player", fields=[f0]),
                        StructPatch(base="p1", name="Weapon", fields=[f1]),
                    ],
                    names=[NameEntry(id="0x0", name="next_obj")],
                ),
            )
        },
    )
    hdr = export_plan_to_c_header(plan, binary_name="demo.elf")
    assert "typedef struct ExternalObj ExternalObj;" in hdr
    # Ambiguous +0x0 hint in 2-struct fn must NOT rename both Player and Weapon to next_obj.
    assert hdr.count("next_obj") == 0


def test_daemon_health_single_fn_naming_and_chunked_mcp() -> None:
    srv = make_daemon_server("127.0.0.1", 0, HeuristicBaselineBackend(), max_workers=2)
    port = int(srv.server_address[1])
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        h = requests.get(f"http://127.0.0.1:{port}/health", timeout=5)
        assert h.status_code == 200
        assert h.json()["canary"]["skipped"] is True
    finally:
        srv.shutdown()
        srv.server_close()

    plan_a, _ = analyze_single_function_payload(
        {
            "addr": "0x401000",
            "name": "FUN_00401000",
            "arch": "x64",
            "abi": "sysv",
            "bitness": 64,
            "code": "void fn_401000(u64 p0) { *(u32 *)(p0 + 0x4) = 1; }",
            "params": ["p0"],
            "accesses": [{"base": "p0", "offset": 4, "size": 4, "raw_type": "u32", "mode": "W"}],
        },
        HeuristicBaselineBackend(),
    )
    plan_b, _ = analyze_single_function_payload(
        {
            "addr": "0x402000",
            "name": "FUN_00402000",
            "arch": "x64",
            "abi": "sysv",
            "bitness": 64,
            "code": "void fn_402000(u64 p0) { *(u32 *)(p0 + 0x8) = 2; }",
            "params": ["p0"],
            "accesses": [{"base": "p0", "offset": 8, "size": 4, "raw_type": "u32", "mode": "W"}],
        },
        HeuristicBaselineBackend(),
    )
    assert plan_a.structs[0].name != plan_b.structs[0].name

    handler = McpHandler(backend=HeuristicBaselineBackend(), default_workers=1)
    missing_res = handler._call_tool("sweep_binary", {"extracted_json": "Z:/no_such_file.json"})
    assert missing_res["isError"] is True


def test_stitcher_layout_compat_multi_hop_and_call_parsing() -> None:
    # Multi-hop var chain A -> B -> C with only A and C having struct accesses.
    fn_a = FunctionInput(
        addr="0x1",
        name="FUN_00000001",
        arch="x64",
        abi="sysv",
        bitness=64,
        code="void fn_1(u64 p0) { FUN_00000002(p0); }",
        params=["p0"],
        accesses=[AccessEntry(base="p0", offset=0, size=4, raw_type="u32", mode="R")],
        graph=GraphContext(
            caller_bindings=[
                CallerBinding(caller="0x1", callee="0x2", src_var="p0", dst_param="p0")
            ]
        ),
    )
    fn_b = FunctionInput(
        addr="0x2",
        name="FUN_00000002",
        arch="x64",
        abi="sysv",
        bitness=64,
        code="void fn_2(u64 p0) { FUN_00000003(p0); }",
        params=["p0"],
        accesses=[],
        graph=GraphContext(
            caller_bindings=[
                CallerBinding(caller="0x2", callee="0x3", src_var="p0", dst_param="p0")
            ]
        ),
    )
    fn_c = FunctionInput(
        addr="0x3",
        name="FUN_00000003",
        arch="x64",
        abi="sysv",
        bitness=64,
        code="void fn_3(u64 p0) { *(u32 *)(p0 + 0x4) = 9; }",
        params=["p0"],
        accesses=[AccessEntry(base="p0", offset=4, size=4, raw_type="u32", mode="W")],
    )
    hb = HeuristicBaselineBackend()
    results = {fn.addr: hb.infer_one(fn) for fn in (fn_a, fn_b, fn_c)}
    plan = stitch_binary([fn_a, fn_b, fn_c], results, arch="x64", abi="sysv", bitness=64)
    assert len(plan.structs) == 1
    assert {f.off for f in plan.structs[0].fields} == {"0x0", "0x4"}

    calls = _iter_balanced_calls('FUN_00401000(p0, "a, b)", p1);')
    assert len(calls) == 1
    args = _split_top_level_args(calls[0][2])
    assert args == ["p0", '"a, b)"', "p1"]


def test_eval_scorer_bakeoff_benchmark_calibrate_audit_fixes() -> None:
    assert is_valid_c_type_syntax("int const*") is True
    assert is_valid_c_type_syntax("char * const") is True
    assert types_equivalent("int * const", "int *") is True
    assert _strip_ns_from_type("Foo<a::Bar>*") == "Foo<a::Bar>*"
    assert types_equivalent("Foo<a::Bar>*", "Baz<x::Bar>*") is False

    fn_empty_code = FunctionInput(
        addr="0x1",
        name="fn_1",
        arch="x64",
        abi="sysv",
        bitness=64,
        raw_signature="void fn_1(float param_1, int param_2)",
        code="",
        params=["p0", "p1"],
    )
    assert _infer_ghidra_param_reg_classes(fn_empty_code) == {"p0": "float", "p1": "int"}

    r, vis = extract_think_segment("step 1 reasoning</think>{\"a\":1}")
    assert r == "step 1 reasoning"
    assert vis == '{"a":1}'

    rt = compute_roundtrip_deref_metrics(
        {"functions": [{"addr": "0x1", "before_c": "x = *(int *)(p0 + 0x8);"}]},
        {"after_c": {"0x1": ""}, "stats": {}},
    )
    assert rt["roundtrip_redecompiled_fns"] == 0
    assert rt["roundtrip_after_raw_derefs"] == 1

    b_m = classify_calibration_bucket("lua_mips32", {"arch": "mips32", "bitness": 32})
    assert b_m == "mips32"
    b_p = classify_calibration_bucket("zlib_ppc32", {"arch": "ppc32", "bitness": 32})
    assert b_p == "ppc32"
    b_r = classify_calibration_bucket("json_riscv32", {"arch": "riscv32", "bitness": 32})
    assert b_r == "riscv"
    prob = predict_field_prob(
        {"field_mean_logprob": -0.2},
        {"weights": [1.0, 2.0, 3.0], "feat_mean": [0.0], "feat_std": [1.0]},
    )
    assert 0.0 <= prob <= 1.0

    # audit.py case-insensitive after_c lookup
    md = generate_audit_report(
        {
            "functions": [
                {
                    "addr": "0x4010A0",
                    "name": "fn",
                    "arch": "x64",
                    "abi": "sysv",
                    "code": "void fn() {}",
                }
            ]
        },
        BinaryPatchPlan(arch="x64", abi="sysv", bitness=64),
        {"after_c": {"0x4010a0": "void fn_after() {}"}, "stats": {}},
        {},
    )
    assert "void fn_after()" in md


def test_post_review_regression_fixes(tmp_path: Path) -> None:
    plan = BinaryPatchPlan(
        arch="x64",
        abi="sysv",
        bitness=64,
        structs=[
            StitchedStruct(
                name="SampleStruct",
                size=32,
                fields=[
                    StructField(off="0x0", sz=12, kind="data", ty="", arr=2),
                    StructField(off="0x18", sz=8, kind="ptr", ty="unknown**", arr=1),
                ],
                source_functions=["0x1"],
            )
        ],
    )
    hdr = export_plan_to_c_header(plan, binary_name="sample")
    assert "uint8_t field_0x0[24];" in hdr
    assert "void **field_0x18;" in hdr

    home = tmp_path / "home"
    codex_cfg = home / ".codex" / "config.toml"
    codex_cfg.parent.mkdir(parents=True)
    codex_cfg.write_text(
        '[mcp_servers.typepatch]\ncommand = "old"\nargs = []\n'
        '[mcp_servers.other] # note\ncommand = "keep"\n',
        encoding="utf-8",
    )

    fake_ghidra = tmp_path / "ghidra_12_2"
    ext_dir = fake_ghidra / "Extensions" / "Ghidra"
    ext_dir.mkdir(parents=True)
    dir_marker = ext_dir / "TypePatch_backup_dir"
    dir_marker.mkdir()

    changes, _ = plan_setup(
        home_dir=home,
        appdata_dir=tmp_path / "appdata",
        ghidra_dir=fake_ghidra,
        allow_download=False,
    )
    apply_setup_changes(changes)
    updated_toml = codex_cfg.read_text(encoding="utf-8")
    assert '[mcp_servers.other] # note\ncommand = "keep"' in updated_toml
    assert dir_marker.is_dir()
