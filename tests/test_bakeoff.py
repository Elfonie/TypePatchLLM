"""Tests for eval/bakeoff.py baseline prompting, JSON extraction, telemetry & dual scoring."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from eval.bakeoff import (
    BASELINE_ONE_SHOT_ASSISTANT,
    BakeoffCallRecord,
    BakeoffLlamaBackend,
    extract_json_object,
    render_h100_comparison_md,
    score_bakeoff_run,
    verify_one_shot_zero_overlap,
)
from serving.client import InferenceResult
from serving.schema import (
    AccessEntry,
    FunctionInput,
    FunctionSignature,
    StructField,
    StructPatch,
    TypePatchOutput,
)


def _sample_fn_and_gt() -> tuple[FunctionInput, dict[str, object]]:
    fn = FunctionInput(
        addr="0x401000",
        name="FUN_401000",
        arch="x64",
        abi="sysv",
        bitness=64,
        code="int FUN_401000(u64 p0) { return *(int *)p0; }",
        params=["p0"],
        locals=[],
        accesses=[AccessEntry(base="p0", offset=0, size=4, raw_type="i32", mode="R")],
    )
    gt_payload: dict[str, object] = {
        "arch": "x64",
        "abi": "sysv",
        "bitness": 64,
        "structs": {
            "Demo": {
                "name": "Demo",
                "size": 4,
                "fields": [],
                "flat_fields": [
                    {
                        "off": "0x0",
                        "offset": 0,
                        "sz": 4,
                        "kind": "data",
                        "ty": "int32_t",
                        "ptr_to": None,
                        "arr": 1,
                    }
                ],
            }
        },
        "functions": [
            {
                "rva": fn.addr,
                "demangled_name": "Demo::get_val",
                "ret": "int32_t",
                "cc": "__sysv",
                "has_this": True,
                "params": [
                    {
                        "index": 0,
                        "name": "this",
                        "ty": "Demo*",
                        "size": 8,
                        "reg_class": "int",
                        "is_ptr": True,
                        "is_this": True,
                        "points_to_struct": "Demo",
                    }
                ],
            }
        ],
    }
    return fn, gt_payload


def test_one_shot_example_validates_and_has_zero_heldout_overlap() -> None:
    patch = TypePatchOutput.model_validate_json(BASELINE_ONE_SHOT_ASSISTANT)
    assert len(patch.structs) == 3
    demo_hash = verify_one_shot_zero_overlap(Path("benchmarks/heldout_o2_cpp_200"))
    assert len(demo_hash) == 64


def test_extract_json_object_handles_think_markdown_and_prose() -> None:
    wrapped = (
        "<think>Analyzing pointer dereferences carefully...</think>\n"
        "Here is the recovered patch:\n```json\n"
        '{"sig":{"ret":"void","cc":"__sysv","has_this":true,"params":[]},'
        '"locals":[],"structs":[],"names":[]}\n```'
    )
    extracted = extract_json_object(wrapped)
    parsed = json.loads(extracted)
    assert parsed["sig"]["cc"] == "__sysv"
    assert parsed["sig"]["has_this"] is True


def test_bakeoff_backend_tracks_reasoning_tokens_and_no_heuristic_fallback() -> None:
    fn, _ = _sample_fn_and_gt()
    backend = BakeoffLlamaBackend(
        base_url="http://127.0.0.1:18080",
        model="Qwen4-35B-A3B",
        prompt_mode="baseline",
        use_grammar=False,
        chat_template_kwargs={"enable_thinking": True, "reasoning_effort": "high"},
        top_level_reasoning_effort="high",
        request_logprobs=False,
    )

    good_patch = {
        "sig": {
            "ret": "void",
            "cc": "__sysv",
            "has_this": False,
            "params": [{"id": "p0", "ty": "unknown*"}],
        },
        "locals": [],
        "structs": [
            {
                "base": "p0",
                "name": "unknown",
                "fields": [
                    {
                        "off": "0x0",
                        "sz": 4,
                        "kind": "data",
                        "ty": "int32_t",
                        "ptr_to": None,
                        "arr": 1,
                    }
                ],
            }
        ],
        "names": [],
    }
    good_resp = MagicMock()
    good_resp.status_code = 200
    good_resp.json.return_value = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "content": json.dumps(good_patch),
                    "reasoning_content": "Let us inspect *(int *)p0 carefully...",
                },
            }
        ],
        "usage": {
            "completion_tokens": 210,
            "completion_tokens_details": {"reasoning_tokens": 120},
        },
    }

    bad_resp = MagicMock()
    bad_resp.status_code = 200
    bad_resp.json.return_value = {
        "choices": [{"finish_reason": "stop", "message": {"content": "NOT_JSON_AT_ALL"}}],
        "usage": {"completion_tokens": 15},
    }

    backend.session.post = MagicMock(side_effect=[good_resp, bad_resp])

    res_ok = backend.infer_one(fn)
    assert res_ok.validation_errors == []
    rec_ok = backend.telemetry_by_addr[fn.addr]
    assert rec_ok.raw_json_valid is True
    assert rec_ok.clean_apply is True
    assert rec_ok.completion_tokens == 210
    assert rec_ok.reasoning_tokens == 120

    res_bad = backend.infer_one(fn)
    assert res_bad.validation_errors
    assert res_bad.patch.structs == []
    rec_bad = backend.telemetry_by_addr[fn.addr]
    assert rec_bad.raw_json_valid is False
    assert rec_bad.clean_apply is False


def test_score_bakeoff_run_and_render_comparison_md(tmp_path: Path) -> None:
    fn, gt_payload = _sample_fn_and_gt()
    bench_dir = tmp_path / "bench"
    bench_dir.mkdir()
    split_name = "demo_x64_sysv"
    ext_payload = {
        "arch": "x64",
        "abi": "sysv",
        "bitness": 64,
        "functions": [fn.model_dump(by_alias=True)],
    }
    (bench_dir / "ext.json").write_text(json.dumps(ext_payload), encoding="utf-8")
    (bench_dir / "gt.json").write_text(json.dumps(gt_payload), encoding="utf-8")
    manifest_payload = {
        "name": "demo_bench",
        "splits": [
            {
                "name": split_name,
                "extracted": "ext.json",
                "ground_truth": "gt.json",
                "rva_map": {},
            }
        ],
    }
    (bench_dir / "manifest.json").write_text(json.dumps(manifest_payload), encoding="utf-8")

    patch = TypePatchOutput(
        sig=FunctionSignature(ret="void", cc="__sysv", has_this=True, params=[]),
        locals=[],
        structs=[
            StructPatch(
                base="p0",
                name="AutoStruct_401000_0",
                fields=[
                    StructField(
                        off="0x0",
                        sz=4,
                        kind="data",
                        ty="int32_t",
                        ptr_to=None,
                        arr=1,
                    )
                ],
            )
        ],
        names=[],
    )
    res = InferenceResult(patch=patch, raw_json="{}", latency_s=0.5, validation_errors=[])
    rec = BakeoffCallRecord(
        addr=fn.addr,
        split=split_name,
        latency_s=0.5,
        completion_tokens=40,
        raw_json_valid=True,
        schema_valid=True,
        clean_apply=True,
    )
    out_root = tmp_path / "results"
    score_bakeoff_run(
        run_id="typepatch_v1_q4_km",
        label="TypePatch v1.0",
        bench_dir=bench_dir,
        out_dir=out_root / "typepatch_v1_q4_km",
        results_by_split={split_name: {fn.addr: res}},
        call_records_by_split={split_name: {fn.addr: rec}},
        wall_clock_s=1.0,
        gguf_disk_gib=1.16,
        peak_vram_gib=3.2,
        peak_ram_gib=0.9,
    )
    md = render_h100_comparison_md(
        out_root,
        run_order=["typepatch_v1_q4_km"],
        cu_summary={"gpu_name": "NVIDIA H100 80GB", "cu_spent": 4.2},
    )
    assert "TypePatch v1.0 (1-Pass)" in md
    assert "TypePatch v1.0 (2-Pass)" in md
    assert "NVIDIA H100 80GB" in md
