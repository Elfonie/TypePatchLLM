"""Unit tests for compiler-verified SFT target synthesis."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest

from data_factory.synthesize_sft import (
    _balance_train_records,
    build_sft_dataset,
    compute_field_observability,
    synthesize_function_target,
)
from serving.schema import (
    AccessEntry,
    FunctionInput,
    GraphContext,
    TypePatchOutput,
    build_dynamic_json_schema,
    validate_patch,
)


def test_synthesize_target_grounding_and_evidence_gating() -> None:
    # Clue-free function with vtable + pointer + float accesses: should emit "unknown" names,
    # exact vtbl at +0x0, ptr at +0x10, and data float at +0x8.
    fn_clue_free = FunctionInput(
        addr="0x14001000",
        name="FUN_14001000",
        arch="x64",
        abi="msvc",
        bitness=64,
        raw_signature="void FUN_14001000(longlong param_1, longlong param_2);",
        code=(
            "void fn_14001000(longlong p0, longlong p1) {\n"
            "  longlong v0;\n"
            "  *(f32 *)(p0 + 0x8) = 1.0f;\n"
            "  v0 = *(longlong *)(p0 + 0x10);\n"
            "  *(u32 *)(v0 + 0x4) = 5;\n"
            "  (**(code **)(*(u64 *)p0 + 0x0))(p0);\n"
            "}"
        ),
        params=["p0", "p1"],
        locals=["v0", "v1"],
        accesses=[
            AccessEntry(base="p0", offset=0x0, size=8, raw_type="u64", mode="R"),
            AccessEntry(base="p0", offset=0x8, size=4, raw_type="f32", mode="W"),
            AccessEntry(base="p0", offset=0x10, size=8, raw_type="u64", mode="R"),
            AccessEntry(base="v0", offset=0x4, size=4, raw_type="u32", mode="W"),
        ],
        flags=["vtable_slot_call"],
        graph=GraphContext(),
    )

    gt_structs = {
        "Node": {
            "name": "Node",
            "size": 24,
            "fields": [],
            "flat_fields": [
                {
                    "off": "0x0",
                    "offset": 0,
                    "sz": 8,
                    "kind": "vtbl",
                    "ty": "void**",
                    "ptr_to": None,
                    "arr": 1,
                    "name": "vptr",
                },
                {
                    "off": "0x8",
                    "offset": 8,
                    "sz": 4,
                    "kind": "data",
                    "ty": "float",
                    "ptr_to": None,
                    "arr": 1,
                    "name": "weight",
                },
                {
                    "off": "0x10",
                    "offset": 16,
                    "sz": 8,
                    "kind": "ptr",
                    "ty": "Child*",
                    "ptr_to": "Child",
                    "arr": 1,
                    "name": "child",
                },
            ],
        },
        "Child": {
            "name": "Child",
            "size": 16,
            "fields": [],
            "flat_fields": [
                {
                    "off": "0x4",
                    "offset": 4,
                    "sz": 4,
                    "kind": "data",
                    "ty": "uint32_t",
                    "ptr_to": None,
                    "arr": 1,
                    "name": "count",
                },
            ],
        },
    }
    gt_fn = {
        "rva": "0x1000",
        "demangled_name": "Node::reset()",
        "ret": "void",
        "cc": "__fastcall",
        "has_this": True,
        "params": [
            {
                "index": 0,
                "name": "this",
                "ty": "Node*",
                "size": 8,
                "reg_class": "int",
                "is_ptr": True,
                "is_this": True,
                "points_to_struct": "Node",
            },
            {
                "index": 1,
                "name": "extra",
                "ty": "int",
                "size": 4,
                "reg_class": "int",
                "is_ptr": False,
                "is_this": False,
                "points_to_struct": None,
            },
        ],
    }

    target = synthesize_function_target(fn_clue_free, gt_fn, gt_structs, abi="msvc", bitness=64)
    assert target is not None
    schema = build_dynamic_json_schema(fn_clue_free)
    jsonschema.validate(instance=target, schema=schema)
    patch = TypePatchOutput.model_validate(target)
    assert validate_patch(fn_clue_free, patch) == []

    assert target["sig"]["cc"] == "__fastcall"
    assert target["sig"]["has_this"] is True
    assert target["names"] == []  # clue-free locked empty names

    p0_struct = next(s for s in target["structs"] if s["base"] == "p0")
    assert p0_struct["name"] == "AutoStruct_14001000_0"
    kinds = {f["off"]: f["kind"] for f in p0_struct["fields"]}
    assert kinds == {"0x0": "vtbl", "0x8": "data", "0x10": "ptr"}
    # Non-struct scalar local v1 must be omitted while struct-base local v0 is preserved.
    assert [loc["id"] for loc in target["locals"]] == ["v0"]
    assert json.loads(json.dumps(target)) == target


def test_synthesize_retains_o2_overlaps_and_multihop_locals() -> None:
    fn = FunctionInput(
        addr="0x14002000",
        name="FUN_14002000",
        arch="x64",
        abi="msvc",
        bitness=64,
        raw_signature="void FUN_14002000(longlong param_1);",
        code=(
            "void fn_14002000(longlong p0) {\n"
            "  longlong v0;\n"
            "  longlong v1;\n"
            "  longlong v2;\n"
            "  v0 = *(longlong *)(p0 + 0x10);\n"
            "  v1 = v0;\n"
            "  v2 = *(longlong *)(v1 + 0x8);\n"
            "  *(u32 *)(v2 + 0x0) = 1;\n"
            "}"
        ),
        params=["p0"],
        locals=["v0", "v1", "v2", "v3"],
        accesses=[
            # Input-grounded -O2 overlap on p0: +0x0 (8B) and +0x2 (4B)
            AccessEntry(base="p0", offset=0x0, size=8, raw_type="u64", mode="R"),
            AccessEntry(base="p0", offset=0x2, size=4, raw_type="u32", mode="R"),
            AccessEntry(base="p0", offset=0x10, size=8, raw_type="u64", mode="R"),
            AccessEntry(base="v1", offset=0x8, size=8, raw_type="u64", mode="R"),
            AccessEntry(base="v2", offset=0x0, size=4, raw_type="u32", mode="W"),
        ],
        flags=[],
        graph=GraphContext(),
    )
    gt_structs = {
        "Root": {
            "name": "Root",
            "size": 24,
            "fields": [],
            "flat_fields": [
                {
                    "off": "0x0",
                    "offset": 0,
                    "sz": 8,
                    "kind": "data",
                    "ty": "uint64_t",
                    "ptr_to": None,
                    "arr": 1,
                    "name": "hdr",
                },
                {
                    "off": "0x10",
                    "offset": 16,
                    "sz": 8,
                    "kind": "ptr",
                    "ty": "Mid*",
                    "ptr_to": "Mid",
                    "arr": 1,
                    "name": "mid",
                },
            ],
        },
        "Mid": {
            "name": "Mid",
            "size": 16,
            "fields": [],
            "flat_fields": [
                {
                    "off": "0x8",
                    "offset": 8,
                    "sz": 8,
                    "kind": "ptr",
                    "ty": "Leaf*",
                    "ptr_to": "Leaf",
                    "arr": 1,
                    "name": "leaf",
                }
            ],
        },
        "Leaf": {
            "name": "Leaf",
            "size": 8,
            "fields": [],
            "flat_fields": [
                {
                    "off": "0x0",
                    "offset": 0,
                    "sz": 4,
                    "kind": "data",
                    "ty": "uint32_t",
                    "ptr_to": None,
                    "arr": 1,
                    "name": "val",
                }
            ],
        },
    }
    gt_fn = {
        "rva": "0x2000",
        "demangled_name": "Root::step()",
        "ret": "void",
        "cc": "__fastcall",
        "has_this": True,
        "params": [
            {
                "index": 0,
                "name": "this",
                "ty": "Root*",
                "size": 8,
                "reg_class": "int",
                "is_ptr": True,
                "is_this": True,
                "points_to_struct": "Root",
            }
        ],
    }

    target = synthesize_function_target(fn, gt_fn, gt_structs, abi="msvc", bitness=64)
    assert target is not None
    schema = build_dynamic_json_schema(fn)
    jsonschema.validate(instance=target, schema=schema)
    patch = TypePatchOutput.model_validate(target)
    assert validate_patch(fn, patch) == []
    assert [loc["id"] for loc in target["locals"]] == ["v1", "v2"]
    p0_st = next(s for s in target["structs"] if s["base"] == "p0")
    assert [f["off"] for f in p0_st["fields"]] == ["0x0", "0x2", "0x10"]


def test_build_sft_dataset_rejects_excluded_train_repos(tmp_path: Path) -> None:
    man_path = tmp_path / "manifest.json"
    man_path.write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "repo": "pugixml",
                        "split_role": "train",
                        "target": "elf",
                        "gt_json": str(tmp_path / "missing_gt.json"),
                        "ext_json": str(tmp_path / "missing_ext.json"),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Disjointness violation"):
        build_sft_dataset(manifest_path=man_path, out_dir=tmp_path / "out")


def test_balance_train_records_enforces_per_repo_cap() -> None:
    def _mk(repo: str, abi: str, i: int) -> dict:
        return {
            "repo": repo,
            "lang": "cpp",
            "abi": abi,
            "has_vtbl": i % 4 == 0,
            "has_this": True,
            "has_ptr": True,
            "has_accesses": True,
        }

    records = (
        [_mk("assimp", "msvc", i) for i in range(60)]
        + [_mk("bullet3", "msvc", i) for i in range(40)]
        + [_mk("draco", "sysv", i) for i in range(40)]
        + [_mk("yaml-cpp", "sysv", i) for i in range(40)]
    )
    selected = _balance_train_records(
        records,
        max_train=100,
        target_cpp_ratio=0.70,
        min_msvc_ratio=0.50,
        seed=42,
        max_repo_ratio=0.25,
    )
    assert len(selected) == 100
    for rname in ("assimp", "bullet3", "draco", "yaml-cpp"):
        assert sum(1 for r in selected if r["repo"] == rname) <= 25


def test_observability_filter_downgrades_unobservable_ptrs_and_preserves_clues() -> None:
    gt_structs = {
        "Container": {
            "name": "Container",
            "size": 32,
            "fields": [],
            "flat_fields": [
                {
                    "off": "0x0",
                    "offset": 0,
                    "sz": 8,
                    "kind": "ptr",
                    "ty": "HiddenItem*",
                    "ptr_to": "HiddenItem",
                    "arr": 1,
                },
                {
                    "off": "0x8",
                    "offset": 8,
                    "sz": 8,
                    "kind": "ptr",
                    "ty": "HiddenItem*",
                    "ptr_to": "HiddenItem",
                    "arr": 1,
                },
                {
                    "off": "0x10",
                    "offset": 16,
                    "sz": 4,
                    "kind": "data",
                    "ty": "float",
                    "ptr_to": None,
                    "arr": 1,
                },
            ],
        },
        "HiddenItem": {
            "name": "HiddenItem",
            "size": 16,
            "fields": [],
            "flat_fields": [
                {
                    "off": "0x4",
                    "offset": 4,
                    "sz": 4,
                    "kind": "data",
                    "ty": "int32_t",
                    "ptr_to": None,
                    "arr": 1,
                }
            ],
        },
    }
    gt_fn = {
        "rva": "0x3000",
        "demangled_name": "Container::touch()",
        "ret": "void",
        "cc": "__sysv",
        "has_this": True,
        "params": [
            {
                "index": 0,
                "name": "this",
                "ty": "Container*",
                "size": 8,
                "reg_class": "int",
                "is_ptr": True,
                "is_this": True,
                "points_to_struct": "Container",
            }
        ],
    }

    # +0x0 is never dereferenced (copied/zeroed only) -> unobservable ptr;
    # +0x8 IS dereferenced via v0 -> observable ptr; +0x10 is float.
    fn_clue_free = FunctionInput(
        addr="0x103000",
        name="FUN_00103000",
        arch="x64",
        abi="sysv",
        bitness=64,
        code=(
            "void FUN_00103000(u64 p0) {\n"
            "  u64 v0;\n"
            "  *(u64 *)(p0 + 0x0) = 0;\n"
            "  v0 = *(u64 *)(p0 + 0x8);\n"
            "  *(u32 *)(v0 + 0x4) = 9;\n"
            "  *(f32 *)(p0 + 0x10) = 2.0f;\n"
            "}"
        ),
        params=["p0"],
        locals=["v0"],
        accesses=[
            AccessEntry(base="p0", offset=0x0, size=8, raw_type="u64", mode="W"),
            AccessEntry(base="p0", offset=0x8, size=8, raw_type="u64", mode="R"),
            AccessEntry(base="p0", offset=0x10, size=4, raw_type="f32", mode="W"),
            AccessEntry(base="v0", offset=0x4, size=4, raw_type="u32", mode="W"),
        ],
        graph=GraphContext(),
    )

    obs = compute_field_observability(fn_clue_free)
    assert obs[("p0", 0x0)] == {
        "has_deref_chain": False,
        "has_vtable_call": False,
        "has_float_op": False,
        "has_string_or_api_clue": False,
    }
    assert obs[("p0", 0x8)]["has_deref_chain"] is True
    assert obs[("p0", 0x10)]["has_float_op"] is True

    tgt = synthesize_function_target(fn_clue_free, gt_fn, gt_structs, abi="sysv", bitness=64)
    assert tgt is not None
    assert tgt["names"] == []
    p0_flds = {f["off"]: f for f in next(s for s in tgt["structs"] if s["base"] == "p0")["fields"]}
    # Unobservable +0x0 downgraded to width-only uint64_t scalar; observable +0x8 stays ptr!
    assert p0_flds["0x0"]["kind"] == "data"
    assert p0_flds["0x0"]["ty"] == "uint64_t"
    assert p0_flds["0x0"]["ptr_to"] is None
    assert p0_flds["0x8"]["kind"] == "ptr"
    assert p0_flds["0x8"]["ptr_to"] == "AutoStruct_103000_1"
    assert p0_flds["0x8"]["ty"] == "AutoStruct_103000_1*"

    # Clue-bearing version preserves evidence-grounded semantic names!
    fn_with_clue = fn_clue_free.model_copy(
        update={"graph": GraphContext(strings=["Container touch failed", "HiddenItem missing"])}
    )
    tgt_clue = synthesize_function_target(fn_with_clue, gt_fn, gt_structs, abi="sysv", bitness=64)
    assert tgt_clue is not None
    p0_clue_st = next(s for s in tgt_clue["structs"] if s["base"] == "p0")
    assert p0_clue_st["name"] == "Container"
    assert any(n["id"] == "fn" and n["name"] == "touch" for n in tgt_clue["names"])


def test_expanded_observability_catches_vtbl_stores_and_ghidra_ptr_patterns() -> None:
    fn = FunctionInput(
        addr="0x14000fa00",
        name="FUN_14000fa00",
        arch="x64",
        abi="msvc",
        bitness=64,
        raw_signature="u64 * FUN_14000fa00(u64 *p0);",
        code=(
            "u64 * fn_14000fa00(u64 *p0) {\n"
            "  u64 *v0;\n"
            "  *p0 = pugi::xml_tree_walker::vftable;\n"
            "  p0[1] = \"node\";\n"
            "  v0 = p0[2];\n"
            "  *(u32 *)(v0 + 1) = 4;\n"
            "  if (*(u64 *)(p0 + 3) != p0 + 1) {\n"
            "    free(*(void **)(p0 + 3));\n"
            "  }\n"
            "  if (p0[4] != 0) {\n"
            "    *(u32 *)(p0 + 5) = 1;\n"
            "  }\n"
            "  return p0;\n"
            "}"
        ),
        params=["p0"],
        locals=["v0"],
        accesses=[
            AccessEntry(base="p0", offset=0x0, size=8, raw_type="ptr", mode="W"),
            AccessEntry(base="p0", offset=0x8, size=8, raw_type="u64", mode="W"),
            AccessEntry(base="p0", offset=0x10, size=8, raw_type="u64", mode="R"),
            AccessEntry(base="p0", offset=0x18, size=8, raw_type="u64", mode="R"),
            AccessEntry(base="p0", offset=0x20, size=8, raw_type="u64", mode="R"),
            AccessEntry(base="p0", offset=0x28, size=4, raw_type="u32", mode="W"),
            AccessEntry(base="v0", offset=0x4, size=4, raw_type="u32", mode="W"),
        ],
        flags=[],
        graph=GraphContext(),
    )
    obs = compute_field_observability(fn)
    assert obs[("p0", 0x0)]["has_vtable_call"] is True
    assert obs[("p0", 0x0)]["has_deref_chain"] is True
    assert obs[("p0", 0x8)]["has_deref_chain"] is True
    assert obs[("p0", 0x10)]["has_deref_chain"] is True
    assert obs[("p0", 0x18)]["has_deref_chain"] is True
    # Bare null comparison with no ptr evidence must stay unobservable.
    assert obs[("p0", 0x20)]["has_deref_chain"] is False
    assert obs[("p0", 0x28)]["has_deref_chain"] is False
