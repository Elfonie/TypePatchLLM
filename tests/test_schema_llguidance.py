"""Tests for prompt formatting, dynamic JSON schema, llguidance compilation, and validation."""

from __future__ import annotations

import json

import jsonschema
import pytest

from serving.schema import (
    AccessEntry,
    FunctionInput,
    FunctionSignature,
    GraphContext,
    LocalType,
    NameEntry,
    ParamType,
    StructField,
    StructPatch,
    TypePatchOutput,
    build_dynamic_json_schema,
    compile_llguidance_grammar,
    format_function_prompt,
    validate_patch,
)


def _has_empty_enum(node: object) -> bool:
    if isinstance(node, dict):
        if "enum" in node and node["enum"] == []:
            return True
        return any(_has_empty_enum(v) for v in node.values())
    if isinstance(node, list):
        return any(_has_empty_enum(item) for item in node)
    return False


def test_causal_prompt_ordering() -> None:
    fn = FunctionInput(
        addr="0x1400a210",
        name="fn_1400a210",
        arch="x64",
        abi="msvc",
        bitness=64,
        code="void fn_1400a210(u64 p0, f32 p1) { *(f32 *)(p0 + 0x18) = p1; }",
        params=["p0", "p1"],
        locals=[],
        accesses=[AccessEntry(base="p0", offset=0x18, size=4, raw_type="f32", mode="RW")],
        flags=["has_loop"],
        graph=GraphContext(
            callers=["main_loop"],
            callees=["play_sound"],
            strings=["player_death_sfx"],
        ),
    )
    prompt = format_function_prompt(fn)
    positions = [
        prompt.index("<|meta|>"),
        prompt.index("<|code|>"),
        prompt.index("<|access|>"),
        prompt.index("<|graph|>"),
        prompt.index("<|json|>"),
    ]
    assert positions == sorted(positions)
    assert "arch=x64 abi=msvc bitness=64" in prompt
    assert "+0x18 (4B f32, RW)" in prompt
    assert '"player_death_sfx"' in prompt


def test_dynamic_schema_zero_access_and_llguidance() -> None:
    fn = FunctionInput(
        addr="0x1000",
        name="FUN_1000",
        arch="x64",
        abi="sysv",
        bitness=64,
        code="int fn_1000(void) { return 42; }",
        params=[],
        locals=[],
        accesses=[],
    )
    schema = build_dynamic_json_schema(fn)
    assert not _has_empty_enum(schema)
    jsonschema.Draft202012Validator.check_schema(schema)
    grammar = compile_llguidance_grammar(schema)
    assert len(grammar) > 50

    valid_patch = TypePatchOutput(
        sig=FunctionSignature(ret="int32_t", cc="__sysv", has_this=False, params=[]),
        locals=[],
        structs=[],
        names=[NameEntry(id="fn", name="unknown")],
    )
    jsonschema.validate(instance=json.loads(valid_patch.model_dump_json()), schema=schema)
    assert validate_patch(fn, valid_patch) == []


def test_dynamic_schema_single_and_multi_base_llguidance() -> None:
    fn_single = FunctionInput(
        addr="0x2000",
        name="FUN_2000",
        arch="x64",
        abi="msvc",
        bitness=64,
        code="void fn_2000(u64 p0, f32 p1) {}",
        params=["p0", "p1"],
        locals=["v0"],
        accesses=[
            AccessEntry(base="p0", offset=0x18, size=4, raw_type="f32", mode="RW"),
            AccessEntry(base="p0", offset=0x20, size=1, raw_type="u8", mode="W"),
        ],
    )
    s1 = build_dynamic_json_schema(fn_single)
    jsonschema.Draft202012Validator.check_schema(s1)
    assert len(compile_llguidance_grammar(s1)) > 100

    fn_multi = FunctionInput(
        addr="0x3000",
        name="FUN_3000",
        arch="x64",
        abi="sysv",
        bitness=64,
        code="void fn_3000(u64 p0, u64 p1) {}",
        params=["p0", "p1"],
        locals=[],
        accesses=[
            AccessEntry(base="p0", offset=0x0, size=8, raw_type="ptr", mode="R"),
            AccessEntry(base="p1", offset=0x10, size=4, raw_type="f32", mode="RW"),
        ],
    )
    s2 = build_dynamic_json_schema(fn_multi)
    assert not _has_empty_enum(s2)
    jsonschema.Draft202012Validator.check_schema(s2)
    assert len(compile_llguidance_grammar(s2)) > 100

    good = TypePatchOutput(
        sig=FunctionSignature(
            ret="void",
            cc="__sysv",
            has_this=True,
            params=[ParamType(id="p0", ty="Player*"), ParamType(id="p1", ty="Weapon*")],
        ),
        locals=[],
        structs=[
            StructPatch(
                base="p0",
                name="Player",
                fields=[StructField(off="0x0", sz=8, kind="vtbl", ty="void**")],
            ),
            StructPatch(
                base="p1",
                name="Weapon",
                fields=[StructField(off="0x10", sz=4, kind="data", ty="float")],
            ),
        ],
        names=[NameEntry(id="fn", name="unknown"), NameEntry(id="0x10", name="damage")],
    )
    jsonschema.validate(instance=json.loads(good.model_dump_json()), schema=s2)
    assert validate_patch(fn_multi, good) == []


def test_schema_and_validator_reject_invalid_patches() -> None:
    fn = FunctionInput(
        addr="0x4000",
        name="FUN_4000",
        arch="x64",
        abi="sysv",
        bitness=64,
        code="void fn_4000(u64 p0, u64 p1) {}",
        params=["p0", "p1"],
        locals=["v0"],
        accesses=[
            AccessEntry(base="p0", offset=0x18, size=4, raw_type="f32", mode="RW"),
            AccessEntry(base="p0", offset=0x1A, size=4, raw_type="f32", mode="R"),
            AccessEntry(base="p1", offset=0x30, size=8, raw_type="u64", mode="R"),
        ],
    )
    schema = build_dynamic_json_schema(fn)

    # 1. Hallucinated offset 0x99
    bad_hallucinated = TypePatchOutput(
        sig=FunctionSignature(ret="void", cc="__sysv", has_this=True, params=[]),
        structs=[
            StructPatch(
                base="p0",
                name="Player",
                fields=[StructField(off="0x99", sz=4, kind="data", ty="float")],
            )
        ],
    )
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance=json.loads(bad_hallucinated.model_dump_json()), schema=schema)
    assert any("Invented" in e for e in validate_patch(fn, bad_hallucinated))

    # 2. Cross-base offset swap: p0 uses p1's 0x30 offset
    bad_swap = TypePatchOutput(
        sig=FunctionSignature(ret="void", cc="__sysv", has_this=True, params=[]),
        structs=[
            StructPatch(
                base="p0",
                name="Player",
                fields=[StructField(off="0x30", sz=8, kind="data", ty="uint64_t")],
            )
        ],
    )
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance=json.loads(bad_swap.model_dump_json()), schema=schema)
    assert any("wrong-base" in e for e in validate_patch(fn, bad_swap))

    # 3. Overlapping fields: 0x18 (4B) + 0x1a (4B)
    bad_overlap = TypePatchOutput(
        sig=FunctionSignature(ret="void", cc="__sysv", has_this=True, params=[]),
        structs=[
            StructPatch(
                base="p0",
                name="Player",
                fields=[
                    StructField(off="0x18", sz=4, kind="data", ty="float"),
                    StructField(off="0x1a", sz=4, kind="data", ty="float"),
                ],
            )
        ],
    )
    assert any("Overlapping" in e for e in validate_patch(fn, bad_overlap))

    # 4. Invented param, local, and name IDs
    bad_ids = TypePatchOutput(
        sig=FunctionSignature(
            ret="void",
            cc="__sysv",
            has_this=False,
            params=[ParamType(id="p9", ty="int")],
        ),
        locals=[LocalType(id="v9", ty="int")],
        structs=[],
        names=[NameEntry(id="0x999", name="ghost")],
    )
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance=json.loads(bad_ids.model_dump_json()), schema=schema)
    errs = validate_patch(fn, bad_ids)
    assert len(errs) == 3

    # 5. Pointer-width mismatch (sz=4 for kind="ptr" on 64-bit)
    bad_ptr_sz = TypePatchOutput(
        sig=FunctionSignature(ret="void", cc="__sysv", has_this=True, params=[]),
        structs=[
            StructPatch(
                base="p0",
                name="Player",
                fields=[StructField(off="0x18", sz=4, kind="ptr", ty="Foo*", ptr_to="Foo")],
            )
        ],
    )
    assert any("Pointer-width mismatch" in e for e in validate_patch(fn, bad_ptr_sz))


def _has_both_prefix_items_and_items(node: object) -> bool:
    if isinstance(node, dict):
        if "prefixItems" in node and "items" in node:
            return True
        return any(_has_both_prefix_items_and_items(v) for v in node.values())
    if isinstance(node, list):
        return any(_has_both_prefix_items_and_items(item) for item in node)
    return False


def test_prefix_items_rejects_empty_structs_and_omits_items_key() -> None:
    fn = FunctionInput(
        addr="0x5000",
        name="FUN_5000",
        arch="x64",
        abi="sysv",
        bitness=64,
        code="void fn_5000(u64 p0) { *(f32 *)(p0 + 0x14) = 1.0f; }",
        params=["p0"],
        locals=[],
        accesses=[AccessEntry(base="p0", offset=0x14, size=4, raw_type="f32", mode="W")],
    )
    schema = build_dynamic_json_schema(fn)
    assert not _has_both_prefix_items_and_items(schema)
    jsonschema.Draft202012Validator.check_schema(schema)
    assert len(compile_llguidance_grammar(schema)) > 100

    # Lazy "structs": [] shortcut MUST be rejected by schema.
    lazy_empty = TypePatchOutput(
        sig=FunctionSignature(
            ret="void",
            cc="__sysv",
            has_this=False,
            params=[ParamType(id="p0", ty="u64")],
        ),
        locals=[],
        structs=[],
        names=[],
    )
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance=json.loads(lazy_empty.model_dump_json()), schema=schema)

    # Empty fields inside a required struct MUST also be rejected.
    empty_fields = TypePatchOutput(
        sig=FunctionSignature(
            ret="void",
            cc="__sysv",
            has_this=True,
            params=[ParamType(id="p0", ty="Player*")],
        ),
        locals=[],
        structs=[StructPatch(base="p0", name="Player", fields=[])],
        names=[],
    )
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance=json.loads(empty_fields.model_dump_json()), schema=schema)


def test_non_pointer_size_locks_kind_data_and_null_ptr_to() -> None:
    fn = FunctionInput(
        addr="0x1012e0",
        name="FUN_001012e0",
        arch="x64",
        abi="sysv",
        bitness=64,
        code="void fn_1012e0(f32 p0, u64 p1) {}",
        params=["p0", "p1"],
        locals=[],
        accesses=[
            AccessEntry(base="p1", offset=0x14, size=4, raw_type="f32", mode="RW"),
            AccessEntry(base="p1", offset=0x1C, size=1, raw_type="u8", mode="W"),
        ],
    )
    schema = build_dynamic_json_schema(fn)
    assert not _has_both_prefix_items_and_items(schema)
    assert len(compile_llguidance_grammar(schema)) > 100

    # Emitting kind="ptr" on 4-byte 0x14 must be blocked by schema itself.
    bad_ptr_on_4b = TypePatchOutput(
        sig=FunctionSignature(
            ret="void",
            cc="__sysv",
            has_this=False,
            params=[ParamType(id="p0", ty="float"), ParamType(id="p1", ty="Player*")],
        ),
        locals=[],
        structs=[
            StructPatch(
                base="p1",
                name="Player",
                fields=[
                    StructField(off="0x14", sz=4, kind="ptr", ty="float*", ptr_to="Foo"),
                    StructField(off="0x1c", sz=1, kind="data", ty="bool", ptr_to=None),
                ],
            )
        ],
        names=[],
    )
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance=json.loads(bad_ptr_on_4b.model_dump_json()), schema=schema)

    # Emitting kind="data" + ptr_to=None with matching sizes passes both schema & validator.
    good = TypePatchOutput(
        sig=FunctionSignature(
            ret="void",
            cc="__sysv",
            has_this=False,
            params=[ParamType(id="p0", ty="float"), ParamType(id="p1", ty="Player*")],
        ),
        locals=[],
        structs=[
            StructPatch(
                base="p1",
                name="Player",
                fields=[
                    StructField(off="0x14", sz=4, kind="data", ty="float", ptr_to=None),
                    StructField(off="0x1c", sz=1, kind="data", ty="bool", ptr_to=None),
                ],
            )
        ],
        names=[],
    )
    jsonschema.validate(instance=json.loads(good.model_dump_json()), schema=schema)
    assert validate_patch(fn, good) == []


def test_one_shot_example_is_minified_and_schema_valid() -> None:
    from serving.schema import ONE_SHOT_ASSISTANT

    assert "\n" not in ONE_SHOT_ASSISTANT
    assert "Holder" not in ONE_SHOT_ASSISTANT
    assert "Item" not in ONE_SHOT_ASSISTANT
    fn = FunctionInput(
        addr="0x402000",
        name="fn_402000",
        arch="x64",
        abi="sysv",
        bitness=64,
        code="void fn_402000(u64 p0, f32 p1, u64 p2) {}",
        params=["p0", "p1", "p2"],
        locals=[],
        accesses=[
            AccessEntry(base="p0", offset=0x0, size=8, raw_type="ptr", mode="R"),
            AccessEntry(base="p0", offset=0x10, size=4, raw_type="f32", mode="RW"),
        ],
    )
    schema = build_dynamic_json_schema(fn)
    assert not _has_both_prefix_items_and_items(schema)
    parsed = json.loads(ONE_SHOT_ASSISTANT)
    jsonschema.validate(instance=parsed, schema=schema)
    patch = TypePatchOutput.model_validate(parsed)
    assert validate_patch(fn, patch) == []
    assert len(compile_llguidance_grammar(schema)) > 100
