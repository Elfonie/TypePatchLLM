"""Tests for prompt formatting, dynamic JSON schema, llguidance compilation, and validation."""

from __future__ import annotations

import json

import jsonschema
import pytest

from serving.client import extract_free_choice_logprobs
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
    auto_struct_name,
    build_dynamic_json_schema,
    compile_llguidance_grammar,
    format_function_prompt,
    has_semantic_clues,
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
        names=[],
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
        graph=GraphContext(strings=["Player damage"]),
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
        graph=GraphContext(strings=["Player other"]),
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

    # 3. Grounded -O2 overlap (0x18 4B + 0x1a 4B) is allowed through for stitcher resolution,
    # while invented overlaps (e.g. sz=8 exceeding observed 0x18 width or duplicate off) fail.
    grounded_overlap = TypePatchOutput(
        sig=FunctionSignature(
            ret="void",
            cc="__sysv",
            has_this=True,
            params=[ParamType(id="p0", ty="Player*"), ParamType(id="p1", ty="Other*")],
        ),
        locals=[],
        structs=[
            StructPatch(
                base="p0",
                name="Player",
                fields=[
                    StructField(off="0x18", sz=4, kind="data", ty="float"),
                    StructField(off="0x1a", sz=4, kind="data", ty="float"),
                ],
            ),
            StructPatch(
                base="p1",
                name="Other",
                fields=[StructField(off="0x30", sz=8, kind="data", ty="uint64_t")],
            ),
        ],
    )
    jsonschema.validate(instance=json.loads(grounded_overlap.model_dump_json()), schema=schema)
    assert validate_patch(fn, grounded_overlap) == []

    invented_overlap = TypePatchOutput(
        sig=FunctionSignature(ret="void", cc="__sysv", has_this=True, params=[]),
        structs=[
            StructPatch(
                base="p0",
                name="Player",
                fields=[
                    StructField(off="0x18", sz=8, kind="data", ty="uint64_t"),
                    StructField(off="0x1a", sz=4, kind="data", ty="float"),
                ],
            )
        ],
    )
    assert any("Overlapping" in e for e in validate_patch(fn, invented_overlap))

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
        graph=GraphContext(strings=["Player"]),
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
        graph=GraphContext(callees=["log_msg"], strings=["%s"]),
    )
    schema = build_dynamic_json_schema(fn)
    assert not _has_both_prefix_items_and_items(schema)
    parsed = json.loads(ONE_SHOT_ASSISTANT)
    jsonschema.validate(instance=parsed, schema=schema)
    patch = TypePatchOutput.model_validate(parsed)
    assert validate_patch(fn, patch) == []
    assert len(compile_llguidance_grammar(schema)) > 100


def test_non_struct_locals_excluded_from_schema() -> None:
    fn_none = FunctionInput(
        addr="0x6000",
        name="FUN_6000",
        arch="x64",
        abi="sysv",
        bitness=64,
        code="void fn_6000(u64 p0) { int v0 = 1; int v1 = 2; }",
        params=["p0"],
        locals=["v0", "v1"],
        accesses=[AccessEntry(base="p0", offset=0x0, size=4, raw_type="u32", mode="R")],
    )
    s_none = build_dynamic_json_schema(fn_none)
    assert s_none["properties"]["locals"] == {"type": "array", "maxItems": 0}
    assert len(compile_llguidance_grammar(s_none)) > 50

    fn_one = FunctionInput(
        addr="0x6100",
        name="FUN_6100",
        arch="x64",
        abi="sysv",
        bitness=64,
        code="void fn_6100(u64 p0) { u64 v1 = *(u64 *)(p0 + 0x8); }",
        params=["p0"],
        locals=["v0", "v1", "v2"],
        accesses=[
            AccessEntry(base="p0", offset=0x8, size=8, raw_type="ptr", mode="R"),
            AccessEntry(base="v1", offset=0x4, size=4, raw_type="f32", mode="R"),
        ],
        graph=GraphContext(strings=["Root Child"]),
    )
    s_one = build_dynamic_json_schema(fn_one)
    loc_schema = s_one["properties"]["locals"]
    assert loc_schema["minItems"] == 1
    assert loc_schema["maxItems"] == 1
    assert loc_schema["prefixItems"][0]["properties"]["id"]["const"] == "v1"
    assert len(compile_llguidance_grammar(s_one)) > 100

    bad_non_struct_local = TypePatchOutput(
        sig=FunctionSignature(
            ret="void", cc="__sysv", has_this=True, params=[ParamType(id="p0", ty="Root*")]
        ),
        locals=[LocalType(id="v0", ty="int32_t")],
        structs=[
            StructPatch(
                base="p0",
                name="Root",
                fields=[StructField(off="0x8", sz=8, kind="ptr", ty="Child*", ptr_to="Child")],
            ),
            StructPatch(
                base="v1",
                name="Child",
                fields=[StructField(off="0x4", sz=4, kind="data", ty="float")],
            ),
        ],
        names=[],
    )
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(
            instance=json.loads(bad_non_struct_local.model_dump_json()), schema=s_one
        )

    # JSON delimiter leakage inside `ty` (e.g. 'unknown*},{') must be blocked by schema pattern.
    bad_delimiter_leak = TypePatchOutput(
        sig=FunctionSignature(
            ret="void", cc="__sysv", has_this=True, params=[ParamType(id="p0", ty="Root*")]
        ),
        locals=[LocalType(id="v1", ty="unknown*},{")],
        structs=[
            StructPatch(
                base="p0",
                name="Root",
                fields=[StructField(off="0x8", sz=8, kind="ptr", ty="Child*", ptr_to="Child")],
            ),
            StructPatch(
                base="v1",
                name="Child",
                fields=[StructField(off="0x4", sz=4, kind="data", ty="float")],
            ),
        ],
        names=[],
    )
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance=json.loads(bad_delimiter_leak.model_dump_json()), schema=s_one)


def test_clue_free_decode_locks_and_free_choice_logprobs() -> None:
    fn = FunctionInput(
        addr="0x4012AB",
        name="FUN_004012ab",
        arch="x64",
        abi="sysv",
        bitness=64,
        code="void FUN_004012ab(u64 p0) { *(u64 *)(p0 + 0x10) = 0; }",
        params=["p0"],
        locals=[],
        accesses=[AccessEntry(base="p0", offset=0x10, size=8, raw_type="u64", mode="W")],
        graph=GraphContext(callees=["FUN_00401000", "sub_1234"], strings=[]),
    )
    assert not has_semantic_clues(fn)
    assert auto_struct_name(fn.addr, 0) == "AutoStruct_4012ab_0"

    schema = build_dynamic_json_schema(fn, lock_clue_free_names=True)
    assert len(compile_llguidance_grammar(schema)) > 100
    assert schema["properties"]["names"] == {"type": "array", "maxItems": 0}
    assert (
        schema["properties"]["structs"]["prefixItems"][0]["properties"]["name"]["const"]
        == "AutoStruct_4012ab_0"
    )

    locked_ok = TypePatchOutput(
        sig=FunctionSignature(
            ret="void",
            cc="__sysv",
            has_this=False,
            params=[ParamType(id="p0", ty="AutoStruct_4012ab_0*")],
        ),
        locals=[],
        structs=[
            StructPatch(
                base="p0",
                name="AutoStruct_4012ab_0",
                fields=[StructField(off="0x10", sz=8, kind="data", ty="uint64_t", ptr_to=None)],
            )
        ],
        names=[],
    )
    jsonschema.validate(instance=json.loads(locked_ok.model_dump_json()), schema=schema)

    invented_name = locked_ok.model_copy(
        update={
            "structs": [
                StructPatch(
                    base="p0",
                    name="Player",
                    fields=locked_ok.structs[0].fields,
                )
            ]
        }
    )
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance=json.loads(invented_name.model_dump_json()), schema=schema)

    invented_names = locked_ok.model_copy(update={"names": [NameEntry(id="fn", name="tick")]})
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance=json.loads(invented_names.model_dump_json()), schema=schema)

    # Free-choice logprobs must ignore JSON keys/punctuation/offsets and isolate free decisions.
    raw_json = (
        '{"sig":{"ret":"void","cc":"__sysv","has_this":true,'
        '"params":[{"id":"p0","ty":"AutoStruct_4012ab_0*"}]},'
        '"locals":[],"structs":[{"base":"p0","name":"AutoStruct_4012ab_0","fields":['
        '{"off":"0x10","sz":8,"kind":"ptr","ty":"Child*","ptr_to":"Child","arr":1}]}],"names":[]}'
    )
    tokens = [
        {
            "token": '{"sig":{"ret":"void","cc":"__sysv","has_this":',
            "logprob": -0.99,
            "top_logprobs": [{"token": "x", "logprob": -0.99}, {"token": "y", "logprob": -1.0}],
        },
        {
            "token": "true",
            "logprob": -0.1,
            "top_logprobs": [
                {"token": "true", "logprob": -0.1},
                {"token": "false", "logprob": -2.4},
            ],
        },
        {
            "token": (
                ',"params":[{"id":"p0","ty":"AutoStruct_4012ab_0*"}]},"locals":[],'
                '"structs":[{"base":"p0","name":"AutoStruct_4012ab_0","fields":['
                '{"off":"0x10","sz":8,"kind":"'
            ),
            "logprob": -0.99,
        },
        {
            "token": "ptr",
            "logprob": -0.2,
            "top_logprobs": [
                {"token": "ptr", "logprob": -0.2},
                {"token": "data", "logprob": -1.7},
            ],
        },
        {"token": '","ty":"', "logprob": -0.99},
        {
            "token": "Child*",
            "logprob": -0.4,
            "top_logprobs": [
                {"token": "Child*", "logprob": -0.4},
                {"token": "void*", "logprob": -1.2},
            ],
        },
        {"token": '","ptr_to":"', "logprob": -0.99},
        {
            "token": "Child",
            "logprob": -0.6,
            "top_logprobs": [
                {"token": "Child", "logprob": -0.6},
                {"token": "Node", "logprob": -1.1},
            ],
        },
        {"token": '","arr":1}]}],"names":[]}', "logprob": -0.99},
    ]
    assert "".join(t["token"] for t in tokens) == raw_json
    fc_mean, fc_min_mg, fconfs = extract_free_choice_logprobs(raw_json, tokens)
    assert fc_mean is not None
    assert abs(fc_mean - (-0.1 - 0.2 - 0.4 - 0.6) / 4.0) < 1e-5
    assert abs((fc_min_mg or 0.0) - 0.5) < 1e-5
    assert set(fconfs.keys()) == {"sig.has_this", "p0:0x10"}
    assert abs(fconfs["p0:0x10"].mean_logprob - (-0.2 - 0.4 - 0.6) / 3.0) < 1e-5
    assert abs(fconfs["p0:0x10"].min_top1_top2_margin - 0.5) < 1e-5


def test_truncate_function_for_ctx_preserves_metadata() -> None:
    from serving.client import _truncate_function_for_ctx

    short_fn = FunctionInput(
        addr="0x1000",
        name="FUN_00001000",
        arch="x64",
        abi="sysv",
        bitness=64,
        code="void fn(void* p0) { *(int*)p0 = 1; }",
        params=["p0"],
        locals=[],
        accesses=[AccessEntry(base="p0", offset=0, size=4, raw_type="i32", mode="W")],
        graph=GraphContext(strings=["keep_me"]),
    )
    assert _truncate_function_for_ctx(short_fn, 18000) is short_fn

    long_code = ("HEAD_TOKEN_A " * 50) + ("MIDDLE_FILLER " * 500) + ("TAIL_TOKEN_Z " * 50)
    long_fn = short_fn.model_copy(update={"code": long_code})
    trimmed = _truncate_function_for_ctx(long_fn, 1000)
    assert len(trimmed.code) < 1200
    assert "HEAD_TOKEN_A" in trimmed.code
    assert "TAIL_TOKEN_Z" in trimmed.code
    assert "truncated middle" in trimmed.code
    assert trimmed.accesses == long_fn.accesses
    assert trimmed.graph.strings == ["keep_me"]

    zero_trimmed = _truncate_function_for_ctx(long_fn, 0)
    assert zero_trimmed.code == "/* truncated for context budget */"
    assert zero_trimmed.accesses == long_fn.accesses


def test_32bit_ptr_sized_field_locks_sz4_in_schema() -> None:
    fn32 = FunctionInput(
        addr="0x40b630",
        name="FUN_0040b630",
        arch="x86",
        abi="msvc",
        bitness=32,
        code="void fn_40b630(u32 p0) { *(u32*)p0 = 1; *(u64*)(p0 + 4) = 2; }",
        params=["p0"],
        locals=[],
        accesses=[
            AccessEntry(base="p0", offset=0x0, size=4, raw_type="u32", mode="W"),
            AccessEntry(base="p0", offset=0x4, size=8, raw_type="u64", mode="W"),
        ],
    )
    schema = build_dynamic_json_schema(fn32)
    assert len(compile_llguidance_grammar(schema)) > 100
    bad_sz8 = {
        "sig": {
            "ret": "void",
            "cc": "__cdecl",
            "has_this": False,
            "params": [{"id": "p0", "ty": "AutoStruct_40b630_0*"}],
        },
        "locals": [],
        "structs": [
            {
                "base": "p0",
                "name": "AutoStruct_40b630_0",
                "fields": [
                    {"off": "0x0", "sz": 8, "kind": "ptr", "ty": "void*", "ptr_to": None, "arr": 1},
                    {
                        "off": "0x4",
                        "sz": 8,
                        "kind": "data",
                        "ty": "uint64_t",
                        "ptr_to": None,
                        "arr": 1,
                    },
                ],
            }
        ],
        "names": [],
    }
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance=bad_sz8, schema=schema)


def test_llama_backend_retries_on_finish_reason_length() -> None:
    from unittest.mock import MagicMock

    from serving.client import LlamaServerBackend

    fn = FunctionInput(
        addr="0x155270",
        name="FUN_00155270",
        arch="x64",
        abi="sysv",
        bitness=64,
        code=("x += 1;\n" * 2000),
        params=["p0"],
        locals=[],
        accesses=[AccessEntry(base="p0", offset=0, size=4, raw_type="u32", mode="RW")],
    )
    valid_json = json.dumps(
        {
            "sig": {
                "ret": "void",
                "cc": "__sysv",
                "has_this": False,
                "params": [{"id": "p0", "ty": "AutoStruct_155270_0*"}],
            },
            "locals": [],
            "structs": [
                {
                    "base": "p0",
                    "name": "AutoStruct_155270_0",
                    "fields": [
                        {
                            "off": "0x0",
                            "sz": 4,
                            "kind": "data",
                            "ty": "uint32_t",
                            "ptr_to": None,
                            "arr": 1,
                        }
                    ],
                }
            ],
            "names": [],
        }
    )

    resp_truncated = MagicMock()
    resp_truncated.status_code = 200
    resp_truncated.json.return_value = {
        "choices": [{"finish_reason": "length", "message": {"content": '{"sig":'}}]
    }
    resp_ok = MagicMock()
    resp_ok.status_code = 200
    resp_ok.json.return_value = {
        "choices": [{"finish_reason": "stop", "message": {"content": valid_json}}]
    }

    backend = LlamaServerBackend(max_tokens=4096, max_code_chars=12000)
    backend.session.post = MagicMock(side_effect=[resp_truncated, resp_ok])
    res = backend.infer_one(fn)
    assert res.validation_errors == []
    assert backend.session.post.call_count == 2
    first_prompt = backend.session.post.call_args_list[0].kwargs["json"]["messages"][-1]["content"]
    second_prompt = backend.session.post.call_args_list[1].kwargs["json"]["messages"][-1]["content"]
    assert len(second_prompt) < len(first_prompt)
