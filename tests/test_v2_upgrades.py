"""Unit tests for v2.0 upgrades (evidence tags, 0-shot prompt, MIPS/BE ELF, stitcher v2)."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

from data_factory.build_full_suite import strip_elf_debug_and_symtab
from data_factory.synthesize_sft import compute_field_observability
from serving.client import InferenceResult, LlamaServerBackend, _default_cc
from serving.schema import (
    SYSTEM_PROMPT_V2,
    AccessEntry,
    CallerBinding,
    FunctionInput,
    FunctionSignature,
    GraphContext,
    ParamType,
    StructField,
    StructPatch,
    TypePatchOutput,
    extract_field_evidence_tags,
    format_function_prompt,
)
from stitcher.interprocedural import propagate_interprocedural
from stitcher.union_find import stitch_binary


def test_evidence_tags_non_p0_non_zero_vtbl_and_no_dat_fp() -> None:
    fn = FunctionInput(
        addr="0x401000",
        name="FUN_00401000",
        arch="x64",
        abi="sysv",
        bitness=64,
        raw_signature="void * fn_401000(u64 p0, u64 *p1);",
        code=(
            "void * fn_401000(u64 p0, u64 *p1) {\n"
            "  u64 *v0;\n"
            '  *p1 = (u64)"node";\n'
            "  v0 = malloc(16);\n"
            "  *(u64 *)(p1 + 1) = (u64)v0;\n"
            "  p1[2] = &PTR_FUN_00459999;\n"
            "  (**(code **)(*(u64 *)(p1 + 0x22) + 8))(p1 + 0x22);\n"
            "  free(*(void **)(p1 + 3));\n"
            "  *(u64 *)(p1 + 4) = &DAT_00a7a468;\n"
            "  if (*(u64 *)(p1 + 5) != 0) {\n"
            "    return *(void **)(p1 + 6);\n"
            "  }\n"
            "  return (void *)0;\n"
            "}"
        ),
        params=["p0", "p1"],
        locals=["v0"],
        accesses=[
            AccessEntry(base="p1", offset=0x0, size=8, raw_type="u64", mode="W"),
            AccessEntry(base="p1", offset=0x8, size=8, raw_type="u64", mode="W"),
            AccessEntry(base="p1", offset=0x10, size=8, raw_type="u64", mode="W"),
            AccessEntry(base="p1", offset=0x18, size=8, raw_type="u64", mode="R"),
            AccessEntry(base="p1", offset=0x20, size=8, raw_type="u64", mode="W"),
            AccessEntry(base="p1", offset=0x28, size=8, raw_type="u64", mode="R"),
            AccessEntry(base="p1", offset=0x30, size=8, raw_type="u64", mode="R"),
            AccessEntry(base="p1", offset=0x110, size=8, raw_type="u64", mode="R"),
        ],
    )
    tags = extract_field_evidence_tags(fn)
    assert "addr_store" in tags[("p1", 0x0)]
    assert "addr_store" in tags[("p1", 0x8)]
    assert "vtbl_store" in tags[("p1", 0x10)]
    assert "ptr_api" in tags[("p1", 0x18)]
    # &DAT_... must NOT falsely trigger addr_store
    assert "addr_store" not in tags[("p1", 0x20)]
    # bare != 0 on u64 must stay unobservable
    assert tags[("p1", 0x28)] == []
    assert "ptr_ret" in tags[("p1", 0x30)]
    # non-p0 and non-0x0 vtable call (p1 + 0x22 * 8 == p1 + 0x110)
    assert "vtbl_call" in tags[("p1", 0x110)]

    obs = compute_field_observability(fn)
    assert obs[("p1", 0x10)]["has_vtable_call"] is True
    assert obs[("p1", 0x110)]["has_vtable_call"] is True
    assert obs[("p1", 0x20)]["has_deref_chain"] is False
    assert obs[("p1", 0x28)]["has_deref_chain"] is False
    assert obs[("p1", 0x30)]["has_deref_chain"] is True

    hinted = format_function_prompt(fn, include_hints=True)
    plain = format_function_prompt(fn, include_hints=False)
    assert "vtbl_call]" in hinted
    assert "vtbl_call" not in plain


def test_llama_backend_v2_zero_shot_and_mips_cc(monkeypatch: Any) -> None:
    assert _default_cc("o32", "mips32", bitness=32) == "__o32"
    assert _default_cc("n64", "mips64", bitness=64) == "__n64"

    captured: dict[str, Any] = {}

    class FakeResp:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            content = json.dumps(
                {
                    "sig": {
                        "ret": "void",
                        "cc": "__o32",
                        "has_this": True,
                        "params": [{"id": "p0", "ty": "unknown*"}],
                    },
                    "locals": [],
                    "structs": [
                        {
                            "base": "p0",
                            "name": "AutoStruct_400100_0",
                            "fields": [
                                {
                                    "off": "0x0",
                                    "sz": 4,
                                    "kind": "vtbl",
                                    "ty": "void**",
                                    "ptr_to": None,
                                    "arr": 1,
                                }
                            ],
                        }
                    ],
                    "names": [],
                }
            )
            return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}

    backend = LlamaServerBackend(model="typepatch-lfm3-1.7b-v2-Q4_K_M", prompt_version="auto")
    assert backend._effective_prompt_version() == "v2"

    def fake_post(url: str, json: dict[str, Any], timeout: float) -> FakeResp:
        captured.update(json)
        return FakeResp()

    monkeypatch.setattr(backend.session, "post", fake_post)
    fn = FunctionInput(
        addr="0x400100",
        name="FUN_00400100",
        arch="mips32",
        abi="o32",
        bitness=32,
        code="void fn_400100(u32 p0) { (**(code **)(*(u32 *)p0 + 4))(p0); }",
        params=["p0"],
        locals=[],
        accesses=[AccessEntry(base="p0", offset=0, size=4, raw_type="u32", mode="R")],
        flags=["vtable_slot_call"],
    )
    res = backend.infer_one(fn)
    assert res.validation_errors == []
    assert captured["cache_prompt"] is True
    assert len(captured["messages"]) == 2
    assert captured["messages"][0]["content"] == SYSTEM_PROMPT_V2
    assert "[vtbl_call]" in captured["messages"][1]["content"]


def test_strip_elf_big_endian_mips32(tmp_path: Path) -> None:
    # Minimal valid big-endian ELF32: .text (SHF_ALLOC), .debug_info (non-ALLOC), .shstrtab
    shstr = b"\x00.text\x00.debug_info\x00.shstrtab\x00"
    text_data = b"\x03\xe0\x00\x08\x00\x00\x00\x00"  # jr ra; nop (BE)
    dbg_data = b"DWARF_BE_DEBUG_PAYLOAD_TO_STRIP"
    ehdr_sz = 52
    text_off = ehdr_sz
    dbg_off = text_off + len(text_data)
    shstr_off = dbg_off + len(dbg_data)
    while (shstr_off + len(shstr)) % 4 != 0:
        shstr += b"\x00"
    shoff = shstr_off + len(shstr)

    ehdr = bytearray(ehdr_sz)
    ehdr[0:16] = b"\x7fELF\x01\x02\x01" + b"\x00" * 9  # ELF32, ELFDATA2MSB (BE)
    struct.pack_into(
        ">HHIIIIIHHHHHH", ehdr, 16, 2, 8, 1, 0x400000, 0, shoff, 0, 52, 0, 0, 40, 4, 3
    )

    sh_fmt = ">IIIIIIIIII"
    shdrs = b"".join(
        [
            struct.pack(sh_fmt, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
            struct.pack(sh_fmt, 1, 1, 0x6, 0x400000, text_off, len(text_data), 0, 0, 4, 0),
            struct.pack(sh_fmt, 7, 1, 0x0, 0, dbg_off, len(dbg_data), 0, 0, 1, 0),
            struct.pack(sh_fmt, 19, 3, 0x0, 0, shstr_off, len(shstr), 0, 0, 1, 0),
        ]
    )
    src = tmp_path / "mips_be.elf"
    dst = tmp_path / "mips_be_stripped.elf"
    src.write_bytes(bytes(ehdr) + text_data + dbg_data + shstr + shdrs)

    strip_elf_debug_and_symtab(src, dst)
    out = dst.read_bytes()
    assert b"DWARF_BE_DEBUG_PAYLOAD_TO_STRIP" not in out
    assert text_data in out
    out_shoff = struct.unpack_from(">I", out, 32)[0]
    out_shent, out_shnum, out_shstrndx = struct.unpack_from(">HHH", out, 46)
    assert out_shnum == 3
    assert out_shstrndx == 2
    assert out_shoff + out_shnum * out_shent == len(out)


def test_stitcher_v2_vtbl_merge_field_load_subobject_and_ret() -> None:
    def _res(
        addr: str,
        fields: list[StructField],
        ret: str = "void",
        params: list[ParamType] | None = None,
    ) -> InferenceResult:
        patch = TypePatchOutput(
            sig=FunctionSignature(
                ret=ret,
                cc="__sysv",
                has_this=True,
                params=params or [ParamType(id="p0", ty="unknown*")],
            ),
            locals=[],
            structs=[StructPatch(base="p0", name="unknown", fields=fields)],
            names=[],
        )
        return InferenceResult(patch=patch, raw_json=patch.model_dump_json())

    fn_ctor = FunctionInput(
        addr="0x401000",
        name="FUN_00401000",
        arch="x64",
        abi="sysv",
        bitness=64,
        code="void fn_401000(u64 p0) { *(u64 *)p0 = &PTR_FUN_00450000; }",
        params=["p0"],
        locals=[],
        accesses=[AccessEntry(base="p0", offset=0x0, size=8, raw_type="u64", mode="W")],
        graph=GraphContext(
            caller_bindings=[
                CallerBinding(
                    caller="0x401000",
                    callee="0x402000",
                    src_var="",
                    dst_param="p0",
                    kind="field_load",
                    src_base="p0",
                    src_off=0x8,
                ),
                CallerBinding(
                    caller="0x401000",
                    callee="0x403000",
                    src_var="",
                    dst_param="p0",
                    kind="subobject_addr",
                    src_base="p0",
                    src_off=0x10,
                ),
            ]
        ),
    )
    fn_dtor = FunctionInput(
        addr="0x401100",
        name="FUN_00401100",
        arch="x64",
        abi="sysv",
        bitness=64,
        code=(
            "void fn_401100(u64 p0) {\n"
            "  *(u64 *)p0 = &PTR_FUN_00450000;\n"
            "  *(u64 *)(p0 + 0x18) = FUN_00402000();\n"
            "}"
        ),
        params=["p0"],
        locals=[],
        accesses=[
            AccessEntry(base="p0", offset=0x0, size=8, raw_type="u64", mode="W"),
            AccessEntry(base="p0", offset=0x18, size=8, raw_type="u64", mode="W"),
        ],
    )
    fn_child = FunctionInput(
        addr="0x402000",
        name="FUN_00402000",
        arch="x64",
        abi="sysv",
        bitness=64,
        code="u64 fn_402000(u64 p0) { return *(u64 *)(p0 + 4); }",
        params=["p0"],
        locals=[],
        accesses=[AccessEntry(base="p0", offset=0x4, size=4, raw_type="u32", mode="R")],
    )
    fn_sub = FunctionInput(
        addr="0x403000",
        name="FUN_00403000",
        arch="x64",
        abi="sysv",
        bitness=64,
        code="void fn_403000(u64 p0) { *(u8 *)p0 = 1; }",
        params=["p0"],
        locals=[],
        accesses=[AccessEntry(base="p0", offset=0x0, size=1, raw_type="u8", mode="W")],
    )

    # Disconnected ctor and dtor share PTR_FUN_00450000 -> must merge via vtable symbol!
    # Subobject at p0+0x10 has u8 at +0x0, so must NOT merge with ctor (vtbl at +0x0).
    results = {
        "0x401000": _res(
            "0x401000",
            [StructField(off="0x0", sz=8, kind="vtbl", ty="void**", ptr_to=None)],
        ),
        "0x401100": _res(
            "0x401100",
            [
                StructField(off="0x0", sz=8, kind="vtbl", ty="void**", ptr_to=None),
                StructField(off="0x18", sz=8, kind="data", ty="uint64_t", ptr_to=None),
            ],
        ),
        "0x402000": _res(
            "0x402000",
            [StructField(off="0x4", sz=4, kind="data", ty="uint32_t", ptr_to=None)],
            ret="Widget*",
        ),
        "0x403000": _res(
            "0x403000",
            [StructField(off="0x0", sz=1, kind="data", ty="uint8_t", ptr_to=None)],
        ),
    }

    funcs = [fn_ctor, fn_dtor, fn_child, fn_sub]
    plan = stitch_binary(funcs, results, arch="x64", abi="sysv", bitness=64)
    assert plan.diagnostics["vtable_merges"] >= 1
    ctor_st = next(s for s in plan.structs if "0x401000:p0" in s.source_bases)
    assert "0x401100:p0" in ctor_st.source_bases
    assert "0x403000:p0" not in ctor_st.source_bases

    # Pass-2 interprocedural propagation promotes +0x18 from callee Widget* return type!
    _, updated = propagate_interprocedural(
        funcs, results, plan, arch="x64", abi="sysv", bitness=64
    )
    dtor_flds = {f.off: f for f in updated["0x401100"].patch.structs[0].fields}
    assert dtor_flds["0x18"].kind == "ptr"
    assert dtor_flds["0x18"].ty == "Widget*"


def test_zero_shot_dataset_and_prompt_masking() -> None:
    from train.rlcr_grpo_lfm3 import build_chat_prompt_text
    from train.sft_lfm3 import SftJsonlDataset

    class _MockTokenizer:
        eos_token = "<|eos|>"

        def apply_chat_template(
            self,
            msgs: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            enable_thinking: bool = False,
        ) -> str:
            del tokenize, add_generation_prompt, enable_thinking
            parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in msgs]
            return "".join(parts) + "<assistant>"

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [ord(ch) for ch in text]

        def decode(self, ids: list[int]) -> str:
            return "".join(chr(i) for i in ids)

    tok = _MockTokenizer()
    prompts_cfg = {
        "PROMPT_VERSION": "v2",
        "SYSTEM_PROMPT": "SYS",
        "ONE_SHOT_USER": None,
        "ONE_SHOT_ASSISTANT": None,
    }
    chat_txt = build_chat_prompt_text(tok, "FN_PROMPT", prompts_cfg)
    assert chat_txt == "<system>SYS</system><user>FN_PROMPT</user><assistant>"

    rec = {"prompt": "FN_PROMPT", "target_json": '{"sig":{}}'}
    ds = SftJsonlDataset([rec], tok, prompts_cfg, max_len=2560, verify_mask=True)
    assert len(ds) == 1
    full_ids, labels = ds[0]
    prompt_len = len(chat_txt)
    target_str = rec["target_json"] + tok.eos_token
    assert len(full_ids) == prompt_len + len(target_str)
    assert labels[:prompt_len] == [-100] * prompt_len
    assert tok.decode(labels[prompt_len:]) == target_str


def test_reward_config_ptr_vtbl_weight() -> None:
    from train.grpo_rewards import RewardConfig, score_field_outcome

    ptr_field = StructField(off="0x8", sz=8, kind="ptr", ty="void*", ptr_to=None)
    data_field = StructField(off="0x0", sz=4, kind="data", ty="int32_t", ptr_to=None)
    gt_ptr = {"kind": "ptr", "ty": "Node*", "sz": 8}
    gt_data = {"kind": "data", "ty": "int32_t", "sz": 4}
    obs = {"has_deref_chain": True, "has_vtable_call": False}

    default_cfg = RewardConfig()
    assert score_field_outcome(ptr_field, gt_ptr, obs, config=default_cfg)[0] == 1.0
    assert score_field_outcome(data_field, gt_data, obs, config=default_cfg)[0] == 1.0

    boost_cfg = RewardConfig(r_correct_ptr_vtbl=1.5)
    assert score_field_outcome(ptr_field, gt_ptr, obs, config=boost_cfg)[0] == 1.5
    assert score_field_outcome(data_field, gt_data, obs, config=boost_cfg)[0] == 1.0


def test_evidence_tags_vtbl_slot_zero_and_subscript_deref() -> None:
    fn = FunctionInput(
        addr="0x404f20",
        name="FUN_00404f20",
        arch="x86",
        abi="msvc",
        bitness=32,
        raw_signature="void __thiscall fn_404f20(void *p0, int *p1);",
        code=(
            "void __thiscall fn_404f20(void *p0, int *p1) {\n"
            "  int *v1;\n"
            "  int *v3;\n"
            "  if (p1[9] != 0) {\n"
            "    *(int *)(p1[9] + 0x28) = p1[10];\n"
            "  }\n"
            "  v3 = (int *)(**(code **)(*p1 + 8))();\n"
            "  v1 = (int *)p1[0xc];\n"
            "  (**(code **)(*(int *)p0 + 0x18))();\n"
            "  (**(code **)(*v1 + 0xc))(p1);\n"
            "  (**(code **)(*v3 + 0x18))();\n"
            "}"
        ),
        params=["p0", "p1"],
        locals=["v1", "v3"],
        accesses=[
            AccessEntry(base="p0", offset=0x0, size=4, raw_type="u32", mode="R"),
            AccessEntry(base="p1", offset=0x0, size=4, raw_type="u32", mode="R"),
            AccessEntry(base="p1", offset=0x24, size=4, raw_type="u32", mode="R"),
            AccessEntry(base="p1", offset=0x30, size=4, raw_type="u32", mode="R"),
            AccessEntry(base="v1", offset=0x0, size=4, raw_type="u32", mode="R"),
            AccessEntry(base="v3", offset=0x0, size=4, raw_type="u32", mode="R"),
        ],
    )
    tags = extract_field_evidence_tags(fn)
    assert "vtbl_call" in tags[("p0", 0x0)]
    assert "vtbl_call" in tags[("p1", 0x0)]
    assert "vtbl_call" in tags[("v1", 0x0)]
    assert "vtbl_call" in tags[("v3", 0x0)]
    assert "deref" in tags[("p1", 0x24)]
    assert "deref" in tags[("p1", 0x30)]
    assert "vtbl_call" not in tags[("p1", 0x30)]


def test_evidence_tags_inline_additive_rhs_and_double_deref_prefix() -> None:
    fn = FunctionInput(
        addr="0x108fd0",
        name="FUN_00108fd0",
        arch="x64",
        abi="sysv",
        bitness=64,
        raw_signature="void fn_108fd0(long p0, int v1, int v2, long v3);",
        code=(
            "void fn_108fd0(long p0, int v1, int v2, long v3) {\n"
            "  f32 *v3_p;\n"
            "  f32 *v6;\n"
            "  f32 *v4;\n"
            "  v4 = (f32 *)((long)v2 * 0x30 + *(long *)(p0 + 8));\n"
            "  *v4 = 0.0;\n"
            "  v6 = (f32 *)((long)*(int *)((long)v1 * 0x20 + *(long *)(v3 + 0x30) + 0x1c) * 0x30\n"
            "               + *(long *)(p0 + 0x10));\n"
            "  *v6 = 1.0;\n"
            "}"
        ),
        params=["p0"],
        locals=["v4", "v6"],
        accesses=[
            AccessEntry(base="p0", offset=0x8, size=8, raw_type="u64", mode="R"),
            AccessEntry(base="p0", offset=0x10, size=8, raw_type="u64", mode="R"),
        ],
    )
    tags = extract_field_evidence_tags(fn)
    assert "deref" in tags[("p0", 0x8)]
    assert "deref" in tags[("p0", 0x10)]


def test_evidence_tags_double_ptr_load_memcpy_free_and_f32_ptr() -> None:
    fn_api = FunctionInput(
        addr="0x103740",
        name="FUN_00103740",
        arch="x64",
        abi="sysv",
        bitness=64,
        raw_signature="void fn_103740(u64 *p0);",
        code=(
            "void fn_103740(u64 *p0) {\n"
            "  void *v0;\n"
            "  void *v1;\n"
            "  v1 = *(void **)(p0 + 0x38);\n"
            "  v0 = (void *)FUN_0010db50((long)p0[1] << 3);\n"
            "  memcpy(v0, v1, p0[1]);\n"
            "  free(v1);\n"
            "}"
        ),
        params=["p0"],
        locals=["v0", "v1"],
        accesses=[
            AccessEntry(base="p0", offset=0x8, size=8, raw_type="u64", mode="R"),
            AccessEntry(base="p0", offset=0x38, size=8, raw_type="u64", mode="R"),
        ],
    )
    # Note: p0 is `u64 *p0` so p0 + 0x38 unscaled vs byte cast -> test byte cast (long)p0 + 0x38 too
    fn_api_byte = fn_api.model_copy(
        update={
            "code": fn_api.code.replace("*(void **)(p0 + 0x38)", "*(void **)((long)p0 + 0x38)"),
        }
    )
    tags_api = extract_field_evidence_tags(fn_api_byte)
    assert "ptr_api" in tags_api[("p0", 0x38)]
    assert "ptr_api" not in tags_api[("p0", 0x8)]

    fn_flt = FunctionInput(
        addr="0x10a440",
        name="FUN_0010a440",
        arch="x64",
        abi="sysv",
        bitness=64,
        raw_signature="void fn_10a440(long p0, f32 *p1);",
        code=(
            "void fn_10a440(long p0, f32 *p1) {\n"
            "  f32 *v2;\n"
            "  v2 = *(f32 **)(p0 + 8);\n"
            "  *v2 = *v2 - *p1;\n"
            "}"
        ),
        params=["p0", "p1"],
        locals=["v2"],
        accesses=[
            AccessEntry(base="p0", offset=0x8, size=8, raw_type="f32", mode="R"),
            AccessEntry(base="p1", offset=0x0, size=4, raw_type="f32", mode="R"),
            AccessEntry(base="v2", offset=0x0, size=4, raw_type="f32", mode="RW"),
        ],
    )
    tags_flt = extract_field_evidence_tags(fn_flt)
    assert "deref" in tags_flt[("p0", 0x8)]
    assert "float_op" not in tags_flt[("p0", 0x8)]


def test_evidence_tags_liveness_eq_guard_and_stride_preference() -> None:
    fn = FunctionInput(
        addr="0x3fea8",
        name="FUN_0003fea8",
        arch="mips32",
        abi="o32",
        bitness=32,
        raw_signature="void fn_3fea8(int *p2, u64 *p4, int v4);",
        code=(
            "void fn_3fea8(int *p2, u64 *p4, int v4) {\n"
            "  int v2;\n"
            "  int v5;\n"
            "  int v11;\n"
            "  int v16;\n"
            "  v2 = p2[2];\n"
            "  if (*p2 == 5) {\n"
            "    v5 = FUN_000698e8(p2[2], &v11);\n"
            "  }\n"
            "  v2 = FUN_00053850(p2[2]);\n"
            "  *(u32 *)(v2 + v4 * 4) = 0;\n"
            "  v16 = *(int *)(p4 + 4);\n"
            "}"
        ),
        params=["p2", "p4"],
        locals=["v2", "v16"],
        accesses=[
            AccessEntry(base="p2", offset=0x0, size=4, raw_type="u32", mode="R"),
            AccessEntry(base="p2", offset=0x8, size=4, raw_type="u32", mode="R"),
            AccessEntry(base="p4", offset=0x4, size=4, raw_type="f32", mode="R"),
            AccessEntry(base="p4", offset=0x20, size=4, raw_type="u32", mode="R"),
        ],
    )
    tags = extract_field_evidence_tags(fn)
    assert "deref" not in tags[("p2", 0x8)]
    assert "addr_store" not in tags[("p2", 0x0)]

    # Verify stride preference on nested deref: u64 *p4; *(int *)(*(int **)(p4 + 4)) -> +32 not +4
    fn_stride = FunctionInput(
        addr="0x2874c",
        name="FUN_0002874c",
        arch="arm32",
        abi="aapcs",
        bitness=32,
        raw_signature="void fn_2874c(u64 *p4);",
        code=(
            "void fn_2874c(u64 *p4) {\n"
            "  int v16;\n"
            "  v16 = *(int *)(*(int **)(p4 + 4));\n"
            "}"
        ),
        params=["p4"],
        locals=["v16"],
        accesses=[
            AccessEntry(base="p4", offset=0x4, size=4, raw_type="u32", mode="R"),
            AccessEntry(base="p4", offset=0x20, size=4, raw_type="u32", mode="R"),
        ],
    )
    tags_stride = extract_field_evidence_tags(fn_stride)
    assert "deref" in tags_stride[("p4", 0x20)]
    assert "deref" not in tags_stride[("p4", 0x4)]


def test_stitcher_pass2_base_idx_and_thunk_call_promotion() -> None:
    fn_caller = FunctionInput(
        addr="0x401000",
        name="FUN_00401000",
        arch="x64",
        abi="sysv",
        bitness=64,
        raw_signature="void fn_401000(u64 *p0);",
        code="void fn_401000(u64 *p0) { thunk_FUN_00402000(p0[2]); }",
        params=["p0"],
        locals=[],
        accesses=[AccessEntry(base="p0", offset=0x10, size=8, raw_type="u64", mode="R")],
    )
    fn_callee = FunctionInput(
        addr="0x402000",
        name="FUN_00402000",
        arch="x64",
        abi="sysv",
        bitness=64,
        raw_signature="void fn_402000(u64 *p0);",
        code="void fn_402000(u64 *p0) { *p0 = 1; }",
        params=["p0"],
        locals=[],
        accesses=[AccessEntry(base="p0", offset=0x0, size=4, raw_type="u32", mode="W")],
    )
    patch_caller = TypePatchOutput(
        sig=FunctionSignature(
            ret="void",
            cc="__sysv",
            has_this=False,
            params=[ParamType(id="p0", ty="Holder*")],
        ),
        locals=[],
        structs=[
            StructPatch(
                base="p0",
                name="Holder",
                fields=[StructField(off="0x10", sz=8, kind="data", ty="uint64_t", ptr_to=None)],
            )
        ],
        names=[],
    )
    patch_callee = TypePatchOutput(
        sig=FunctionSignature(
            ret="void",
            cc="__sysv",
            has_this=False,
            params=[ParamType(id="p0", ty="Widget*")],
        ),
        locals=[],
        structs=[
            StructPatch(
                base="p0",
                name="Widget",
                fields=[StructField(off="0x0", sz=4, kind="data", ty="uint32_t", ptr_to=None)],
            )
        ],
        names=[],
    )
    results = {
        "0x401000": InferenceResult(patch=patch_caller, raw_json=patch_caller.model_dump_json()),
        "0x402000": InferenceResult(patch=patch_callee, raw_json=patch_callee.model_dump_json()),
    }
    funcs = [fn_caller, fn_callee]
    plan = stitch_binary(funcs, results, arch="x64", abi="sysv", bitness=64)
    _, updated = propagate_interprocedural(
        funcs, results, plan, arch="x64", abi="sysv", bitness=64
    )
    caller_flds = {f.off: f for f in updated["0x401000"].patch.structs[0].fields}
    assert caller_flds["0x10"].kind == "ptr"
    assert caller_flds["0x10"].ty == "Widget*"
