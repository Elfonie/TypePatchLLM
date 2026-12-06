"""Locked I/O contracts, prompt formatter, dynamic llguidance schema builder, and validator."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any, Literal

import llguidance
from pydantic import BaseModel, ConfigDict, Field

HEX_OFFSET_RE = re.compile(r"^0x[0-9a-f]+$")


def normalize_hex_offset(value: int | str) -> str:
    """Format an integer or hex-like offset into canonical lowercase 0x... hex."""
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"Offset must be non-negative, got {value}")
        return f"0x{value:x}"
    raw = value.strip().lower()
    parsed = int(raw, 16) if raw.startswith("0x") else int(raw, 10)
    if parsed < 0:
        raise ValueError(f"Offset must be non-negative, got {value!r}")
    return f"0x{parsed:x}"


def parse_hex_offset(off: str) -> int | None:
    """Parse a canonical lowercase hex offset string (returns None if malformed)."""
    if not HEX_OFFSET_RE.match(off):
        return None
    return int(off, 16)


class AccessEntry(BaseModel):
    """Single pre-extracted [base + offset] memory access observed in a function."""

    base: str
    offset: int = Field(ge=0)
    size: int = Field(gt=0)
    raw_type: str
    mode: Literal["R", "W", "RW"]

    @property
    def hex_offset(self) -> str:
        return f"0x{self.offset:x}"


class CallerBinding(BaseModel):
    """Inter-procedural binding mapping a caller variable to a callee parameter."""

    caller: str
    callee: str
    src_var: str
    dst_param: str


class GraphContext(BaseModel):
    """Lightweight static call-graph and string clues for a function."""

    callers: list[str] = Field(default_factory=list)
    callees: list[str] = Field(default_factory=list)
    strings: list[str] = Field(default_factory=list)
    caller_bindings: list[CallerBinding] = Field(default_factory=list)


class FunctionInput(BaseModel):
    """Canonical per-function extraction payload."""

    model_config = ConfigDict(populate_by_name=True)

    addr: str
    name: str
    arch: str
    abi: str
    bitness: int = Field(default=64)
    code: str
    params: list[str] = Field(default_factory=list)
    locals_: list[str] = Field(default_factory=list, alias="locals")
    accesses: list[AccessEntry] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)
    graph: GraphContext = Field(default_factory=GraphContext)
    var_map: dict[str, str] = Field(default_factory=dict)
    raw_signature: str = ""
    before_c: str = ""


class ParamType(BaseModel):
    """Recovered parameter type entry."""

    id: str
    ty: str


class FunctionSignature(BaseModel):
    """Recovered function signature."""

    ret: str
    cc: str
    has_this: bool
    params: list[ParamType] = Field(default_factory=list)


class LocalType(BaseModel):
    """Recovered local variable type entry."""

    id: str
    ty: str


class StructField(BaseModel):
    """Recovered struct field layout at a specific byte offset."""

    off: str
    sz: int = Field(gt=0)
    kind: Literal["data", "ptr", "vtbl"]
    ty: str
    ptr_to: str | None = None
    arr: int = Field(default=1, ge=1)


class StructPatch(BaseModel):
    """Recovered partial struct layout attached to a base pointer variable."""

    base: str
    name: str
    fields: list[StructField] = Field(default_factory=list)


class NameEntry(BaseModel):
    """Conservative identifier rename entry (`unknown` when lacking evidence)."""

    id: str
    name: str


class TypePatchOutput(BaseModel):
    """Strict JSON annotation patch emitted per stripped function."""

    sig: FunctionSignature
    locals: list[LocalType] = Field(default_factory=list)
    structs: list[StructPatch] = Field(default_factory=list)
    names: list[NameEntry] = Field(default_factory=list)


class StitchedStruct(BaseModel):
    """Global binary-level struct merged across functions via Union-Find."""

    name: str
    size: int = Field(ge=0)
    fields: list[StructField] = Field(default_factory=list)
    source_bases: list[str] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)


class FunctionPatchRecord(BaseModel):
    """Per-function patch stored inside a BinaryPatchPlan."""

    addr: str
    orig_name: str
    var_map: dict[str, str] = Field(default_factory=dict)
    patch: TypePatchOutput
    mean_logprob: float | None = None
    confidence: float = 1.0
    validation_errors: list[str] = Field(default_factory=list)


class BinaryPatchPlan(BaseModel):
    """Whole-binary stitched annotation plan applied by Ghidra."""

    arch: str
    abi: str
    bitness: int
    structs: list[StitchedStruct] = Field(default_factory=list)
    functions: dict[str, FunctionPatchRecord] = Field(default_factory=dict)
    diagnostics: dict[str, Any] = Field(default_factory=dict)


SYSTEM_PROMPT = (
    "You are TypePatch, a precise static-analysis assistant for binary struct and type recovery.\n"
    "You read one canonicalized decompiled function (<|meta|>, <|code|>, <|access|>, <|graph|>) "
    "and output ONLY a single strict JSON annotation patch matching the provided JSON Schema.\n\n"
    "Rules:\n"
    "1. Non-destructive contract: recover types, struct layouts, and conservative names without\n"
    "   rewriting logic.\n"
    "2. Strict offset & ID grounding:\n"
    "   - Use ONLY parameter IDs, local IDs, struct bases, and exact lowercase hex offsets\n"
    "     observed in <|access|> and the function signature/body. Never invent offsets.\n"
    '   - For pointer fields pointing to another struct, set kind="ptr", sz=<pointer_bytes>\n'
    '     (8 on 64-bit, 4 on 32-bit), ty="<Target>*", ptr_to="<Target>".\n'
    "   - For C++ vtable pointer slots at +0x0 (e.g. `vtable_slot_call` flag or\n"
    '     `(***(code ***)p0)`), set kind="vtbl", sz=<pointer_bytes>, ty="void**", ptr_to=null.\n'
    '   - For scalar/data fields set kind="data", ptr_to=null, arr=1 (or element count).\n'
    "3. ABI conventions:\n"
    '   - x64 msvc: "__fastcall" (has_this=true when p0 is object/this pointer).\n'
    '   - x64 sysv / arm64: "__sysv" or "__aapcs64" (has_this=true when p0 is object ptr).\n'
    "4. Conservative naming:\n"
    "   - ONLY assign semantic names to functions, variables, or fields when supported by\n"
    "     clear evidence (string literals, imported APIs, typed ops, obvious field math).\n"
    '   - Whenever semantic evidence is missing or ambiguous, emit "unknown" in `names`\n'
    '     (or generic struct names like "unknown" if unidentifiable) rather than guessing.\n\n'
    "Worked Example:\n"
    "Input:\n"
    "<|meta|> arch=x64 abi=msvc bitness=64\n"
    "<|code|>\n"
    "void fn_1400a210(u64 p0, f32 p1) {\n"
    "    f32 v0 = *(f32 *)(p0 + 0x18) - p1;\n"
    "    *(f32 *)(p0 + 0x18) = v0;\n"
    "    if (v0 <= 0.0f) { *(u8 *)(p0 + 0x20) = 1; }\n"
    "}\n"
    "<|access|>\n"
    "p0: +0x18 (4B f32, RW), +0x20 (1B u8, W)\n"
    "flags: none\n"
    "<|graph|>\n"
    "callers: main_loop(p0->arg0)\n"
    "callees: play_sound(u32)\n"
    'strings: "player_death_sfx"\n'
    "<|json|>\n\n"
    "Output:\n"
    '{"sig":{"ret":"void","cc":"__fastcall","has_this":true,'
    '"params":[{"id":"p0","ty":"Player*"},{"id":"p1","ty":"float"}]},'
    '"locals":[{"id":"v0","ty":"float"}],'
    '"structs":[{"base":"p0","name":"Player","fields":['
    '{"off":"0x18","sz":4,"kind":"data","ty":"float","ptr_to":null,"arr":1},'
    '{"off":"0x20","sz":1,"kind":"data","ty":"bool","ptr_to":null,"arr":1}]}],'
    '"names":[{"id":"fn","name":"apply_damage"},{"id":"p0","name":"player"},'
    '{"id":"p1","name":"damage"},{"id":"v0","name":"new_health"},'
    '{"id":"0x18","name":"health"},{"id":"0x20","name":"is_dead"}]}'
)


def format_function_prompt(fn: FunctionInput) -> str:
    """Format FunctionInput into causal-ordered <|meta|>..|<json|> prompt text."""
    grouped: dict[str, list[AccessEntry]] = defaultdict(list)
    for acc in fn.accesses:
        grouped[acc.base].append(acc)

    access_lines: list[str] = []
    for base in sorted(grouped):
        entries = sorted(grouped[base], key=lambda a: (a.offset, a.size))
        parts = [f"+{a.hex_offset} ({a.size}B {a.raw_type}, {a.mode})" for a in entries]
        access_lines.append(f"{base}: {', '.join(parts)}")
    if not access_lines:
        access_lines.append("none")

    flags_str = ", ".join(fn.flags) if fn.flags else "none"
    callers_str = ", ".join(fn.graph.callers) if fn.graph.callers else "none"
    callees_str = ", ".join(fn.graph.callees) if fn.graph.callees else "none"
    strings_str = ", ".join(json.dumps(s) for s in fn.graph.strings) if fn.graph.strings else "none"

    sections = [
        f"<|meta|> arch={fn.arch} abi={fn.abi} bitness={fn.bitness}",
        "<|code|>",
        fn.code.rstrip(),
        "<|access|>",
        *access_lines,
        f"flags: {flags_str}",
        "<|graph|>",
        f"callers: {callers_str}",
        f"callees: {callees_str}",
        f"strings: {strings_str}",
        "<|json|>",
    ]
    return "\n".join(sections)


def _dedupe_preserve(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def build_dynamic_json_schema(fn: FunctionInput) -> dict[str, Any]:
    """Build a per-function offset-locked JSON Schema compatible with Draft 2020-12 & llguidance."""
    param_ids = _dedupe_preserve(list(fn.params))
    local_ids = _dedupe_preserve(list(fn.locals_))

    offsets_by_base: dict[str, list[str]] = defaultdict(list)
    all_offsets: list[str] = []
    for acc in sorted(fn.accesses, key=lambda a: (a.base, a.offset)):
        hx = acc.hex_offset
        if hx not in offsets_by_base[acc.base]:
            offsets_by_base[acc.base].append(hx)
        if hx not in all_offsets:
            all_offsets.append(hx)

    if param_ids:
        sig_params_schema: dict[str, Any] = {
            "type": "array",
            "maxItems": len(param_ids),
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "ty"],
                "properties": {
                    "id": {"type": "string", "enum": param_ids},
                    "ty": {"type": "string", "minLength": 1, "maxLength": 64},
                },
            },
        }
    else:
        sig_params_schema = {"type": "array", "maxItems": 0}

    if local_ids:
        locals_schema: dict[str, Any] = {
            "type": "array",
            "maxItems": len(local_ids),
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "ty"],
                "properties": {
                    "id": {"type": "string", "enum": local_ids},
                    "ty": {"type": "string", "minLength": 1, "maxLength": 64},
                },
            },
        }
    else:
        locals_schema = {"type": "array", "maxItems": 0}

    if offsets_by_base:
        base_branches: list[dict[str, Any]] = []
        for base_id in sorted(offsets_by_base):
            base_offsets = offsets_by_base[base_id]
            base_branches.append(
                {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["base", "name", "fields"],
                    "properties": {
                        "base": {"type": "string", "const": base_id},
                        "name": {"type": "string", "minLength": 1, "maxLength": 64},
                        "fields": {
                            "type": "array",
                            "maxItems": len(base_offsets),
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["off", "sz", "kind", "ty", "ptr_to", "arr"],
                                "properties": {
                                    "off": {"type": "string", "enum": base_offsets},
                                    "sz": {"type": "integer", "enum": [1, 2, 4, 8, 16, 32, 64]},
                                    "kind": {"type": "string", "enum": ["data", "ptr", "vtbl"]},
                                    "ty": {"type": "string", "minLength": 1, "maxLength": 64},
                                    "ptr_to": {
                                        "anyOf": [
                                            {"type": "string", "minLength": 1, "maxLength": 64},
                                            {"type": "null"},
                                        ]
                                    },
                                    "arr": {"type": "integer", "minimum": 1, "maximum": 4096},
                                },
                            },
                        },
                    },
                }
            )
        structs_items: dict[str, Any] = (
            base_branches[0] if len(base_branches) == 1 else {"anyOf": base_branches}
        )
        structs_schema: dict[str, Any] = {
            "type": "array",
            "maxItems": len(offsets_by_base),
            "items": structs_items,
        }
    else:
        structs_schema = {"type": "array", "maxItems": 0}

    allowed_name_ids = _dedupe_preserve(["fn", *param_ids, *local_ids, *all_offsets])
    names_schema: dict[str, Any] = {
        "type": "array",
        "maxItems": len(allowed_name_ids),
        "items": {
            "type": "object",
            "additionalProperties": False,
            "required": ["id", "name"],
            "properties": {
                "id": {"type": "string", "enum": allowed_name_ids},
                "name": {"type": "string", "minLength": 1, "maxLength": 64},
            },
        },
    }

    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["sig", "locals", "structs", "names"],
        "properties": {
            "sig": {
                "type": "object",
                "additionalProperties": False,
                "required": ["ret", "cc", "has_this", "params"],
                "properties": {
                    "ret": {"type": "string", "minLength": 1, "maxLength": 64},
                    "cc": {"type": "string", "minLength": 1, "maxLength": 32},
                    "has_this": {"type": "boolean"},
                    "params": sig_params_schema,
                },
            },
            "locals": locals_schema,
            "structs": structs_schema,
            "names": names_schema,
        },
    }


def compile_llguidance_grammar(schema: dict[str, Any]) -> str:
    """Compile a dynamic JSON Schema into an llguidance grammar string."""
    return llguidance.grammar_from("json_schema", json.dumps(schema))


def validate_patch(fn: FunctionInput, patch: TypePatchOutput) -> list[str]:
    """Verify structural, offset-grounding, ABI, and non-overlap invariants."""
    errors: list[str] = []
    allowed_params = set(fn.params)
    allowed_locals = set(fn.locals_)
    offsets_by_base: dict[str, set[str]] = defaultdict(set)
    all_offsets: set[str] = set()
    for acc in fn.accesses:
        hx = acc.hex_offset
        offsets_by_base[acc.base].add(hx)
        all_offsets.add(hx)

    ptr_bytes = fn.bitness // 8

    for p in patch.sig.params:
        if p.id not in allowed_params:
            errors.append(f"Invented parameter id in sig.params: {p.id!r}")

    for loc in patch.locals:
        if loc.id not in allowed_locals:
            errors.append(f"Invented local id in locals: {loc.id!r}")

    seen_bases: set[str] = set()
    for sp in patch.structs:
        if sp.base not in offsets_by_base:
            errors.append(f"Invented or unaccessed struct base: {sp.base!r}")
            continue
        if sp.base in seen_bases:
            errors.append(f"Duplicate struct entry for base {sp.base!r}")
        seen_bases.add(sp.base)

        allowed_base_offsets = offsets_by_base[sp.base]
        intervals: list[tuple[int, int, str]] = []
        for fld in sp.fields:
            off_int = parse_hex_offset(fld.off)
            if off_int is None:
                errors.append(f"Malformed hex offset {fld.off!r} in struct {sp.base}")
                continue
            if fld.off not in allowed_base_offsets:
                errors.append(f"Invented or wrong-base offset {fld.off!r} for base {sp.base!r}")
            if fld.sz <= 0:
                errors.append(f"Non-positive field size {fld.sz} at {sp.base}+{fld.off}")
            if fld.arr < 1:
                errors.append(f"Invalid array count {fld.arr} at {sp.base}+{fld.off}")
            if fld.kind in ("ptr", "vtbl") and fld.sz != ptr_bytes:
                errors.append(
                    f"Pointer-width mismatch at {sp.base}+{fld.off}: "
                    f"kind={fld.kind} has sz={fld.sz}, expected {ptr_bytes}"
                )
            span_end = off_int + fld.sz * fld.arr
            intervals.append((off_int, span_end, fld.off))

        intervals.sort(key=lambda item: (item[0], item[1]))
        for idx in range(1, len(intervals)):
            prev_start, prev_end, prev_off = intervals[idx - 1]
            cur_start, cur_end, cur_off = intervals[idx]
            if cur_start < prev_end:
                errors.append(
                    f"Overlapping fields in struct {sp.base}: "
                    f"{prev_off} [{prev_start}, {prev_end}) overlaps "
                    f"{cur_off} [{cur_start}, {cur_end})"
                )

    allowed_name_ids = {"fn", *allowed_params, *allowed_locals, *all_offsets}
    for entry in patch.names:
        if entry.id not in allowed_name_ids:
            errors.append(f"Invented id in names: {entry.id!r}")

    return errors
