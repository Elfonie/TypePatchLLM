"""Locked I/O contracts, prompt formatter, dynamic llguidance schema builder, and validator."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any, Literal

import llguidance
from pydantic import BaseModel, ConfigDict, Field

HEX_OFFSET_RE = re.compile(r"^0x[0-9a-f]+$")
C_TYPE_PATTERN = r"^[A-Za-z_][A-Za-z0-9_ :*]*$"
UNINFORMATIVE_CALLEE_PREFIXES = (
    "fun_",
    "sub_",
    "__",
    "case",
    "switch",
    "thunk_fun_",
)


def has_semantic_clues(fn: FunctionInput) -> bool:
    """Return True if the function has string literals or non-synthetic callee names."""
    if fn.graph.strings:
        return True
    return any(
        not c.strip().lower().startswith(UNINFORMATIVE_CALLEE_PREFIXES) for c in fn.graph.callees
    )


def auto_struct_name(addr: str, idx: int) -> str:
    """Return canonical clue-free AutoStruct placeholder identifier for a base index."""
    clean = addr.strip().lower().removeprefix("0x")
    clean = re.sub(r"[^0-9a-f]", "", clean) or "0"
    return f"AutoStruct_{clean}_{idx}"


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
    "You are TypePatch, a static-analysis engine for binary struct and type recovery.\n"
    "Read one stripped function (<|meta|>, <|code|>, <|access|>, <|graph|>) and output ONLY "
    "compact single-line minified JSON (no newlines, no indentation, no markdown).\n\n"
    "Rules:\n"
    "1. Every base pointer in <|access|> MUST appear in structs[] with its recovered struct name\n"
    "   and fields, and its type in sig.params/locals MUST be updated to <StructName>*.\n"
    "2. Preserve primitive C param/local types (float, double, int, uint32_t, char*) when a\n"
    "   variable is NOT a struct base in <|access|>. Use clean C types (float, uint64_t, void**),\n"
    "   never Ghidra spellings (f32, u64*, code **).\n"
    "3. Use ONLY exact lowercase hex offsets from <|access|>. Never invent offsets.\n"
    '4. Set kind="ptr", sz=<ptr_bytes> (8 on 64-bit, 4 on 32-bit), ty="<Target>*",\n'
    '   ptr_to="<Target>" ONLY for pointer-sized fields pointing to another struct; kind="vtbl",\n'
    '   ty="void**", ptr_to=null for vtable slots at +0x0; kind="data", ptr_to=null for scalars.\n'
    '5. ABI cc: "__fastcall" (x64 msvc), "__sysv" (x64 sysv), "__aapcs64" (arm64).\n'
    "6. Conservative naming: NEVER copy names from the example. Only assign domain names when\n"
    '   strings or callees clearly justify them; otherwise emit "unknown" for struct/fn names.'
)

ONE_SHOT_USER = (
    "<|meta|> arch=x64 abi=sysv bitness=64\n"
    "<|code|>\n"
    "void fn_402000(u64 p0, f32 p1, u64 p2) {\n"
    "    *(f32 *)(p0 + 0x10) = *(f32 *)(p0 + 0x10) + p1;\n"
    "    (**(code **)(*(u64 *)p0 + 0x8))(p0);\n"
    '    log_msg("%s", p2);\n'
    "}\n"
    "<|access|>\n"
    "p0: +0x0 (8B ptr, R), +0x10 (4B f32, RW)\n"
    "flags: vtable_slot_call, uses_float\n"
    "<|graph|>\n"
    "callers: none\n"
    "callees: log_msg\n"
    'strings: "%s"\n'
    "<|json|>"
)

ONE_SHOT_ASSISTANT = (
    '{"sig":{"ret":"void","cc":"__sysv","has_this":true,'
    '"params":[{"id":"p0","ty":"unknown*"},{"id":"p1","ty":"float"},{"id":"p2","ty":"char*"}]},'
    '"locals":[],'
    '"structs":[{"base":"p0","name":"unknown","fields":['
    '{"off":"0x0","sz":8,"kind":"vtbl","ty":"void**","ptr_to":null,"arr":1},'
    '{"off":"0x10","sz":4,"kind":"data","ty":"float","ptr_to":null,"arr":1}]}],'
    '"names":[{"id":"fn","name":"unknown"},{"id":"0x0","name":"vptr"}]}'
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


def _has_overlapping_accesses(entries: list[AccessEntry]) -> bool:
    by_off: dict[int, int] = {}
    for acc in entries:
        by_off[acc.offset] = max(by_off.get(acc.offset, 0), acc.size)
    sorted_items = sorted(by_off.items())
    for i in range(1, len(sorted_items)):
        prev_off, prev_sz = sorted_items[i - 1]
        cur_off, _ = sorted_items[i]
        if cur_off < prev_off + prev_sz:
            return True
    return False


ALLOWED_FIELD_SIZES = {1, 2, 4, 8, 16, 32, 64}


def _field_item_schema(
    off_schema: dict[str, Any],
    data_only: bool = False,
    locked_sz: int | None = None,
) -> dict[str, Any]:
    sz_schema: dict[str, Any] = (
        {"type": "integer", "const": locked_sz}
        if locked_sz is not None and locked_sz in ALLOWED_FIELD_SIZES
        else {"type": "integer", "enum": [1, 2, 4, 8, 16, 32, 64]}
    )
    if data_only:
        kind_schema: dict[str, Any] = {"type": "string", "const": "data"}
        ptr_to_schema: dict[str, Any] = {"type": "null"}
    else:
        kind_schema = {"type": "string", "enum": ["data", "ptr", "vtbl"]}
        ptr_to_schema = {
            "anyOf": [
                {"type": "string", "minLength": 1, "maxLength": 64},
                {"type": "null"},
            ]
        }

    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["off", "sz", "kind", "ty", "ptr_to", "arr"],
        "properties": {
            "off": off_schema,
            "sz": sz_schema,
            "kind": kind_schema,
            "ty": {"type": "string", "minLength": 1, "maxLength": 64, "pattern": C_TYPE_PATTERN},
            "ptr_to": ptr_to_schema,
            "arr": {"type": "integer", "minimum": 1, "maximum": 4096},
        },
    }


def _locked_id_tuple_schema(ids: list[str]) -> dict[str, Any]:
    """Lock an exact ordered tuple of {id, ty} objects via prefixItems (no `items` key)."""
    if not ids:
        return {"type": "array", "maxItems": 0}
    return {
        "type": "array",
        "minItems": len(ids),
        "maxItems": len(ids),
        "prefixItems": [
            {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "ty"],
                "properties": {
                    "id": {"type": "string", "const": item_id},
                    "ty": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 64,
                        "pattern": C_TYPE_PATTERN,
                    },
                },
            }
            for item_id in ids
        ],
    }


def build_dynamic_json_schema(
    fn: FunctionInput, lock_clue_free_names: bool = True
) -> dict[str, Any]:
    """Build a per-function offset-locked JSON Schema compatible with Draft 2020-12,
    llama.cpp json-schema-to-grammar, and llguidance.

    NOTE: Never include `"items"` alongside `"prefixItems"` because llama.cpp's
    `json-schema.cpp` prefers `"items"` over `"prefixItems"` when both are present.
    Using `"minItems": N, "maxItems": N, "prefixItems": [...]` enforces an exact tuple
    across Draft 2020-12, llama.cpp, and llguidance simultaneously.
    """
    ptr_bytes = fn.bitness // 8
    clue_free = lock_clue_free_names and not has_semantic_clues(fn)
    param_ids = _dedupe_preserve(list(fn.params))
    local_ids = _dedupe_preserve(list(fn.locals_))

    entries_by_base: dict[str, list[AccessEntry]] = defaultdict(list)
    offsets_by_base: dict[str, list[str]] = defaultdict(list)
    all_offsets: list[str] = []
    for acc in sorted(fn.accesses, key=lambda a: (a.base, a.offset)):
        entries_by_base[acc.base].append(acc)
        hx = acc.hex_offset
        if hx not in offsets_by_base[acc.base]:
            offsets_by_base[acc.base].append(hx)
        if hx not in all_offsets:
            all_offsets.append(hx)

    struct_local_ids = [lid for lid in local_ids if lid in offsets_by_base]
    sig_params_schema = _locked_id_tuple_schema(param_ids)
    locals_schema = _locked_id_tuple_schema(struct_local_ids)

    if offsets_by_base:
        struct_prefix_items: list[dict[str, Any]] = []
        for idx, base_id in enumerate(sorted(offsets_by_base)):
            base_entries = entries_by_base[base_id]
            base_offsets = offsets_by_base[base_id]
            max_sz_by_off: dict[str, int] = {}
            for acc in base_entries:
                hx = acc.hex_offset
                max_sz_by_off[hx] = max(max_sz_by_off.get(hx, 0), acc.size)

            field_prefix_items: list[dict[str, Any]] = []
            for off_hex in base_offsets:
                obs_sz = max_sz_by_off[off_hex]
                is_non_ptr_sz = obs_sz != ptr_bytes
                field_prefix_items.append(
                    _field_item_schema(
                        off_schema={"type": "string", "const": off_hex},
                        data_only=is_non_ptr_sz,
                        locked_sz=obs_sz,
                    )
                )
            fields_schema: dict[str, Any] = {
                "type": "array",
                "minItems": len(base_offsets),
                "maxItems": len(base_offsets),
                "prefixItems": field_prefix_items,
            }
            name_prop: dict[str, Any] = (
                {"type": "string", "const": auto_struct_name(fn.addr, idx)}
                if clue_free
                else {"type": "string", "minLength": 1, "maxLength": 64}
            )
            struct_prefix_items.append(
                {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["base", "name", "fields"],
                    "properties": {
                        "base": {"type": "string", "const": base_id},
                        "name": name_prop,
                        "fields": fields_schema,
                    },
                }
            )
        structs_schema: dict[str, Any] = {
            "type": "array",
            "minItems": len(struct_prefix_items),
            "maxItems": len(struct_prefix_items),
            "prefixItems": struct_prefix_items,
        }
    else:
        structs_schema = {"type": "array", "maxItems": 0}

    allowed_name_ids = _dedupe_preserve(["fn", *param_ids, *struct_local_ids, *all_offsets])
    if clue_free:
        names_schema: dict[str, Any] = {"type": "array", "maxItems": 0}
    else:
        names_schema = {
            "type": "array",
            "maxItems": min(len(allowed_name_ids), 24),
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
                    "ret": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 64,
                        "pattern": C_TYPE_PATTERN,
                    },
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
    """Compile a dynamic JSON Schema via llguidance JsonCompiler."""
    compiler = llguidance.JsonCompiler()
    return compiler.compile(json.dumps(schema))


def validate_patch(fn: FunctionInput, patch: TypePatchOutput) -> list[str]:
    """Verify structural, offset-grounding, ABI, and non-overlap invariants."""
    errors: list[str] = []
    allowed_params = set(fn.params)
    allowed_locals = set(fn.locals_)
    offsets_by_base: dict[str, set[str]] = defaultdict(set)
    obs_max_sz_by_base: dict[str, dict[int, int]] = defaultdict(dict)
    all_offsets: set[str] = set()
    for acc in fn.accesses:
        hx = acc.hex_offset
        offsets_by_base[acc.base].add(hx)
        all_offsets.add(hx)
        prev_obs = obs_max_sz_by_base[acc.base].get(acc.offset, 0)
        if acc.size > prev_obs:
            obs_max_sz_by_base[acc.base][acc.offset] = acc.size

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
        obs_spans = obs_max_sz_by_base[sp.base]
        for idx in range(1, len(intervals)):
            prev_start, prev_end, prev_off = intervals[idx - 1]
            cur_start, cur_end, cur_off = intervals[idx]
            if cur_start < prev_end:
                if prev_start == cur_start:
                    errors.append(
                        f"Overlapping fields in struct {sp.base}: "
                        f"{prev_off} [{prev_start}, {prev_end}) duplicates "
                        f"{cur_off} [{cur_start}, {cur_end})"
                    )
                    continue
                prev_obs_sz = obs_spans.get(prev_start, 0)
                cur_obs_sz = obs_spans.get(cur_start, 0)
                is_observed_overlap = (
                    prev_obs_sz > 0
                    and cur_obs_sz > 0
                    and prev_end <= prev_start + prev_obs_sz
                    and cur_end <= cur_start + cur_obs_sz
                )
                if not is_observed_overlap:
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
