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
    """Inter-procedural binding mapping a caller variable or field to a callee parameter."""

    caller: str
    callee: str
    src_var: str = ""
    dst_param: str
    kind: str = "var"
    src_base: str | None = None
    src_off: int | None = None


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


SYSTEM_PROMPT_V2 = (
    "You are TypePatch, a static-analysis engine for binary struct and type recovery.\n"
    "Read one stripped function (<|meta|>, <|code|>, <|access|>, <|graph|>) and output ONLY "
    "compact single-line minified JSON (no newlines, no indentation, no markdown).\n\n"
    "Rules:\n"
    "1. Every base pointer in <|access|> MUST appear in structs[] with its recovered struct name\n"
    "   and fields, and its type in sig.params/locals MUST be updated to <StructName>*.\n"
    "2. Preserve primitive C param/local types (float, double, int, uint32_t, char*, size_t) when\n"
    "   a variable is NOT a struct base in <|access|>. Use clean C types, never Ghidra spellings.\n"
    "3. Use ONLY exact lowercase hex offsets from <|access|>. Never invent offsets.\n"
    '4. Access tags in [] show static evidence: [vtbl_call]/[vtbl_store] -> kind="vtbl",\n'
    '   ty="void**", ptr_to=null; [deref]/[ptr_api]/[addr_store]/[ptr_ret] -> kind="ptr",\n'
    '   sz=<ptr_bytes>, ty="<Target>*", ptr_to="<Target>" (or null for void*/char*); otherwise\n'
    '   kind="data", ptr_to=null for scalars/arrays (abstain when unobservable).\n'
    '5. ABI cc: "__fastcall" (x64 msvc), "__thiscall"/"__cdecl" (x86 msvc),\n'
    '   "__sysv" (sysv/ppc/riscv), "__aapcs64" (arm64), "__aapcs" (arm32), "__o32" (mips32).\n'
    "6. Conservative naming: Only assign domain names when strings or callees clearly justify\n"
    '   them; otherwise emit "unknown" for struct/fn names (or AutoStruct_* when clue-free).'
)

_EVIDENCE_VAR_DECL_PTR_RE = re.compile(
    r"(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_]*(?:\s+[A-Za-z_][A-Za-z0-9_]*)*)\s*(\*+)\s*([pv]\d+)\b"
)
_EVIDENCE_PTR_LOAD_ZERO_RE = re.compile(
    r"\b([pv]\d+)\s*(?<![=!<>])=(?!=)\s*(?:\([^;()=]+\)\s*)?\*\s*(?:\(([^;()]+\*)\)\s*)?(?:\(\s*([pv]\d+)\s*\)|([pv]\d+))\s*$"
)
_EVIDENCE_PTR_LOAD_OFF_RE = re.compile(
    r"\b([pv]\d+)\s*(?<![=!<>])=(?!=)\s*(?:\([^;()=]+\)\s*)?\*\s*\(([^;()]+\*)\)\s*"
    r"\(\s*(?:(\([A-Za-z_][A-Za-z0-9_\s]*\))\s*)?([pv]\d+)\s*\+\s*(0x[0-9a-fA-F]+|\d+)\s*\)\s*$"
)
_EVIDENCE_PTR_INDEX_LOAD_RE = re.compile(
    r"\b([pv]\d+)\s*(?<![=!<>])=(?!=)\s*(?:\([^;()=]+\)\s*)?([pv]\d+)\s*\[\s*(0x[0-9a-fA-F]+|\d+)\s*\]\s*$"
)
_EVIDENCE_DIRECT_DEREF_RE = re.compile(
    r"\*\s*\([^)]+\*\)\(\s*(?:\([A-Za-z_][A-Za-z0-9_\s]*\)\s*)?([pv]\d+)(?:\s*\+\s*(0x[0-9a-fA-F]+|\d+))?\s*\)"
    r"|\b([pv]\d+)\s*\[\s*(0x[0-9a-fA-F]+|\d+|[A-Za-z_]\w*)\s*\]"
    r"|(?<![A-Za-z0-9_*])\*\s*([pv]\d+)\b"
)
_EVIDENCE_NESTED_DEREF_RE = re.compile(
    r"\*\s*\((?!\s*code\s*\*)[^)]+\*\)\s*\(\s*\*\s*\([^)]+\*\)\s*\(?\s*([pv]\d+)(?:\s*\+\s*(0x[0-9a-fA-F]+|\d+))?\s*\)?"
    r"|\*\*\s*\([^)]+\*\*\)\s*\(?\s*([pv]\d+)(?:\s*\+\s*(0x[0-9a-fA-F]+|\d+))?\s*\)?"
    r"|\(\s*\*\s*\([^)]+\*\)\s*\(?\s*([pv]\d+)(?:\s*\+\s*(0x[0-9a-fA-F]+|\d+))?\s*\)?\s*\)\s*\["
    r"|\(\s*\*([pv]\d+)\s*\)\s*\["
    r"|\b([pv]\d+)\s*\[\s*(0x[0-9a-fA-F]+|\d+)\s*\]\s*\["
    r"|\*\s*\((?!\s*code\s*\*)[^)]+\*\)\s*\(\s*([pv]\d+)\s*\[\s*(0x[0-9a-fA-F]+|\d+)\s*\](?:\s*[+-]\s*(?:0x[0-9a-fA-F]+|\d+))?\s*\)"
)
_EVIDENCE_VTABLE_CALL_OFF_RE = re.compile(
    r"\(\s*\*{2,3}\s*\(\s*code\s*\*+\s*\)\s*\(\s*\*\s*\([^)]+\*\)\s*\(\s*([pv]\d+)\s*\+\s*(0x[0-9a-fA-F]+|\d+)\s*\)(?:\s*\+\s*(?:0x[0-9a-fA-F]+|\d+))?\s*\)"
)
_EVIDENCE_VTABLE_CALL_ZERO_RE = re.compile(
    r"\(\s*\*{2,3}\s*\(\s*code\s*\*+\s*\)\s*\(\s*\*\s*(?:\([^)]+\*\)\s*)?\(?\s*([pv]\d+)\s*\)?(?:\s*\+\s*(?:0x[0-9a-fA-F]+|\d+))?\s*\)"
)
_EVIDENCE_VTABLE_CALL_IDX_RE = re.compile(
    r"\(\s*\*{2,3}\s*\(\s*code\s*\*+\s*\)\s*\(\s*([pv]\d+)\s*\[\s*(0x[0-9a-fA-F]+|\d+)\s*\](?:\s*\+\s*(?:0x[0-9a-fA-F]+|\d+))?\s*\)"
)
_EVIDENCE_VTABLE_CALL_DIRECT_RE = re.compile(
    r"\(\s*\*{2,3}\s*\(\s*code\s*\*+\s*\)\s*\*\s*(?:\([^)]+\*\)\s*)?\(?\s*([pv]\d+)(?:\s*\+\s*(0x[0-9a-fA-F]+|\d+))?\s*\)?"
)
_EVIDENCE_VTABLE_TEMP_CALL_RE = re.compile(
    r"\(\s*\*{1,2}\s*\(\s*code\s*\*+\s*\)\s*\(\s*([pv]\d+)(?:\s*\+\s*(?:0x[0-9a-fA-F]+|\d+))?\s*\)"
)
_PTR_API_ARG_INDICES: dict[str, tuple[int, ...]] = {
    "free": (0,),
    "realloc": (0,),
    "memset": (0,),
    "strlen": (0,),
    "strdup": (0,),
    "puts": (0,),
    "fclose": (0,),
    "strchr": (0,),
    "strrchr": (0,),
    "delete": (0,),
    "operator_delete": (0,),
    "_zdlpv": (0,),
    "_zdapv": (0,),
    "printf": (0,),
    "sprintf": (0,),
    "memcpy": (0, 1),
    "memmove": (0, 1),
    "memcmp": (0, 1),
    "strcmp": (0, 1),
    "strncmp": (0, 1),
    "strcasecmp": (0, 1),
    "strcpy": (0, 1),
    "strncpy": (0, 1),
    "strcat": (0, 1),
    "strncat": (0, 1),
    "strstr": (0, 1),
    "fopen": (0, 1),
    "fputs": (0, 1),
    "fprintf": (0, 1),
    "sscanf": (0, 1),
    "snprintf": (0, 2),
    "vsnprintf": (0, 2),
    "fgets": (0, 2),
    "fread": (0, 3),
    "fwrite": (0, 3),
    "qsort": (0, 3),
    "bsearch": (0, 1, 4),
}
_PTR_API_CALL_RE = re.compile(r"\b(PTR_free[A-Za-z0-9_]*|[A-Za-z_][A-Za-z0-9_]*)\s*\(")
_EVIDENCE_PTR_API_FIELD_EXPR_RE = re.compile(
    r"^\s*(?:\*\s*\(([^)]+\*)\)\s*\(?\s*(?:(\([A-Za-z_][A-Za-z0-9_\s]*\))\s*)?([pv]\d+)(?:\s*\+\s*(0x[0-9a-fA-F]+|\d+))?\s*\)?"
    r"|\*\s*([pv]\d+)"
    r"|([pv]\d+)\s*\[\s*(0x[0-9a-fA-F]+|\d+)\s*\])\s*$"
)
_EVIDENCE_STORE_FIELD_RE = re.compile(
    r"(?:\*\s*\(([^)]+\*)\)\s*\(?\s*(?:(\([A-Za-z_][A-Za-z0-9_\s]*\))\s*)?([pv]\d+)(?:\s*\+\s*(0x[0-9a-fA-F]+|\d+))?\s*\)?"
    r"|(?<![A-Za-z0-9_*])\*\s*([pv]\d+)|\b([pv]\d+)\s*\[\s*(0x[0-9a-fA-F]+|\d+)\s*\])\s*(?<![=!<>])=(?!=)\s*([^;{}]+)(?:;|$)"
)
_EVIDENCE_VTABLE_EXPLICIT_RHS_RE = re.compile(
    r"(?:&?\s*(?:[A-Za-z0-9_:]*::)?v[f]?table\b|_ZTV[A-Za-z0-9_]+|code\s*\*\*|undefined\s*\*\*\*)"
)
_EVIDENCE_VTABLE_PTR_GLOBAL_RE = re.compile(r"&?\s*PTR_[A-Za-z0-9_]+\b")
_EVIDENCE_PTR_ADDR_RHS_RE = re.compile(
    r'(?:"[^"]*"|&\s*[pv]\d+\b|'
    r"\b(?:malloc|calloc|realloc|strdup|operator_new|_Znwm|_Znam|PTR_[A-Za-z0-9_]+)\b)"
)
_EVIDENCE_VAR_ADDR_INIT_RE = re.compile(
    r'\b([pv]\d+)\s*(?<![=!<>])=(?!=)\s*(?:"[^"]*"|&\s*[pv]\d+\b|'
    r"(?:\([^)]+\)\s*)?(?:malloc|calloc|realloc|strdup|operator_new|_Znwm|_Znam)\s*\(|"
    r"&?\s*PTR_[A-Za-z0-9_]+)"
)
_EVIDENCE_ADDR_CMP_FIELD_RE = re.compile(
    r"(?:\*\s*\([^)]+\*\)\s*\(?\s*([pv]\d+)(?:\s*\+\s*(0x[0-9a-fA-F]+|\d+))?\s*\)?"
    r"|\*\s*([pv]\d+)|\b([pv]\d+)\s*\[\s*(0x[0-9a-fA-F]+|\d+)\s*\])\s*[!=]=\s*([^;)\n]+)"
)
_EVIDENCE_NULL_CMP_PTR_CAST_RE = re.compile(
    r"\*\s*\([^)]+\*\*\s*\)\s*\(?\s*([pv]\d+)(?:\s*\+\s*(0x[0-9a-fA-F]+|\d+))?\s*\)?\s*[!=]=\s*"
    r"(?:\(\s*[^)]*\*\s*\)\s*)?0\b"
    r"|\*\s*\([^)]+\*\s*\)\s*\(?\s*([pv]\d+)(?:\s*\+\s*(0x[0-9a-fA-F]+|\d+))?\s*\)?\s*[!=]=\s*"
    r"(?:\(\s*[^)]+\*\s*\)\s*0|NULL)\b"
)
_EVIDENCE_PTR_CMP_VAR_RE = re.compile(
    r"\b([pv]\d+)\s*[!=]=\s*(?:\(\s*[^)]+\*\s*\)\s*0|NULL)\b"
)
_EVIDENCE_RETURN_FIELD_RE = re.compile(
    r"\breturn\s+(?:\([^)]+\)\s*)?\*\s*\([^)]+\*\)\s*\(?\s*([pv]\d+)(?:\s*\+\s*(0x[0-9a-fA-F]+|\d+))?\s*\)?\s*;"
)
_EVIDENCE_RETURN_VAR_RE = re.compile(r"\breturn\s+(?:\([^)]+\)\s*)?([pv]\d+)\s*;")
_EVIDENCE_PTR_ARITH_VAR_RE = re.compile(
    r"\b([pv]\d+)\s*\+\s*(?:0x[0-9a-fA-F]+|\d+|[A-Za-z_]\w*\s*\*)"
)
_EVIDENCE_FLOAT_DEREF_RE = re.compile(
    r"\*\s*\(\s*(?:f32|f64|float|double)\s*\*\s*\)\s*"
    r"(?:\(\s*([pv]\d+)(?:\s*\+\s*(0x[0-9a-fA-F]+|\d+))?\s*\)|([pv]\d+)\b(?!\s*[+-]))"
)


def parse_int_literal(raw: str | None) -> int:
    """Parse hex or decimal integer literal (default 0 if None/empty)."""
    if not raw:
        return 0
    s = raw.strip().lower()
    return int(s, 16) if s.startswith("0x") else int(s, 10)


_DECL_SIZE_MAP: dict[str, int] = {
    "f64": 8,
    "double": 8,
    "u64": 8,
    "i64": 8,
    "longlong": 8,
    "ulonglong": 8,
    "uint64_t": 8,
    "int64_t": 8,
    "undefined8": 8,
    "qword": 8,
    "f32": 4,
    "float": 4,
    "u32": 4,
    "i32": 4,
    "int": 4,
    "uint": 4,
    "uint32_t": 4,
    "int32_t": 4,
    "undefined4": 4,
    "dword": 4,
    "u16": 2,
    "i16": 2,
    "short": 2,
    "ushort": 2,
    "uint16_t": 2,
    "int16_t": 2,
    "undefined2": 2,
    "word": 2,
    "u8": 1,
    "i8": 1,
    "char": 1,
    "uchar": 1,
    "bool": 1,
    "_bool": 1,
    "uint8_t": 1,
    "int8_t": 1,
    "undefined": 1,
    "undefined1": 1,
    "byte": 1,
}
_FLOAT_BASE_TYPES = frozenset({"f32", "f64", "float", "double"})
_NON_PTR_POINTEE_TYPES = frozenset(
    {
        "f32",
        "f64",
        "float",
        "double",
        "u8",
        "i8",
        "char",
        "uchar",
        "bool",
        "_bool",
        "uint8_t",
        "int8_t",
        "undefined1",
        "byte",
        "u16",
        "i16",
        "short",
        "ushort",
        "uint16_t",
        "int16_t",
        "undefined2",
        "word",
    }
)
_SUB32_POINTEE_TYPES = frozenset(
    {"u32", "i32", "int", "uint", "uint32_t", "int32_t", "undefined4", "dword"}
)
_EVIDENCE_VAR_DECL_SCALAR_RE = re.compile(
    r"(?<![A-Za-z0-9_*])([A-Za-z_][A-Za-z0-9_]*(?:\s+[A-Za-z_][A-Za-z0-9_]*)*)\s+([pv]\d+)\b"
)
_DEREF_CAST_OPEN_RE = re.compile(r"\*\s*\(\s*([A-Za-z_][A-Za-z0-9_\s\*]*\*)\s*\)\s*\(")
_INLINE_PTR_DEREF_OFF_RE = re.compile(
    r"^\*\s*\(\s*([A-Za-z_][A-Za-z0-9_\s\*]*\*)\s*\)\s*\(\s*(?:(\([A-Za-z_][A-Za-z0-9_\s]*\))\s*)?([pv]\d+)\s*\+\s*(0x[0-9a-fA-F]+|\d+)\s*\)$"
)
_INLINE_PTR_DEREF_ZERO_RE = re.compile(
    r"^\*\s*(?:\(\s*([A-Za-z_][A-Za-z0-9_\s\*]*\*)\s*\)\s*)?\(?\s*([pv]\d+)\s*\)?$"
)
_INLINE_PTR_DEREF_IDX_RE = re.compile(
    r"^([pv]\d+)\s*\[\s*(0x[0-9a-fA-F]+|\d+)\s*\]$"
)
_LEADING_CAST_RE = re.compile(r"^\(\s*[A-Za-z_][A-Za-z0-9_\s\*]*\)\s*")


def _extract_decl_lines(code: str) -> str:
    header_chunk = code.split("{", 1)[0]
    body_prefix = code.split("{", 1)[1][:1500] if "{" in code else ""
    decl_lines = [header_chunk]
    for ln in body_prefix.splitlines():
        st = ln.strip()
        if (
            st
            and ("=" in st or "(" in st or st.startswith(("if", "while", "for", "return")))
            and not re.match(r"^[A-Za-z_][A-Za-z0-9_\s\*]+;\s*$", st)
        ):
            break
        decl_lines.append(ln)
    return "\n".join(decl_lines)


def parse_ghidra_decl_sizes(
    code: str,
    ptr_bytes: int,
    abi: str = "sysv",
    bitness: int = 64,
) -> tuple[dict[str, int], set[str]]:
    """Return `(decl_byte_sizes, float_scalar_vars)` for declared params/locals."""
    sizes: dict[str, int] = {}
    float_vars: set[str] = set()
    long_sz = 8 if (bitness == 64 and "msvc" not in abi.lower()) else 4
    decls = _extract_decl_lines(code)
    for m in _EVIDENCE_VAR_DECL_SCALAR_RE.finditer(decls):
        base_ty = re.sub(r"\s+", " ", m.group(1).strip().lower())
        var_id = m.group(2)
        if base_ty in {"return", "sizeof", "else", "case", "goto"}:
            continue
        if base_ty in {"size_t", "ssize_t"}:
            sizes[var_id] = ptr_bytes
        elif base_ty in {"long", "ulong", "unsigned long", "signed long"}:
            sizes[var_id] = long_sz
        elif base_ty in _DECL_SIZE_MAP:
            sizes[var_id] = _DECL_SIZE_MAP[base_ty]
            if base_ty in _FLOAT_BASE_TYPES:
                float_vars.add(var_id)
    for m in _EVIDENCE_VAR_DECL_PTR_RE.finditer(decls):
        base_ty = m.group(1).strip().lower()
        if base_ty in {"return", "sizeof", "else", "case", "goto"}:
            continue
        var_id = m.group(3)
        sizes[var_id] = ptr_bytes
        float_vars.discard(var_id)
    return sizes, float_vars


def _strip_outer_parens(expr: str) -> str:
    s = expr.strip()
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        matched = True
        for i, ch in enumerate(s):
            if ch in "([":
                depth += 1
            elif ch in ")]":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    matched = False
                    break
        if not matched or depth != 0:
            break
        s = s[1:-1].strip()
    return s


def _strip_casts_and_parens(expr: str) -> str:
    s = _strip_outer_parens(expr)
    while True:
        m = _LEADING_CAST_RE.match(s)
        if not m:
            break
        s = _strip_outer_parens(s[m.end() :])
    return s


def _split_top_level_additive(expr: str) -> list[tuple[str, bool]]:
    """Split expression on top-level `+`/`-`; return `(term, is_scaled)`."""
    s = _strip_outer_parens(expr)
    raw_terms: list[str] = []
    cur: list[str] = []
    depth = 0
    for _i, ch in enumerate(s):
        if ch in "([":
            depth += 1
            cur.append(ch)
            continue
        if ch in ")]":
            depth = max(0, depth - 1)
            cur.append(ch)
            continue
        if depth == 0 and ch in "+-":
            prev = "".join(cur).rstrip()
            if prev and (prev[-1].isalnum() or prev[-1] in "_)]"):
                raw_terms.append("".join(cur).strip())
                cur = []
                continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        raw_terms.append(tail)

    out: list[tuple[str, bool]] = []
    for t in raw_terms:
        tc = _strip_outer_parens(t)
        # Check for top-level binary scaling operators (*, /, %, <<, >>).
        d = 0
        has_scale = False
        for j, ch in enumerate(tc):
            if ch in "([":
                d += 1
                continue
            if ch in ")]":
                d = max(0, d - 1)
                continue
            if d == 0:
                if ch in ("*", "/", "%"):
                    left = tc[:j].rstrip()
                    if left and (left[-1].isalnum() or left[-1] in "_)]"):
                        has_scale = True
                        break
                elif tc[j : j + 2] in ("<<", ">>"):
                    has_scale = True
                    break
        out.append((tc, has_scale))
    return out


def _iter_deref_inner_exprs(code: str) -> list[tuple[str, str]]:
    """Yield `(cast_ty, balanced_inner)` for non-code `* (T *)(inner)` dereferences."""
    results: list[tuple[str, str]] = []
    n = len(code)
    for m in _DEREF_CAST_OPEN_RE.finditer(code):
        cast_ty = re.sub(r"\s+", " ", m.group(1).strip())
        if re.match(r"^(?:const\s+)?code\b", cast_ty, re.IGNORECASE):
            continue
        pos = m.end() - 1  # at '('
        depth = 0
        j = pos
        while j < n:
            ch = code[j]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    results.append((cast_ty, code[pos + 1 : j].strip()))
                    break
            j += 1
    return results


def _is_ptr_width_cast(cast_ty: str, ptr_bytes: int) -> bool:
    s = cast_ty.strip()
    if s.count("*") >= 2:
        return True
    base = re.sub(r"\b(?:const|volatile|struct|union|enum)\b", "", s.rstrip("* ")).strip().lower()
    if base in _NON_PTR_POINTEE_TYPES:
        return False
    return not (ptr_bytes >= 8 and base in _SUB32_POINTEE_TYPES)


def parse_ghidra_var_types(
    code: str,
    ptr_bytes: int,
    abi: str = "sysv",
    bitness: int = 64,
) -> tuple[set[str], dict[str, int]]:
    """Return (ptr_typed_vars, elem_byte_stride) inferred from Ghidra parameter/local decls."""
    ptr_vars: set[str] = set()
    strides: dict[str, int] = {}
    long_sz = 8 if (bitness == 64 and "msvc" not in abi.lower()) else 4
    stride_map = {
        "u64": 8,
        "i64": 8,
        "longlong": 8,
        "ulonglong": 8,
        "uint64_t": 8,
        "int64_t": 8,
        "f64": 8,
        "double": 8,
        "undefined8": 8,
        "qword": 8,
        "size_t": ptr_bytes,
        "ssize_t": ptr_bytes,
        "long": long_sz,
        "ulong": long_sz,
        "u32": 4,
        "i32": 4,
        "int": 4,
        "uint": 4,
        "uint32_t": 4,
        "int32_t": 4,
        "f32": 4,
        "float": 4,
        "undefined4": 4,
        "dword": 4,
        "u16": 2,
        "i16": 2,
        "short": 2,
        "ushort": 2,
        "uint16_t": 2,
        "int16_t": 2,
        "undefined2": 2,
        "word": 2,
        "u8": 1,
        "i8": 1,
        "char": 1,
        "uchar": 1,
        "uint8_t": 1,
        "int8_t": 1,
        "void": 1,
        "code": 1,
        "undefined": 1,
        "undefined1": 1,
        "byte": 1,
    }
    decls = _extract_decl_lines(code)
    for m in _EVIDENCE_VAR_DECL_PTR_RE.finditer(decls):
        base_ty, stars, var_id = m.group(1).strip().lower(), m.group(2), m.group(3)
        if base_ty in {"return", "sizeof", "else", "case"}:
            continue
        ptr_vars.add(var_id)
        if len(stars) >= 2:
            strides[var_id] = ptr_bytes
        elif base_ty in stride_map:
            strides[var_id] = stride_map[base_ty]
    return ptr_vars, strides


def scale_offset_candidates(
    base: str, raw_off: str | None, strides: dict[str, int]
) -> list[int]:
    """Return raw and stride-scaled byte offsets for array/pointer subscript syntax."""
    val = parse_int_literal(raw_off)
    out = [val]
    st = strides.get(base, 1)
    if st > 1 and val > 0:
        out.append(val * st)
    return out


def _iter_ptr_api_arg_exprs(clause: str) -> list[str]:
    """Extract argument expressions at known pointer positions for libc/C++ API calls."""
    out: list[str] = []
    n = len(clause)
    for m in _PTR_API_CALL_RE.finditer(clause):
        api_raw = m.group(1)
        api_low = "free" if api_raw.startswith("PTR_free") else api_raw.lower()
        indices = _PTR_API_ARG_INDICES.get(api_low)
        if not indices:
            continue
        pos = m.end() - 1
        depth = 0
        args: list[str] = []
        cur: list[str] = []
        in_str: str | None = None
        j = pos
        while j < n:
            ch = clause[j]
            if in_str:
                cur.append(ch)
                if ch == "\\" and j + 1 < n:
                    j += 1
                    cur.append(clause[j])
                elif ch == in_str:
                    in_str = None
                j += 1
                continue
            if ch in ('"', "'"):
                in_str = ch
                cur.append(ch)
            elif ch in "([":
                depth += 1
                if depth > 1:
                    cur.append(ch)
            elif ch in ")]":
                depth -= 1
                if depth == 0:
                    arg = "".join(cur).strip()
                    if arg:
                        args.append(arg)
                    break
                cur.append(ch)
            elif ch == "," and depth == 1:
                args.append("".join(cur).strip())
                cur = []
            else:
                if depth >= 1:
                    cur.append(ch)
            j += 1
        for idx in indices:
            if 0 <= idx < len(args) and args[idx]:
                out.append(args[idx])
    return out


def _iter_body_clauses(code: str) -> list[str]:
    """Split function body into control-flow-ordered clauses for statement-level liveness."""
    body = code.split("{", 1)[1] if "{" in code else code
    clauses: list[str] = []
    cur: list[str] = []
    paren_is_call: list[bool] = []
    in_str: str | None = None
    i = 0
    n = len(body)

    def _flush() -> None:
        s = "".join(cur).strip()
        cur.clear()
        if s:
            clauses.append(s)

    while i < n:
        ch = body[i]
        if in_str:
            cur.append(ch)
            if ch == "\\" and i + 1 < n:
                i += 1
                cur.append(body[i])
            elif ch == in_str:
                in_str = None
            i += 1
            continue
        if ch == "/" and i + 1 < n and body[i + 1] == "*":
            end = body.find("*/", i + 2)
            i = (end + 2) if end != -1 else n
            continue
        if ch == "/" and i + 1 < n and body[i + 1] == "/":
            nl = body.find("\n", i + 2)
            i = nl if nl != -1 else n
            continue
        if ch in ('"', "'"):
            in_str = ch
            cur.append(ch)
        elif ch in ";{}":
            _flush()
        elif ch == "(":
            prev = "".join(cur).rstrip()
            is_call = bool(
                prev
                and (prev[-1].isalnum() or prev[-1] == "_")
                and not re.search(r"\b(?:if|while|for|switch|return)$", prev)
            )
            paren_is_call.append(is_call)
            cur.append(ch)
        elif ch == ")":
            if paren_is_call:
                paren_is_call.pop()
            cur.append(ch)
        elif ch == "," and not any(paren_is_call):
            _flush()
        elif body[i : i + 2] in ("&&", "||") and not any(paren_is_call):
            _flush()
            i += 1
        else:
            cur.append(ch)
        i += 1
    _flush()
    return clauses


def extract_field_evidence_tags(fn: FunctionInput) -> dict[tuple[str, int], list[str]]:
    """Extract deterministic per-(base, offset) static evidence tags from a function."""
    ptr_bytes = max(1, int(fn.bitness or 64) // 8)
    ptr_vars, strides = parse_ghidra_var_types(
        fn.code, ptr_bytes, abi=fn.abi, bitness=fn.bitness
    )
    decl_sizes, float_vars = parse_ghidra_decl_sizes(
        fn.code, ptr_bytes, abi=fn.abi, bitness=fn.bitness
    )
    accessed_bases = {acc.base for acc in fn.accesses}
    valid_ptr_fields = {
        (acc.base, acc.offset) for acc in fn.accesses if acc.size == ptr_bytes
    }
    tags_by_field: dict[tuple[str, int], set[str]] = {
        (acc.base, acc.offset): set() for acc in fn.accesses
    }

    def _add_tag(base: str | None, off: int, tag: str) -> None:
        if not base or (base, off) not in tags_by_field:
            return
        if tag == "float_op" or (base, off) in valid_ptr_fields:
            tags_by_field[(base, off)].add(tag)

    def _resolve_offsets(
        base: str,
        raw_off: str | None,
        *,
        scaled: bool = True,
        default_stride_ptr: bool = False,
    ) -> list[int]:
        val = parse_int_literal(raw_off)
        if default_stride_ptr:
            st = strides.get(base, ptr_bytes)
            cand = val * st
            return [cand] if (base, cand) in tags_by_field or val == 0 else [val]
        if scaled:
            st = strides.get(base, 1)
            if st > 1 and val > 0:
                cand = val * st
                if (base, cand) in tags_by_field:
                    return [cand]
                return [val]
        return [val]

    def _add_tag_raw(
        base: str | None,
        raw_off: str | None,
        tag: str,
        *,
        scaled: bool = True,
        default_stride_ptr: bool = False,
    ) -> None:
        if not base:
            return
        for off in _resolve_offsets(
            base, raw_off, scaled=scaled, default_stride_ptr=default_stride_ptr
        ):
            _add_tag(base, off, tag)

    def _extract_field_origins_from_expr(expr: str) -> list[tuple[str, int]]:
        """Extract valid pointer-field origins from a direct or additive RHS expression."""
        origins: list[tuple[str, int]] = []
        body = _strip_casts_and_parens(expr)
        mi_off = _INLINE_PTR_DEREF_OFF_RE.match(body)
        if mi_off and _is_ptr_width_cast(mi_off.group(1), ptr_bytes):
            scaled = mi_off.group(2) is None
            for off in _resolve_offsets(mi_off.group(3), mi_off.group(4), scaled=scaled):
                if (mi_off.group(3), off) in valid_ptr_fields:
                    origins.append((mi_off.group(3), off))
            return origins
        mi_z = _INLINE_PTR_DEREF_ZERO_RE.match(body)
        if mi_z:
            cast_ty, base = mi_z.group(1), mi_z.group(2)
            if (
                cast_ty is None or _is_ptr_width_cast(cast_ty, ptr_bytes)
            ) and (base, 0) in valid_ptr_fields:
                origins.append((base, 0))
            return origins
        mi_idx = _INLINE_PTR_DEREF_IDX_RE.match(body)
        if mi_idx:
            for off in _resolve_offsets(mi_idx.group(1), mi_idx.group(2), default_stride_ptr=True):
                if (mi_idx.group(1), off) in valid_ptr_fields:
                    origins.append((mi_idx.group(1), off))
            return origins
        return origins

    # Pre-scan int literal assignments, loop counters, and assignment counts.
    var_int_assign_vars: set[str] = set()
    loop_counter_vars: set[str] = set()
    var_def_count: dict[str, int] = defaultdict(int)
    clauses = _iter_body_clauses(fn.code)
    for cl in clauses:
        if re.match(
            r"^(?:if\s*\(\s*)*([pv]\d+)\s*(?<![=!<>])=(?!=)\s*(?:\([^)]+\)\s*)*(?:-?(?:0x[0-9a-fA-F]+|\d+)|'[^']+'|true|false)\s*$",
            cl,
        ):
            m_int = re.search(r"\b([pv]\d+)\s*(?<![=!<>])=(?!=)", cl)
            if m_int:
                var_int_assign_vars.add(m_int.group(1))
        m_inc = re.match(
            r"^\s*([pv]\d+)\s*(?<![=!<>])=(?!=)\s*(?:\([^)]+\)\s*)*\1\s*[+-]\s*(?:0x[0-9a-fA-F]+|\d+)\s*$",
            cl,
        )
        if m_inc:
            loop_counter_vars.add(m_inc.group(1))
        for m_pp in re.finditer(r"\b([pv]\d+)\s*(?:\+\+|--)", cl):
            loop_counter_vars.add(m_pp.group(1))
        m_def = re.match(
            r"^(?:if\s*\(+|while\s*\(+|\(*\s*)?\s*([pv]\d+)\s*(?<![=!<>])=(?!=)\s*([^=].*)$",
            cl,
            re.DOTALL,
        )
        if m_def:
            var_def_count[m_def.group(1)] += 1

    # Statement-order liveness state across function body
    active_loaded_from: dict[str, list[tuple[str, int]]] = {}
    active_arith_vars: set[str] = set()
    active_ptr_vars: set[str] = {
        v
        for v in accessed_bases
        if v.startswith("p")
        and v not in var_int_assign_vars
        and v not in loop_counter_vars
        and v not in float_vars
        and decl_sizes.get(v, ptr_bytes) == ptr_bytes
    } | (ptr_vars & accessed_bases)
    active_vtbl_vars: set[str] = set()

    raw_header = fn.raw_signature.strip() or fn.code.split("{", 1)[0]
    header = re.sub(r"/\*.*?\*/", " ", raw_header, flags=re.DOTALL)
    header = re.sub(r"//[^\n]*", " ", header).strip()
    fn_returns_ptr = bool(re.match(r"^\s*[^()\n]*\*", header))

    def _emit_origin_tag(var_name: str, tag: str) -> None:
        for src_b, src_o in active_loaded_from.get(var_name, ()):
            _add_tag(src_b, src_o, tag)
            if tag in ("deref", "ptr_api") and var_name in active_arith_vars:
                _add_tag(src_b, src_o, "ptr_arith")

    for cl in clauses:
        stmt_deref_vars: set[str] = set()
        for m in _EVIDENCE_DIRECT_DEREF_RE.finditer(cl):
            v = m.group(1) or m.group(3) or m.group(5)
            if v:
                stmt_deref_vars.add(v)

        for _cast_ty, inner_expr in _iter_deref_inner_exprs(cl):
            terms = _split_top_level_additive(inner_expr)
            bare_cands: list[str] = []
            for term, is_scaled in terms:
                if is_scaled:
                    continue
                term_nc = _strip_casts_and_parens(term)
                origins = _extract_field_origins_from_expr(term_nc)
                if origins:
                    for src_b, src_o in origins:
                        _add_tag(src_b, src_o, "deref")
                        if len(terms) >= 2:
                            _add_tag(src_b, src_o, "ptr_arith")
                    continue
                if (
                    re.fullmatch(r"[pv]\d+", term_nc)
                    and term_nc not in float_vars
                    and term_nc not in loop_counter_vars
                    and decl_sizes.get(term_nc, ptr_bytes) == ptr_bytes
                ):
                    bare_cands.append(term_nc)
            if len(bare_cands) == 1:
                stmt_deref_vars.add(bare_cands[0])
                if len(terms) >= 2 and bare_cands[0] in active_loaded_from:
                    active_arith_vars.add(bare_cands[0])
            elif len(bare_cands) > 1:
                for bc in bare_cands:
                    if bc in active_loaded_from:
                        stmt_deref_vars.add(bc)
                        if len(terms) >= 2:
                            active_arith_vars.add(bc)

        if _EVIDENCE_PTR_ARITH_VAR_RE.search(cl):
            for m_pa in _EVIDENCE_PTR_ARITH_VAR_RE.finditer(cl):
                pv = m_pa.group(1)
                if pv in active_loaded_from:
                    active_arith_vars.add(pv)

        for v in stmt_deref_vars:
            if v in active_loaded_from:
                _emit_origin_tag(v, "deref")

        # Vtable temp calls on clause
        for m in _EVIDENCE_VTABLE_TEMP_CALL_RE.finditer(cl):
            v = m.group(1)
            _add_tag(v, 0, "vtbl_call")
            _emit_origin_tag(v, "vtbl_call")

        # Pointer API calls with balanced argument positions
        for arg_expr in _iter_ptr_api_arg_exprs(cl):
            arg_nc = _strip_casts_and_parens(arg_expr)
            fm = _EVIDENCE_PTR_API_FIELD_EXPR_RE.match(arg_nc)
            if fm:
                if fm.group(3):
                    scaled = fm.group(2) is None
                    _add_tag_raw(fm.group(3), fm.group(4) or "0", "ptr_api", scaled=scaled)
                elif fm.group(5):
                    _add_tag(fm.group(5), 0, "ptr_api")
                elif fm.group(6):
                    _add_tag_raw(fm.group(6), fm.group(7), "ptr_api", default_stride_ptr=True)
                continue
            for term, is_scaled in _split_top_level_additive(arg_nc):
                if is_scaled:
                    continue
                t_nc = _strip_casts_and_parens(term)
                origins = _extract_field_origins_from_expr(t_nc)
                if origins:
                    for src_b, src_o in origins:
                        _add_tag(src_b, src_o, "ptr_api")
                elif re.fullmatch(r"[pv]\d+", t_nc) and t_nc in active_loaded_from:
                    _emit_origin_tag(t_nc, "ptr_api")

        # Field stores (statement-safe; no == leakage)
        for m in _EVIDENCE_STORE_FIELD_RE.finditer(cl):
            store_cast = m.group(1) or ""
            has_cast = m.group(2) is not None
            base = m.group(3) or m.group(5) or m.group(6)
            raw_off = (m.group(4) or "0") if m.group(3) else ("0" if m.group(5) else m.group(7))
            default_stride_ptr = m.group(6) is not None
            rhs = m.group(8).strip()
            if not base:
                continue
            offs = _resolve_offsets(
                base,
                raw_off,
                scaled=not has_cast,
                default_stride_ptr=default_stride_ptr,
            )
            rhs_no_zero = re.fullmatch(r"(?:\([^)]+\)\s*)*(?:0x0+|0|NULL)", rhs, re.IGNORECASE)
            rhs_var_m = re.fullmatch(r"(?:\([^)]+\)\s*)*([pv]\d+)", rhs)
            rhs_var = rhs_var_m.group(1) if rhs_var_m else None
            is_explicit_vtbl = bool(_EVIDENCE_VTABLE_EXPLICIT_RHS_RE.search(rhs)) or (
                rhs_var is not None and rhs_var in active_vtbl_vars
            )
            is_ptr_global = bool(_EVIDENCE_VTABLE_PTR_GLOBAL_RE.search(rhs))
            is_dbl_ptr_store = store_cast.count("*") >= 2 and not re.match(
                r"^\s*code\b", store_cast.strip(), re.IGNORECASE
            )
            if is_explicit_vtbl or is_ptr_global:
                for off in offs:
                    _add_tag(base, off, "vtbl_store")
            elif not rhs_no_zero and (
                is_dbl_ptr_store
                or _EVIDENCE_PTR_ADDR_RHS_RE.search(rhs)
                or (rhs_var and rhs_var in active_ptr_vars)
            ):
                for off in offs:
                    _add_tag(base, off, "addr_store")

        # NULL/pointer comparisons on vars
        for m in _EVIDENCE_PTR_CMP_VAR_RE.finditer(cl):
            _emit_origin_tag(m.group(1), "null_cmp")

        # Function return of loaded var
        if fn_returns_ptr:
            for m in _EVIDENCE_RETURN_VAR_RE.finditer(cl):
                _emit_origin_tag(m.group(1), "ptr_ret")

        # Step B: Process assignment `lhs = rhs` (updating liveness)
        m_as = re.match(
            r"^(?:if\s*\(+|while\s*\(+|\(*\s*)?\s*([pv]\d+)\s*(?<![=!<>])=(?!=)\s*(.+)$",
            cl,
            re.DOTALL,
        )
        if m_as:
            lhs = m_as.group(1)
            rhs = m_as.group(2).strip()
            while rhs.endswith(")") and rhs.count(")") > rhs.count("("):
                rhs = rhs[:-1].strip()
            new_origins: list[tuple[str, int]] = []
            added_arith = False
            if lhs not in float_vars and decl_sizes.get(lhs, ptr_bytes) == ptr_bytes:
                m_off = _EVIDENCE_PTR_LOAD_OFF_RE.match(f"{lhs} = {rhs}")
                m_z = _EVIDENCE_PTR_LOAD_ZERO_RE.match(f"{lhs} = {rhs}") if not m_off else None
                m_idx = (
                    _EVIDENCE_PTR_INDEX_LOAD_RE.match(f"{lhs} = {rhs}")
                    if not (m_off or m_z)
                    else None
                )
                if m_off:
                    if _is_ptr_width_cast(m_off.group(2), ptr_bytes):
                        for off in _resolve_offsets(
                            m_off.group(4), m_off.group(5), scaled=(m_off.group(3) is None)
                        ):
                            if (m_off.group(4), off) in valid_ptr_fields:
                                new_origins.append((m_off.group(4), off))
                elif m_z:
                    cast_ty = m_z.group(2)
                    base = m_z.group(3) or m_z.group(4)
                    if (
                        base
                        and (cast_ty is None or _is_ptr_width_cast(cast_ty, ptr_bytes))
                        and (base, 0) in valid_ptr_fields
                    ):
                        new_origins.append((base, 0))
                elif m_idx:
                    for off in _resolve_offsets(
                        m_idx.group(2), m_idx.group(3), default_stride_ptr=True
                    ):
                        if (m_idx.group(2), off) in valid_ptr_fields:
                            new_origins.append((m_idx.group(2), off))
                else:
                    rhs_body = _strip_casts_and_parens(rhs)
                    terms = _split_top_level_additive(rhs_body)
                    if len(terms) >= 2 or not rhs_body.startswith("*"):
                        cand_origins: list[tuple[str, int]] = []
                        cand_count = 0
                        for term, is_scaled in terms:
                            if is_scaled:
                                continue
                            t_nc = _strip_casts_and_parens(term)
                            ext_or = _extract_field_origins_from_expr(t_nc)
                            if ext_or:
                                cand_count += 1
                                for o in ext_or:
                                    if o not in cand_origins:
                                        cand_origins.append(o)
                            elif (
                                re.fullmatch(r"[pv]\d+", t_nc)
                                and t_nc in active_loaded_from
                                and t_nc not in float_vars
                                and t_nc not in loop_counter_vars
                                and decl_sizes.get(t_nc, ptr_bytes) == ptr_bytes
                            ):
                                cand_count += 1
                                for o in active_loaded_from[t_nc]:
                                    if o not in cand_origins:
                                        cand_origins.append(o)
                                if t_nc in active_arith_vars:
                                    added_arith = True
                        if cand_count == 1 and cand_origins:
                            new_origins = cand_origins
                            if len(terms) >= 2:
                                added_arith = True

            if new_origins:
                active_loaded_from[lhs] = new_origins
                if added_arith:
                    active_arith_vars.add(lhs)
                else:
                    active_arith_vars.discard(lhs)
                if (
                    var_def_count.get(lhs, 0) == 1
                    and lhs in accessed_bases
                    and lhs not in var_int_assign_vars
                ):
                    _emit_origin_tag(lhs, "deref")
            else:
                active_loaded_from.pop(lhs, None)
                active_arith_vars.discard(lhs)

            if _EVIDENCE_VTABLE_EXPLICIT_RHS_RE.search(rhs):
                active_vtbl_vars.add(lhs)
            elif _EVIDENCE_VTABLE_PTR_GLOBAL_RE.search(rhs):
                active_vtbl_vars.add(lhs)
                active_ptr_vars.add(lhs)
            else:
                active_vtbl_vars.discard(lhs)

            rhs_var_m = re.fullmatch(r"(?:\([^)]+\)\s*)*([pv]\d+)", rhs)
            rhs_is_zero = bool(
                re.fullmatch(r"(?:\([^)]+\)\s*)*(?:0x0+|0|NULL)", rhs, re.IGNORECASE)
            )
            if (
                _EVIDENCE_PTR_ADDR_RHS_RE.search(rhs)
                or (rhs_var_m and rhs_var_m.group(1) in active_ptr_vars)
                or (lhs in ptr_vars and not rhs_is_zero and lhs not in var_int_assign_vars)
            ):
                active_ptr_vars.add(lhs)
            else:
                active_ptr_vars.discard(lhs)

    # Full-body structural cues independent of temp variable reuse:
    for m in _EVIDENCE_NESTED_DEREF_RE.finditer(fn.code):
        if m.group(1):
            _add_tag_raw(m.group(1), m.group(2), "deref", scaled=True)
        elif m.group(3):
            _add_tag_raw(m.group(3), m.group(4), "deref", scaled=True)
        elif m.group(5):
            _add_tag_raw(m.group(5), m.group(6), "deref", scaled=True)
        elif m.group(7):
            _add_tag(m.group(7), 0, "deref")
        elif m.group(8):
            _add_tag_raw(m.group(8), m.group(9), "deref", default_stride_ptr=True)
        elif m.group(10):
            _add_tag_raw(m.group(10), m.group(11), "deref", default_stride_ptr=True)

    for m in _EVIDENCE_VTABLE_CALL_OFF_RE.finditer(fn.code):
        _add_tag_raw(m.group(1), m.group(2), "vtbl_call", scaled=True)
    for m in _EVIDENCE_VTABLE_CALL_ZERO_RE.finditer(fn.code):
        _add_tag(m.group(1), 0, "vtbl_call")
    for m in _EVIDENCE_VTABLE_CALL_IDX_RE.finditer(fn.code):
        _add_tag_raw(m.group(1), m.group(2), "vtbl_call", default_stride_ptr=True)
    for m in _EVIDENCE_VTABLE_CALL_DIRECT_RE.finditer(fn.code):
        _add_tag_raw(m.group(1), m.group(2), "vtbl_call", scaled=True)

    for m in _EVIDENCE_ADDR_CMP_FIELD_RE.finditer(fn.code):
        rhs = m.group(6).strip()
        rhs_var_m = re.fullmatch(r"(?:\([^)]+\)\s*)*([pv]\d+)", rhs)
        rhs_var = rhs_var_m.group(1) if rhs_var_m else None
        if not (
            re.search(r"\b[pv]\d+\s*[+-]", rhs)
            or re.search(r'(?:&\s*[A-Za-z_]|"[^"]*"|\bPTR_[A-Za-z0-9_]+)', rhs)
            or (rhs_var and rhs_var in active_ptr_vars)
        ):
            continue
        if m.group(1):
            _add_tag_raw(m.group(1), m.group(2), "addr_cmp", scaled=True)
        elif m.group(3):
            _add_tag(m.group(3), 0, "addr_cmp")
        elif m.group(4):
            _add_tag_raw(m.group(4), m.group(5), "addr_cmp", default_stride_ptr=True)

    for m in _EVIDENCE_NULL_CMP_PTR_CAST_RE.finditer(fn.code):
        if m.group(1):
            _add_tag_raw(m.group(1), m.group(2), "null_cmp", scaled=True)
        elif m.group(3):
            _add_tag_raw(m.group(3), m.group(4), "null_cmp", scaled=True)

    if fn_returns_ptr:
        for m in _EVIDENCE_RETURN_FIELD_RE.finditer(fn.code):
            _add_tag_raw(m.group(1), m.group(2), "ptr_ret", scaled=True)

    # Inline float deref casts and width-checked access-metadata cues
    for m in _EVIDENCE_FLOAT_DEREF_RE.finditer(fn.code):
        if m.group(1):
            _add_tag_raw(m.group(1), m.group(2), "float_op", scaled=False)
        elif m.group(3):
            _add_tag(m.group(3), 0, "float_op")

    for acc in fn.accesses:
        raw_low = acc.raw_type.strip().lower()
        if (raw_low in {"f32", "float"} and acc.size == 4) or (
            raw_low in {"f64", "double"} and acc.size == 8
        ):
            _add_tag(acc.base, acc.offset, "float_op")
        elif acc.size == ptr_bytes and ("code" in raw_low or "vtable" in raw_low):
            _add_tag(acc.base, acc.offset, "vtbl_call")
        elif acc.size == ptr_bytes and (
            raw_low == "ptr" or "*" in raw_low or raw_low.startswith("pointer")
        ):
            _add_tag(acc.base, acc.offset, "ptr_type")

    if "vtable_slot_call" in fn.flags:
        for acc in fn.accesses:
            if (
                acc.offset == 0
                and acc.size == ptr_bytes
                and "R" in acc.mode
                and (
                    len({b for b, _ in valid_ptr_fields if _ == 0}) == 1
                    or (fn.params and acc.base == fn.params[0])
                )
            ):
                _add_tag(acc.base, 0, "vtbl_call")

    return {k: sorted(v) for k, v in tags_by_field.items()}


def format_function_prompt(fn: FunctionInput, include_hints: bool = False) -> str:
    """Format FunctionInput into causal-ordered <|meta|>..|<json|> prompt text."""
    grouped: dict[str, list[AccessEntry]] = defaultdict(list)
    for acc in fn.accesses:
        grouped[acc.base].append(acc)

    tags_map = extract_field_evidence_tags(fn) if include_hints else {}

    access_lines: list[str] = []
    for base in sorted(grouped):
        entries = sorted(grouped[base], key=lambda a: (a.offset, a.size))
        parts: list[str] = []
        for a in entries:
            tags = tags_map.get((a.base, a.offset)) if include_hints else None
            if tags:
                tag_str = ", ".join(tags)
                parts.append(f"+{a.hex_offset} ({a.size}B {a.raw_type}, {a.mode}, [{tag_str}])")
            else:
                parts.append(f"+{a.hex_offset} ({a.size}B {a.raw_type}, {a.mode})")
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
        if locked_sz is not None and locked_sz > 0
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
        active_prev: list[tuple[int, int, str]] = []
        for cur_start, cur_end, cur_off in intervals:
            for prev_start, prev_end, prev_off in active_prev:
                if cur_start >= prev_end:
                    continue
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
            active_prev = [item for item in active_prev if item[1] > cur_start]
            active_prev.append((cur_start, cur_end, cur_off))

    allowed_name_ids = {"fn", *allowed_params, *allowed_locals, *all_offsets}
    for entry in patch.names:
        if entry.id not in allowed_name_ids:
            errors.append(f"Invented id in names: {entry.id!r}")

    return errors
