"""Synthesize verified, schema-valid SFT JSONL datasets from Ghidra + Rust GT oracle."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import jsonschema

from eval.scorer import (
    _validate_patch_c_syntax,
    align_params_to_gt,
    canonicalize_c_type,
    is_valid_c_type_syntax,
    match_bases_to_gt,
)
from serving.schema import (
    C_TYPE_PATTERN,
    ONE_SHOT_ASSISTANT,
    ONE_SHOT_USER,
    SYSTEM_PROMPT,
    FunctionInput,
    TypePatchOutput,
    auto_struct_name,
    build_dynamic_json_schema,
    format_function_prompt,
    has_semantic_clues,
    validate_patch,
)
from stitcher.union_find import _extract_ptr_var_links

REPO_ROOT = Path(__file__).resolve().parent.parent
CORPUS_BUILD_DIR = REPO_ROOT / "tools" / "corpus_build"
BENCHMARK_DIRS = (
    REPO_ROOT / "benchmarks" / "heldout_o2_cpp_200",
    REPO_ROOT / "benchmarks" / "ghidra_full_suite",
)
BENCHMARK_DIR = BENCHMARK_DIRS[0]
DEFAULT_OUT_DIR = REPO_ROOT / "tools" / "sft_dataset"

EXCLUDED_TRAIN_REPOS = {
    "box2d",
    "tinyxml2",
    "pugixml",
    "lua",
    "mbedtls",
    "pulldown_cmark",
    "pulldown-cmark",
    "miniz_oxide",
    "miniz-oxide",
    "rust_bench",
}
FORBIDDEN_TRAIN_SUBSTRS = (
    "box2d",
    "b2world",
    "b2body",
    "b2fixture",
    "tinyxml2",
    "xmldocument",
    "xmlelement",
    "pugixml",
    "pugi::",
    "lua_state",
    "lual_",
    "mbedtls_",
    "pulldown_cmark",
    "miniz_oxide",
)
C_LANG_REPOS = {"sqlite3", "cjson", "zlib", "zstd"}
RUST_WRAPPER_RE = re.compile(
    r"^(?:enum2?\$|ref_mut\$|ref\$|ptr_mut\$|ptr_const\$|slice2?\$|dyn\$)<(.+)>$"
)

C_TYPE_RE = re.compile(C_TYPE_PATTERN)
IDENT_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9]{2,}")
STRIP_NS_RE = re.compile(r"^(?:[A-Za-z_][A-Za-z0-9_]*::)+")
COPY_ALIAS_RE = re.compile(r"\b(v\d+)\s*=\s*(?:\([^)]+\)\s*)*([pv]\d+)\s*;")
SUBSTRUCT_ADDR_RE = re.compile(
    r"\b(v\d+)\s*=\s*(?:\([^)]+\)\s*)*(?:&\s*)?\(?\s*([pv]\d+)\s*\+\s*(0x[0-9a-fA-F]+|\d+)\s*\)?\s*;"
)
PTR_LOAD_WITH_ZERO_RE = re.compile(
    r"\b([pv]\d+)\s*=\s*(?:\([^)]+\)\s*)*\*\([^)]+\*\)\s*\(?\s*([pv]\d+)(?:\s*\+\s*(0x[0-9a-fA-F]+|\d+))?\s*\)?"
)
DIRECT_DEREF_RE = re.compile(
    r"(?:\*\s*\([^)]+\*\)\s*\(?\s*([pv]\d+)\b|\b([pv]\d+)\s*\[)"
)
DOUBLE_DEREF_RE = re.compile(
    r"\*\s*(?:\([^)]+\*\)\s*)?\(\s*\*\([^)]+\*\)\s*\(\s*([pv]\d+)(?:\s*\+\s*(0x[0-9a-fA-F]+|\d+))?\s*\)"
)
PTR_API_ARG_RE = re.compile(
    r"\b(?:free|PTR_free[A-Za-z0-9_]*|operator_delete|memcpy|memmove|memset|memcmp|"
    r"strlen|strcmp|strncmp|strcpy|strncpy|strchr|strstr|fclose|fread|fwrite|"
    r"realloc|qsort|bsearch|delete)\s*\([^;)]*\b([pv]\d+)\b"
)
PTR_API_FIELD_RE = re.compile(
    r"\b(?:free|PTR_free[A-Za-z0-9_]*|operator_delete|memcpy|memmove|memset|memcmp|"
    r"strlen|strcmp|strncmp|strcpy|strncpy|strchr|strstr|fclose|fread|fwrite|"
    r"realloc|qsort|bsearch|delete)\s*\([^;)]*"
    r"(?:\*\s*\([^)]+\*\)\s*\(?\s*([pv]\d+)(?:\s*\+\s*(0x[0-9a-fA-F]+|\d+))?\s*\)?"
    r"|\*\s*([pv]\d+)\b|\b([pv]\d+)\s*\[\s*(0x[0-9a-fA-F]+|\d+)\s*\])"
)
VTABLE_BASE_CALL_RE = re.compile(
    r"\(\*\*\(code\s*\*\*\)\s*(?:\*\([^)]+\*\)\s*)?\(?\s*([pv]\d+)\b"
)
VTABLE_RHS_RE = re.compile(
    r"(?:vftable|vtable|_ZTV|PTR_FUN_|PTR_LAB_|&PTR_|code\s*\*\*|undefined\s*\*\*\*)"
)
VAR_DECL_PTR_RE = re.compile(
    r"(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_]*(?:\s+[A-Za-z_][A-Za-z0-9_]*)*)\s*(\*+)\s*([pv]\d+)\b"
)
BARE_DEREF_LOAD_RE = re.compile(r"\b([pv]\d+)\s*=\s*(?:\([^)]+\)\s*)*\*\s*([pv]\d+)\s*;")
INDEX_DEREF_LOAD_RE = re.compile(
    r"\b([pv]\d+)\s*=\s*(?:\([^)]+\)\s*)*([pv]\d+)\s*\[\s*(0x[0-9a-fA-F]+|\d+)\s*\]\s*;"
)
DIRECT_STORE_FIELD_RE = re.compile(
    r"(?:\*\s*\([^)]+\*\)\s*\(?\s*([pv]\d+)(?:\s*\+\s*(0x[0-9a-fA-F]+|\d+))?\s*\)?"
    r"|\*\s*([pv]\d+)|\b([pv]\d+)\s*\[\s*(0x[0-9a-fA-F]+|\d+)\s*\])\s*=\s*([^;]+);"
)
ADDR_CMP_FIELD_RE = re.compile(
    r"(?:\*\s*\([^)]+\*\)\s*\(?\s*([pv]\d+)(?:\s*\+\s*(0x[0-9a-fA-F]+|\d+))?\s*\)?"
    r"|\*\s*([pv]\d+)|\b([pv]\d+)\s*\[\s*(0x[0-9a-fA-F]+|\d+)\s*\])\s*[!=]=\s*([^;)\n]+)"
)
PAREN_DOUBLE_DEREF_RE = re.compile(
    r"\(\s*\*\s*\([^)]+\*\)\s*\(\s*([pv]\d+)(?:\s*\+\s*(0x[0-9a-fA-F]+|\d+))?\s*\)\s*\)\s*\["
    r"|\(\s*\*([pv]\d+)\s*\)\s*\["
    r"|\b([pv]\d+)\s*\[\s*(0x[0-9a-fA-F]+|\d+)\s*\]\s*\["
)
INLINE_PTR_ADDR_RHS_RE = re.compile(
    r'(?:"[^"]*"|&\s*[A-Za-z_][A-Za-z0-9_]*|\b(?:malloc|calloc|realloc|operator_new|new|PTR_[A-Za-z0-9_]+)\b)'
)


def _clean_ident(raw: str, fallback: str = "unknown") -> str:
    s = raw.strip()
    for _ in range(4):
        m = RUST_WRAPPER_RE.match(s)
        if not m:
            break
        s = m.group(1).strip()
    s = STRIP_NS_RE.sub("", s)
    # Strip template args if present.
    if "<" in s:
        s = s.split("<", 1)[0].strip()
    s = re.sub(r"[^A-Za-z0-9_]", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    if not s or s[0].isdigit() or len(s) > 48:
        return fallback
    return s


def _sanitize_gt_c_type(raw_ty: str, abi: str, bitness: int, fallback: str) -> str:
    s = raw_ty.strip()
    if "<" in s or ">" in s or "(" in s:
        # Complex template or function-pointer type -> preserve pointer-ness safely.
        return "void*" if "*" in s else fallback
    # Strip namespace prefix on user types (keep pointer stars).
    stars = ""
    while s.endswith("*"):
        stars += "*"
        s = s[:-1].strip()
    s = STRIP_NS_RE.sub("", s)
    cand = f"{canonicalize_c_type(s, abi=abi, bitness=bitness)}{stars}"
    if is_valid_c_type_syntax(cand) and C_TYPE_RE.match(cand):
        return cand
    return fallback


def _extract_clue_tokens(fn: FunctionInput) -> set[str]:
    tokens: set[str] = set()
    for s in fn.graph.strings:
        for tok in IDENT_TOKEN_RE.findall(s):
            tokens.add(tok.lower())
    for c in fn.graph.callees:
        low = c.lower()
        if low.startswith("fun_") or low.startswith("sub_") or low.startswith("__"):
            continue
        for tok in IDENT_TOKEN_RE.findall(c):
            tokens.add(tok.lower())
    return tokens


def _has_name_evidence(fn: FunctionInput, gt_name: str) -> bool:
    clues = _extract_clue_tokens(fn)
    if not clues:
        return False
    name_tokens = {t.lower() for t in IDENT_TOKEN_RE.findall(_clean_ident(gt_name, ""))}
    return bool(clues & name_tokens)


def _parse_int_lit(raw: str | None) -> int:
    if not raw:
        return 0
    s = raw.strip().lower()
    return int(s, 16) if s.startswith("0x") else int(s, 10)


def _parse_ghidra_var_types(code: str, ptr_bytes: int) -> tuple[set[str], dict[str, int]]:
    """Return (ptr_typed_vars, elem_byte_stride) inferred from Ghidra parameter/local decls."""
    ptr_vars: set[str] = set()
    strides: dict[str, int] = {}
    stride_map = {
        "u64": 8,
        "i64": 8,
        "longlong": 8,
        "ulonglong": 8,
        "long long": 8,
        "unsigned long long": 8,
        "uint64_t": 8,
        "int64_t": 8,
        "f64": 8,
        "double": 8,
        "undefined8": 8,
        "qword": 8,
        "size_t": ptr_bytes,
        "ssize_t": ptr_bytes,
        "long": ptr_bytes,
        "ulong": ptr_bytes,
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
    # Scan only header signature + leading local declarations (avoid cast expressions inside body).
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
    for m in VAR_DECL_PTR_RE.finditer("\n".join(decl_lines)):
        base_ty, stars, var_id = m.group(1).strip().lower(), m.group(2), m.group(3)
        if base_ty in {"return", "sizeof", "else", "case"}:
            continue
        ptr_vars.add(var_id)
        if len(stars) >= 2:
            strides[var_id] = ptr_bytes
        elif base_ty in stride_map:
            strides[var_id] = stride_map[base_ty]
    return ptr_vars, strides


def _scale_offset_candidates(
    base: str, raw_off: str | None, strides: dict[str, int]
) -> list[int]:
    val = _parse_int_lit(raw_off)
    out = [val]
    st = strides.get(base, 1)
    if st > 1 and val > 0:
        out.append(val * st)
    return out


def compute_field_observability(fn: FunctionInput) -> dict[tuple[str, int], dict[str, bool]]:
    """Compute per-field observability flags strictly from static function evidence."""
    ptr_bytes = max(1, int(fn.bitness or 64) // 8)
    ptr_typed_vars, var_strides = _parse_ghidra_var_types(fn.code, ptr_bytes)
    first_line = fn.code.strip().splitlines()[0] if fn.code.strip() else ""
    fn_returns_ptr = "*" in first_line.split("(", 1)[0]

    ptr_var_links: dict[tuple[str, int], set[str]] = defaultdict(set)
    for (src_base, off_int), dst_var in _extract_ptr_var_links(fn).items():
        ptr_var_links[(src_base, off_int)].add(dst_var)
        st = var_strides.get(src_base, 1)
        if st > 1 and off_int > 0:
            ptr_var_links[(src_base, off_int * st)].add(dst_var)
    for m in PTR_LOAD_WITH_ZERO_RE.finditer(fn.code):
        dst_var, src_base, raw_off = m.group(1), m.group(2), m.group(3)
        for off_cand in _scale_offset_candidates(src_base, raw_off, var_strides):
            ptr_var_links[(src_base, off_cand)].add(dst_var)
    for m in BARE_DEREF_LOAD_RE.finditer(fn.code):
        ptr_var_links[(m.group(2), 0)].add(m.group(1))
    for m in INDEX_DEREF_LOAD_RE.finditer(fn.code):
        dst_var, src_base, raw_k = m.group(1), m.group(2), m.group(3)
        st = var_strides.get(src_base, ptr_bytes)
        ptr_var_links[(src_base, _parse_int_lit(raw_k) * st)].add(dst_var)

    deref_vars: set[str] = {acc.base for acc in fn.accesses}
    for m in DIRECT_DEREF_RE.finditer(fn.code):
        v = m.group(1) or m.group(2)
        if v:
            deref_vars.add(v)
    for m in PTR_API_ARG_RE.finditer(fn.code):
        deref_vars.add(m.group(1))
    if fn_returns_ptr:
        for rm in re.finditer(r"\breturn\s+(?:\([^)]+\)\s*)*([pv]\d+)\s*;", fn.code):
            if rm.group(1) in ptr_typed_vars:
                deref_vars.add(rm.group(1))

    inline_double_derefs: set[tuple[str, int]] = set()
    for m in DOUBLE_DEREF_RE.finditer(fn.code):
        for off_cand in _scale_offset_candidates(m.group(1), m.group(2), var_strides):
            inline_double_derefs.add((m.group(1), off_cand))
    for m in PAREN_DOUBLE_DEREF_RE.finditer(fn.code):
        if m.group(1):
            for off_cand in _scale_offset_candidates(m.group(1), m.group(2), var_strides):
                inline_double_derefs.add((m.group(1), off_cand))
        elif m.group(3):
            inline_double_derefs.add((m.group(3), 0))
        elif m.group(4):
            st = var_strides.get(m.group(4), ptr_bytes)
            inline_double_derefs.add((m.group(4), _parse_int_lit(m.group(5)) * st))

    for m in PTR_API_FIELD_RE.finditer(fn.code):
        if m.group(1):
            for off_cand in _scale_offset_candidates(m.group(1), m.group(2), var_strides):
                inline_double_derefs.add((m.group(1), off_cand))
        elif m.group(3):
            inline_double_derefs.add((m.group(3), 0))
        elif m.group(4):
            st = var_strides.get(m.group(4), ptr_bytes)
            inline_double_derefs.add((m.group(4), _parse_int_lit(m.group(5)) * st))

    vtable_writes: set[str] = set()
    direct_ptr_fields: set[tuple[str, int]] = set()
    for m in DIRECT_STORE_FIELD_RE.finditer(fn.code):
        rhs = m.group(6).strip()
        if m.group(1):
            base = m.group(1)
            offs = _scale_offset_candidates(base, m.group(2), var_strides)
        elif m.group(3):
            base = m.group(3)
            offs = [0]
        else:
            base = m.group(4)
            offs = [_parse_int_lit(m.group(5)) * var_strides.get(base, ptr_bytes)]

        if 0 in offs and VTABLE_RHS_RE.search(rhs):
            vtable_writes.add(base)
            direct_ptr_fields.add((base, 0))
        rhs_no_zero_cast = re.fullmatch(r"(?:\([^)]+\)\s*)*(?:0x0+|0|NULL)", rhs, re.IGNORECASE)
        if not rhs_no_zero_cast and (
            INLINE_PTR_ADDR_RHS_RE.search(rhs)
            or (
                re.fullmatch(r"(?:\([^)]+\)\s*)*([pv]\d+)", rhs)
                and re.fullmatch(r"(?:\([^)]+\)\s*)*([pv]\d+)", rhs).group(1) in ptr_typed_vars
            )
        ):
            for off_cand in offs:
                direct_ptr_fields.add((base, off_cand))

    for m in ADDR_CMP_FIELD_RE.finditer(fn.code):
        rhs = m.group(6).strip()
        if not (
            re.search(r"\b[pv]\d+\s*[+-]", rhs)
            or re.search(r"(?:&\s*[A-Za-z_]|\"[^\"]*\")", rhs)
            or (
                re.fullmatch(r"(?:\([^)]+\)\s*)*([pv]\d+)", rhs)
                and re.fullmatch(r"(?:\([^)]+\)\s*)*([pv]\d+)", rhs).group(1) in ptr_typed_vars
            )
        ):
            continue
        if m.group(1):
            for off_cand in _scale_offset_candidates(m.group(1), m.group(2), var_strides):
                direct_ptr_fields.add((m.group(1), off_cand))
        elif m.group(3):
            direct_ptr_fields.add((m.group(3), 0))
        elif m.group(4):
            st = var_strides.get(m.group(4), ptr_bytes)
            direct_ptr_fields.add((m.group(4), _parse_int_lit(m.group(5)) * st))

    vtable_bases: set[str] = {
        m.group(1) for m in VTABLE_BASE_CALL_RE.finditer(fn.code)
    } | vtable_writes
    clue_bearing = has_semantic_clues(fn)

    obs_map: dict[tuple[str, int], dict[str, bool]] = {}
    for acc in fn.accesses:
        key = (acc.base, acc.offset)
        raw_low = acc.raw_type.strip().lower()
        is_ptr_raw = acc.size == ptr_bytes and (raw_low == "ptr" or "*" in raw_low)
        has_vtbl = bool(
            acc.offset == 0
            and acc.size == ptr_bytes
            and (
                acc.base in vtable_writes
                or (
                    "vtable_slot_call" in fn.flags
                    and (
                        acc.base in vtable_bases
                        or not vtable_bases
                        and (not fn.params or acc.base == fn.params[0])
                    )
                )
            )
        )
        linked_dsts = ptr_var_links.get(key, set())
        has_deref = bool(
            has_vtbl
            or is_ptr_raw
            or (
                acc.size == ptr_bytes
                and (
                    key in inline_double_derefs
                    or key in direct_ptr_fields
                    or any(dst in deref_vars for dst in linked_dsts)
                )
            )
        )
        has_float = raw_low in {"f32", "f64", "float", "double"}
        if not has_float:
            off_hex = f"0x{acc.offset:x}"
            off_pat = rf"(?:{re.escape(off_hex)}|{acc.offset})"
            if acc.offset == 0:
                flt_re = re.compile(
                    rf"\*\(\s*(?:f32|f64|float|double)\s*\*\)\s*(?:\(\s*{re.escape(acc.base)}"
                    rf"(?:\s*\+\s*(?:0x0+|0))?\s*\)|{re.escape(acc.base)}\b(?!\s*[+-]))"
                )
            else:
                flt_re = re.compile(
                    rf"\*\(\s*(?:f32|f64|float|double)\s*\*\)\s*\(\s*{re.escape(acc.base)}\s*\+\s*{off_pat}\s*\)"
                )
            has_float = bool(flt_re.search(fn.code))

        prev = obs_map.get(key)
        flags = {
            "has_deref_chain": has_deref or (prev["has_deref_chain"] if prev else False),
            "has_vtable_call": has_vtbl or (prev["has_vtable_call"] if prev else False),
            "has_float_op": has_float or (prev["has_float_op"] if prev else False),
            "has_string_or_api_clue": clue_bearing,
        }
        obs_map[key] = flags
    return obs_map


def _ghidra_addr_to_rva(addr_hex: str, gt_payload: dict[str, Any]) -> str:
    addr = int(addr_hex, 16)
    fmt = gt_payload.get("format")
    is_pie = bool(gt_payload.get("is_pie", False))
    image_base = int(gt_payload.get("image_base") or 0)
    base = 0x100000 if (fmt == "elf" and is_pie) else image_base
    return f"0x{max(0, addr - base):x}"


def _resolve_local_structs(
    fn: FunctionInput,
    base_matches: dict[str, tuple[dict[str, Any], dict[str, Any]]],
    gt_structs: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Propagate GT structs through ptr derefs, copy aliases, and sub-structs."""
    matched: dict[str, dict[str, Any]] = {b: st for b, (_, st) in base_matches.items()}
    allowed_locals = set(fn.locals_)
    if not allowed_locals or not matched:
        return matched

    var_links = _extract_ptr_var_links(fn)
    copy_aliases = [
        (m.group(1), m.group(2))
        for m in COPY_ALIAS_RE.finditer(fn.code)
        if m.group(1) in allowed_locals
    ]
    substruct_links: list[tuple[str, str, int]] = []
    for m in SUBSTRUCT_ADDR_RE.finditer(fn.code):
        dst, src, raw_off = m.group(1), m.group(2), m.group(3)
        if dst in allowed_locals:
            off_val = int(raw_off, 16) if raw_off.lower().startswith("0x") else int(raw_off, 10)
            substruct_links.append((dst, src, off_val))

    for _ in range(4):
        changed = False
        for (src_base, off_int), dst_var in var_links.items():
            if dst_var in allowed_locals and dst_var not in matched and src_base in matched:
                src_st = matched[src_base]
                for fld in (src_st.get("flat_fields") or []) + (src_st.get("fields") or []):
                    if int(fld["offset"]) == off_int and fld.get("ptr_to") in gt_structs:
                        matched[dst_var] = gt_structs[fld["ptr_to"]]
                        changed = True
                        break
        for dst_var, src_var in copy_aliases:
            if dst_var not in matched and src_var in matched:
                matched[dst_var] = matched[src_var]
                changed = True
        for dst_var, src_var, off_val in substruct_links:
            if dst_var not in matched and src_var in matched:
                src_st = matched[src_var]
                for fld in src_st.get("fields") or []:
                    if int(fld["offset"]) != off_val:
                        continue
                    raw_ty = str(fld.get("ty") or "").strip().rstrip("*& ").strip()
                    for cand in (raw_ty, STRIP_NS_RE.sub("", raw_ty)):
                        if cand in gt_structs:
                            matched[dst_var] = gt_structs[cand]
                            changed = True
                            break
                    if dst_var in matched:
                        break
        if not changed:
            break
    return matched


def synthesize_function_target(
    fn: FunctionInput,
    gt_fn: dict[str, Any],
    gt_structs: dict[str, dict[str, Any]],
    abi: str,
    bitness: int,
    observability_filter: bool = True,
) -> dict[str, Any] | None:
    """Build a schema-valid, compiler-verified ground-truth JSON target for one function."""
    ptr_bytes = bitness // 8
    clue_bearing = has_semantic_clues(fn)
    obs_map = compute_field_observability(fn)
    base_matches = match_bases_to_gt(fn, gt_fn, gt_structs)

    # Propagate GT structs across local ptr dereferences, copy aliases, and embedded sub-structs.
    matched_structs_by_base = _resolve_local_structs(fn, base_matches, gt_structs)

    # Require all accessed bases to be matched so every struct field in target is grounded in GT.
    accessed_bases = {acc.base for acc in fn.accesses}
    for b in accessed_bases:
        if b not in matched_structs_by_base:
            return None

    # Verify every accessed offset falls inside the matched GT struct.
    for acc in fn.accesses:
        st_sz = int(matched_structs_by_base[acc.base].get("size") or 0)
        if st_sz > 0 and acc.offset >= st_sz:
            return None

    # Build structs[] in sorted base_id & sorted offset order matching build_dynamic_json_schema.
    grouped_accs: dict[str, list[Any]] = defaultdict(list)
    for acc in sorted(fn.accesses, key=lambda a: (a.base, a.offset)):
        grouped_accs[acc.base].append(acc)

    sorted_bases = sorted(grouped_accs)
    struct_name_by_base: dict[str, str] = {}
    auto_name_by_gt_struct: dict[str, str] = {}
    for base_idx, base_id in enumerate(sorted_bases):
        gt_st = matched_structs_by_base[base_id]
        raw_st_name = str(gt_st["name"])
        if clue_bearing:
            clean_st_name = _clean_ident(raw_st_name, "unknown")
            st_name = clean_st_name if _has_name_evidence(fn, raw_st_name) else "unknown"
        else:
            st_name = auto_struct_name(fn.addr, base_idx)
        struct_name_by_base[base_id] = st_name
        auto_name_by_gt_struct.setdefault(raw_st_name, st_name)

    structs_out: list[dict[str, Any]] = []
    field_names: list[tuple[str, str]] = []

    for base_id in sorted_bases:
        gt_st = matched_structs_by_base[base_id]
        raw_st_name = str(gt_st["name"])
        st_name = struct_name_by_base[base_id]

        # Map exact & offset-based GT fields.
        exact_gt: dict[tuple[int, int], dict[str, Any]] = {}
        by_off_gt: dict[int, dict[str, Any]] = {}
        for fld in gt_st.get("flat_fields") or []:
            exact_gt[(int(fld["offset"]), int(fld["sz"]))] = fld
            by_off_gt.setdefault(int(fld["offset"]), fld)
        for fld in gt_st.get("fields") or []:
            exact_gt.setdefault((int(fld["offset"]), int(fld["sz"])), fld)
            by_off_gt.setdefault(int(fld["offset"]), fld)

        # Deduplicate by hex offset taking max size (matching v2 locked prefixItems schema).
        # Input-grounded -O2 overlapping intervals pass through to stitcher/union_find.py.
        acc_by_off: dict[int, tuple[str, int, str]] = {}
        for acc in grouped_accs[base_id]:
            prev = acc_by_off.get(acc.offset)
            if prev is None or acc.size > prev[1]:
                acc_by_off[acc.offset] = (acc.hex_offset, acc.size, acc.raw_type)

        sorted_offs = sorted(acc_by_off.items())
        fields_out: list[dict[str, Any]] = []
        for off_int, (off_hex, obs_sz, raw_acc_ty) in sorted_offs:
            gt_fld = exact_gt.get((off_int, obs_sz)) or by_off_gt.get(off_int)
            obs = obs_map.get(
                (base_id, off_int),
                {
                    "has_deref_chain": False,
                    "has_vtable_call": False,
                    "has_float_op": False,
                    "has_string_or_api_clue": clue_bearing,
                },
            )
            width_scalar = f"uint{obs_sz * 8}_t" if obs_sz in {1, 2, 4, 8} else "uint8_t"
            fallback_scalar = _sanitize_gt_c_type(
                raw_acc_ty,
                abi=abi,
                bitness=bitness,
                fallback=width_scalar,
            )
            if obs_sz != ptr_bytes:
                kind = "data"
                ptr_to = None
                if gt_fld is not None and str(gt_fld["kind"]) == "data":
                    ty = _sanitize_gt_c_type(
                        str(gt_fld["ty"]), abi=abi, bitness=bitness, fallback=fallback_scalar
                    )
                else:
                    ty = fallback_scalar
            else:
                gt_kind = str(gt_fld["kind"]) if gt_fld is not None else "data"
                if gt_kind == "vtbl":
                    if not observability_filter or obs["has_vtable_call"]:
                        kind = "vtbl"
                        ty = "void**"
                        ptr_to = None
                        if clue_bearing:
                            field_names.append((off_hex, "vptr"))
                    elif obs["has_deref_chain"]:
                        kind = "ptr"
                        ty = "void*"
                        ptr_to = None
                    else:
                        kind = "data"
                        ty = width_scalar
                        ptr_to = None
                elif gt_kind == "ptr":
                    if observability_filter and not obs["has_deref_chain"]:
                        kind = "data"
                        ty = width_scalar
                        ptr_to = None
                    else:
                        kind = "ptr"
                        raw_ptr_to = gt_fld.get("ptr_to") if gt_fld is not None else None
                        if raw_ptr_to:
                            raw_ptr_str = str(raw_ptr_to)
                            if not clue_bearing:
                                if raw_ptr_str in auto_name_by_gt_struct:
                                    ptr_to = auto_name_by_gt_struct[raw_ptr_str]
                                    ty = f"{ptr_to}*"
                                else:
                                    ptr_to = None
                                    ty = "void*"
                            else:
                                clean_tgt = _clean_ident(raw_ptr_str, "unknown")
                                if raw_ptr_str == raw_st_name:
                                    tgt_name = st_name
                                elif _has_name_evidence(fn, raw_ptr_str):
                                    tgt_name = clean_tgt
                                else:
                                    tgt_name = "unknown"
                                ptr_to = tgt_name
                                ty = f"{tgt_name}*"
                        else:
                            ptr_to = None
                            ty = _sanitize_gt_c_type(
                                str(gt_fld["ty"]), abi=abi, bitness=bitness, fallback="void*"
                            )
                            if not ty.endswith("*"):
                                ty = "void*"
                else:
                    kind = "data"
                    ptr_to = None
                    if gt_fld is not None and str(gt_fld["kind"]) == "data":
                        ty = _sanitize_gt_c_type(
                            str(gt_fld["ty"]), abi=abi, bitness=bitness, fallback=fallback_scalar
                        )
                    else:
                        ty = fallback_scalar

            fields_out.append(
                {
                    "off": off_hex,
                    "sz": obs_sz,
                    "kind": kind,
                    "ty": ty,
                    "ptr_to": ptr_to,
                    "arr": 1,
                }
            )

        structs_out.append({"base": base_id, "name": st_name, "fields": fields_out})

    # Signature ret / params (in exact fn.params order).
    ret_ty = _sanitize_gt_c_type(
        str(gt_fn.get("ret") or "void"), abi=abi, bitness=bitness, fallback="uint64_t"
    )
    param_pairs = align_params_to_gt(fn, gt_fn, base_matches)
    gt_param_by_id = {gid: gp for gid, gp in param_pairs}

    params_out: list[dict[str, str]] = []
    for pid in fn.params:
        if pid in struct_name_by_base:
            pty = f"{struct_name_by_base[pid]}*"
        elif pid in gt_param_by_id:
            gp = gt_param_by_id[pid]
            if gp.get("points_to_struct"):
                raw_pts = str(gp["points_to_struct"])
                pty = f"{_clean_ident(raw_pts) if _has_name_evidence(fn, raw_pts) else 'unknown'}*"
            else:
                pty = _sanitize_gt_c_type(
                    str(gp["ty"]), abi=abi, bitness=bitness, fallback="uint64_t"
                )
        else:
            pty = "uint64_t" if bitness == 64 else "uint32_t"
        params_out.append({"id": pid, "ty": pty})

    # Locals (struct bases only, matching build_dynamic_json_schema).
    locals_out: list[dict[str, str]] = [
        {"id": lid, "ty": f"{struct_name_by_base[lid]}*"}
        for lid in fn.locals_
        if lid in struct_name_by_base
    ]

    # Evidence-gated names (`[]` when clue-free so decode lock holds).
    if not clue_bearing:
        names_out: list[dict[str, str]] = []
    else:
        gt_demangled = str(gt_fn.get("demangled_name") or "")
        fn_short = gt_demangled.split("(", 1)[0].strip()
        fn_name_clean = _clean_ident(fn_short, "unknown")
        fn_name = fn_name_clean if _has_name_evidence(fn, fn_short) else "unknown"
        names_out = [{"id": "fn", "name": fn_name}]
        seen_name_ids = {"fn"}
        for off_hex, fname in field_names:
            if off_hex not in seen_name_ids:
                seen_name_ids.add(off_hex)
                names_out.append({"id": off_hex, "name": fname})

    default_cc = str(gt_fn.get("cc") or "")
    if not default_cc:
        if abi == "msvc":
            has_this_val = bool(gt_fn.get("has_this", False))
            default_cc = (
                ("__thiscall" if has_this_val else "__cdecl")
                if bitness == 32
                else "__fastcall"
            )
        elif abi == "aapcs64":
            default_cc = "__aapcs64"
        elif abi == "eabi":
            default_cc = "__aapcs"
        else:
            default_cc = "__sysv"

    target = {
        "sig": {
            "ret": ret_ty,
            "cc": default_cc,
            "has_this": bool(gt_fn.get("has_this", False)),
            "params": params_out,
        },
        "locals": locals_out,
        "structs": structs_out,
        "names": names_out,
    }

    # Strict Compiler-Verification Gate: schema + invariants + C syntax + token budget.
    schema = build_dynamic_json_schema(fn)
    try:
        jsonschema.Draft202012Validator(schema).validate(target)
        patch_obj = TypePatchOutput.model_validate(target)
    except Exception:
        return None
    if validate_patch(fn, patch_obj):
        return None
    if _validate_patch_c_syntax(patch_obj):
        return None

    return target


def _load_benchmark_code_hashes() -> set[str]:
    hashes: set[str] = set()
    for bdir in BENCHMARK_DIRS:
        if not bdir.is_dir():
            continue
        for p in bdir.glob("*_extracted.json"):
            data = json.loads(p.read_text(encoding="utf-8"))
            for item in data.get("functions") or []:
                norm = re.sub(r"\s+", " ", str(item.get("code") or "")).strip()
                hashes.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
    return hashes


def _collect_val_hashes(entries: list[dict[str, Any]]) -> set[str]:
    hashes: set[str] = set()
    for entry in entries:
        if str(entry.get("split_role")) != "val_calib":
            continue
        ext_path = Path(entry["ext_json"])
        if not ext_path.is_file():
            continue
        ext_payload = json.loads(ext_path.read_text(encoding="utf-8"))
        for item in ext_payload.get("functions") or []:
            norm = re.sub(r"\s+", " ", str(item.get("code") or "")).strip()
            hashes.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
    return hashes


def _prioritize_bucket(recs: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    tiers: list[list[dict[str, Any]]] = [[], [], [], []]
    for r in recs:
        if r.get("has_vtbl"):
            tiers[0].append(r)
        elif r.get("has_this") or r.get("has_ptr"):
            tiers[1].append(r)
        elif r.get("has_accesses"):
            tiers[2].append(r)
        else:
            tiers[3].append(r)
    ordered: list[dict[str, Any]] = []
    for t in tiers:
        rng.shuffle(t)
        ordered.extend(t)
    return ordered


def _take_with_abi_balance(
    msvc_pool: list[dict[str, Any]],
    sysv_pool: list[dict[str, Any]],
    target_n: int,
    min_msvc_ratio: float,
) -> list[dict[str, Any]]:
    if target_n <= 0 or (not msvc_pool and not sysv_pool):
        return []
    avail = len(msvc_pool) + len(sysv_pool)
    n = min(target_n, avail)
    want_msvc = min(len(msvc_pool), round(n * max(0.5, min_msvc_ratio)))
    want_sysv = min(len(sysv_pool), n - want_msvc)
    taken = msvc_pool[:want_msvc] + sysv_pool[:want_sysv]
    if len(taken) < n:
        rem = n - len(taken)
        if want_msvc < len(msvc_pool):
            taken.extend(msvc_pool[want_msvc : want_msvc + rem])
        elif want_sysv < len(sysv_pool):
            taken.extend(sysv_pool[want_sysv : want_sysv + rem])
    return taken


def _balance_train_records(
    records: list[dict[str, Any]],
    max_train: int,
    target_cpp_ratio: float,
    min_msvc_ratio: float,
    seed: int,
    max_repo_ratio: float = 0.25,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    capped_records = list(records)
    if 0.0 < max_repo_ratio < 1.0 and max_train > 0:
        max_per_repo = max(1, round(max_train * max_repo_ratio))
        by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in records:
            by_repo[str(r["repo"])].append(r)
        capped_records = []
        for repo in sorted(by_repo):
            rlist = by_repo[repo]
            if len(rlist) <= max_per_repo:
                capped_records.extend(rlist)
                continue
            r_msvc = _prioritize_bucket([r for r in rlist if r["abi"] == "msvc"], rng)
            r_sysv = _prioritize_bucket([r for r in rlist if r["abi"] == "sysv"], rng)
            nat_msvc = len(r_msvc) / max(1, len(rlist))
            repo_msvc_ratio = min(0.75, max(min_msvc_ratio, nat_msvc))
            capped_records.extend(
                _take_with_abi_balance(r_msvc, r_sysv, max_per_repo, repo_msvc_ratio)
            )

    cpp_msvc = _prioritize_bucket(
        [r for r in capped_records if r["lang"] == "cpp" and r["abi"] == "msvc"], rng
    )
    cpp_sysv = _prioritize_bucket(
        [r for r in capped_records if r["lang"] == "cpp" and r["abi"] == "sysv"], rng
    )
    c_msvc = _prioritize_bucket(
        [r for r in capped_records if r["lang"] == "c" and r["abi"] == "msvc"], rng
    )
    c_sysv = _prioritize_bucket(
        [r for r in capped_records if r["lang"] == "c" and r["abi"] == "sysv"], rng
    )

    n_cpp_avail = len(cpp_msvc) + len(cpp_sysv)
    n_c_avail = len(c_msvc) + len(c_sysv)
    if target_cpp_ratio >= 1.0:
        max_c_for_ratio = 0
    elif target_cpp_ratio <= 0.0:
        max_c_for_ratio = n_c_avail
    else:
        max_c_for_ratio = round(n_cpp_avail * (1.0 - target_cpp_ratio) / target_cpp_ratio)

    n_cpp_want = min(n_cpp_avail, round(max_train * target_cpp_ratio))
    n_c_want = min(n_c_avail, max(0, max_train - n_cpp_want), max_c_for_ratio)

    # If C is smaller than its 30% cap and C++ has spare capacity up to max_train, fill with C++.
    spare = max_train - (n_cpp_want + n_c_want)
    if spare > 0 and n_cpp_want < n_cpp_avail:
        add_cpp = min(spare, n_cpp_avail - n_cpp_want)
        n_cpp_want += add_cpp

    selected_cpp = _take_with_abi_balance(cpp_msvc, cpp_sysv, n_cpp_want, min_msvc_ratio)
    selected_c = _take_with_abi_balance(c_msvc, c_sysv, n_c_want, min_msvc_ratio)
    combined = selected_cpp + selected_c
    rng.shuffle(combined)
    return combined


def build_sft_dataset(
    manifest_path: Path = CORPUS_BUILD_DIR / "corpus_manifest.json",
    out_dir: Path = DEFAULT_OUT_DIR,
    max_total_chars: int = 10000,
    max_train: int = 80000,
    target_cpp_ratio: float = 0.70,
    min_msvc_ratio: float = 0.50,
    max_repo_ratio: float = 0.25,
    seed: int = 42,
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    entries = list(manifest.get("entries") or [])
    bench_hashes = _load_benchmark_code_hashes()
    val_hashes = _collect_val_hashes(entries)
    seen_train_hashes: set[str] = set()
    seen_val_hashes: set[str] = set()

    raw_train_records: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []
    val_splits_data: dict[str, dict[str, Any]] = {}

    drop_reasons: Counter[str] = Counter()

    for entry in entries:
        repo = str(entry["repo"])
        role = str(entry["split_role"])
        target_kind = str(entry["target"])
        opt_level = str(entry.get("opt") or "O2")
        lang = str(entry.get("lang") or ("c" if repo.lower() in C_LANG_REPOS else "cpp"))
        if role != "val_calib" and repo.lower() in EXCLUDED_TRAIN_REPOS:
            raise RuntimeError(f"Disjointness violation: {repo} found in train corpus manifest!")

        gt_payload = json.loads(Path(entry["gt_json"]).read_text(encoding="utf-8"))
        ext_payload = json.loads(Path(entry["ext_json"]).read_text(encoding="utf-8"))
        abi = str(gt_payload["abi"])
        bitness = int(gt_payload["bitness"])
        gt_structs = dict(gt_payload.get("structs") or {})
        gt_fns_by_rva = {str(gf["rva"]).lower(): gf for gf in (gt_payload.get("functions") or [])}

        if role == "val_calib" and target_kind in {"elf", "pe"}:
            split_name = f"{repo}_x64_{abi}"
            if split_name not in val_splits_data:
                val_splits_data[split_name] = {
                    "name": split_name,
                    "arch": gt_payload["arch"],
                    "abi": abi,
                    "bitness": bitness,
                    "ext_funcs": [],
                    "gt_funcs": [],
                    "gt_structs": {},
                    "rva_map": {},
                    "seen_addrs": set(),
                }

        raw_by_addr = {str(item["addr"]): item for item in (ext_payload.get("functions") or [])}

        for item in ext_payload.get("functions") or []:
            fn = FunctionInput.model_validate(item)
            if not fn.name.startswith("FUN_"):
                drop_reasons["non_fun_name"] += 1
                continue

            code_norm = re.sub(r"\s+", " ", fn.code).strip()
            chash = hashlib.sha256(code_norm.encode("utf-8")).hexdigest()
            if chash in bench_hashes:
                drop_reasons["benchmark_overlap"] += 1
                continue
            if role == "val_calib":
                if chash in seen_val_hashes:
                    drop_reasons["duplicate_code"] += 1
                    continue
            else:
                if chash in val_hashes:
                    drop_reasons["val_calib_overlap"] += 1
                    continue
                if chash in seen_train_hashes:
                    drop_reasons["duplicate_code"] += 1
                    continue

            rva = _ghidra_addr_to_rva(fn.addr, gt_payload).lower()
            gt_fn = gt_fns_by_rva.get(rva)
            if gt_fn is None:
                drop_reasons["unaligned_rva"] += 1
                continue

            target = synthesize_function_target(fn, gt_fn, gt_structs, abi=abi, bitness=bitness)
            if target is None:
                drop_reasons["synthesis_or_gate_reject"] += 1
                continue

            prompt = format_function_prompt(fn)
            target_json = json.dumps(target, separators=(",", ":"))
            if len(prompt) + len(target_json) > max_total_chars:
                drop_reasons["over_char_budget"] += 1
                continue
            if role != "val_calib":
                leak_blob = f"{gt_fn.get('demangled_name', '')} {prompt} {target_json}".lower()
                if any(bad in leak_blob for bad in FORBIDDEN_TRAIN_SUBSTRS):
                    drop_reasons["forbidden_domain_leak"] += 1
                    continue

            has_vtbl = any(
                fld["kind"] == "vtbl" for st in target["structs"] for fld in st["fields"]
            )
            has_ptr = any(
                fld["kind"] == "ptr" for st in target["structs"] for fld in st["fields"]
            )
            rec = {
                "repo": repo,
                "lang": lang,
                "opt": opt_level,
                "target": target_kind,
                "abi": abi,
                "bitness": bitness,
                "addr": fn.addr,
                "rva": rva,
                "code_sha256": chash,
                "has_accesses": bool(fn.accesses),
                "has_this": bool(target["sig"]["has_this"]),
                "has_vtbl": has_vtbl,
                "has_ptr": has_ptr,
                "has_ptr_or_vtbl": has_vtbl or has_ptr,
                "prompt": prompt,
                "target_json": target_json,
            }

            if role == "val_calib":
                seen_val_hashes.add(chash)
                val_records.append(rec)
                if target_kind in {"elf", "pe"}:
                    sdata = val_splits_data[f"{repo}_x64_{abi}"]
                    if fn.addr not in sdata["seen_addrs"]:
                        sdata["seen_addrs"].add(fn.addr)
                        sdata["ext_funcs"].append(raw_by_addr[fn.addr])
                        sdata["gt_funcs"].append(gt_fn)
                        sdata["rva_map"][fn.addr] = rva
                        for gp in gt_fn.get("params") or []:
                            pts = gp.get("points_to_struct")
                            if pts and pts in gt_structs:
                                sdata["gt_structs"][pts] = gt_structs[pts]
            else:
                seen_train_hashes.add(chash)
                raw_train_records.append(rec)

    train_records = _balance_train_records(
        raw_train_records,
        max_train=max_train,
        target_cpp_ratio=target_cpp_ratio,
        min_msvc_ratio=min_msvc_ratio,
        seed=seed,
        max_repo_ratio=max_repo_ratio,
    )

    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val_calib.jsonl"
    prompts_path = out_dir / "prompts.json"
    train_path.write_text("\n".join(json.dumps(r) for r in train_records) + "\n", encoding="utf-8")
    val_path.write_text("\n".join(json.dumps(r) for r in val_records) + "\n", encoding="utf-8")
    prompts_path.write_text(
        json.dumps(
            {
                "SYSTEM_PROMPT": SYSTEM_PROMPT,
                "ONE_SHOT_USER": ONE_SHOT_USER,
                "ONE_SHOT_ASSISTANT": ONE_SHOT_ASSISTANT,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Write val_calib_bench covering all available pugixml splits (ELF + MSVC PE).
    val_bench_dir = out_dir / "val_calib_bench"
    val_bench_dir.mkdir(parents=True, exist_ok=True)
    manifest_splits: list[dict[str, Any]] = []
    val_bench_total = 0
    for split_name in sorted(val_splits_data):
        sdata = val_splits_data[split_name]
        ext_fname = f"{split_name}_extracted.json"
        gt_fname = f"{split_name}_gt.json"
        (val_bench_dir / ext_fname).write_text(
            json.dumps(
                {
                    "arch": sdata["arch"],
                    "abi": sdata["abi"],
                    "bitness": sdata["bitness"],
                    "functions": sdata["ext_funcs"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (val_bench_dir / gt_fname).write_text(
            json.dumps(
                {
                    "arch": sdata["arch"],
                    "abi": sdata["abi"],
                    "bitness": sdata["bitness"],
                    "structs": sdata["gt_structs"],
                    "functions": sdata["gt_funcs"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        manifest_splits.append(
            {
                "name": split_name,
                "extracted": ext_fname,
                "ground_truth": gt_fname,
                "rva_map": sdata["rva_map"],
            }
        )
        val_bench_total += len(sdata["ext_funcs"])
    (val_bench_dir / "manifest.json").write_text(
        json.dumps({"name": "val_calib_pugixml", "splits": manifest_splits}, indent=2),
        encoding="utf-8",
    )

    repo_counts = Counter(f"{r['repo']}/{r['target']}" for r in train_records)
    abi_counts = Counter(r["abi"] for r in train_records)
    opt_counts = Counter(r["opt"] for r in train_records)
    lang_counts = Counter(r["lang"] for r in train_records)
    n_train = len(train_records)
    cpp_count = lang_counts.get("cpp", 0)
    c_count = lang_counts.get("c", 0)
    msvc_count = abi_counts.get("msvc", 0)

    repo_totals = Counter(str(r["repo"]) for r in train_records)
    top_repo, top_repo_cnt = repo_totals.most_common(1)[0] if repo_totals else ("", 0)
    has_this_cnt = sum(1 for r in train_records if r["has_this"])

    train_hashes_final = {r["code_sha256"] for r in train_records}
    stats = {
        "raw_verified_pool_count": len(raw_train_records),
        "train_count": n_train,
        "val_calib_count": len(val_records),
        "val_calib_bench_funcs": val_bench_total,
        "cpp_count": cpp_count,
        "c_count": c_count,
        "cpp_ratio": round(cpp_count / max(1, n_train), 4),
        "msvc_ratio": round(msvc_count / max(1, n_train), 4),
        "max_repo_name": top_repo,
        "max_repo_count": top_repo_cnt,
        "max_repo_share": round(top_repo_cnt / max(1, n_train), 4),
        "train_with_accesses": sum(1 for r in train_records if r["has_accesses"]),
        "train_has_this": has_this_cnt,
        "train_has_this_false": n_train - has_this_cnt,
        "train_has_vtbl": sum(1 for r in train_records if r["has_vtbl"]),
        "train_has_ptr": sum(1 for r in train_records if r["has_ptr"]),
        "train_with_ptr_or_vtbl": sum(1 for r in train_records if r["has_ptr_or_vtbl"]),
        "opt_counts": dict(sorted(opt_counts.items())),
        "abi_counts": dict(sorted(abi_counts.items())),
        "repo_totals": dict(repo_totals.most_common()),
        "repo_counts": dict(sorted(repo_counts.items())),
        "drop_reasons": dict(drop_reasons),
        "benchmark_overlap_count": len(train_hashes_final & bench_hashes),
        "val_overlap_count": len(train_hashes_final & seen_val_hashes),
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Synthesize verified SFT JSONL dataset")
    parser.add_argument("--manifest", type=Path, default=CORPUS_BUILD_DIR / "corpus_manifest.json")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-chars", type=int, default=10000)
    parser.add_argument("--max-train", type=int, default=80000)
    parser.add_argument("--target-cpp-ratio", type=float, default=0.70)
    parser.add_argument("--min-msvc-ratio", type=float, default=0.50)
    parser.add_argument("--max-repo-ratio", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    stats = build_sft_dataset(
        manifest_path=args.manifest,
        out_dir=args.out,
        max_total_chars=args.max_chars,
        max_train=args.max_train,
        target_cpp_ratio=args.target_cpp_ratio,
        min_msvc_ratio=args.min_msvc_ratio,
        max_repo_ratio=args.max_repo_ratio,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
