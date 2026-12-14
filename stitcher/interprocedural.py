"""Pass-2 interprocedural & stitcher-to-function propagation (0 extra LLM calls)."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from eval.scorer import _infer_ghidra_param_reg_classes, _validate_patch_c_syntax
from serving.client import InferenceResult
from serving.schema import (
    BinaryPatchPlan,
    CallerBinding,
    FunctionInput,
    LocalType,
    ParamType,
    StructField,
    TypePatchOutput,
    parse_ghidra_var_types,
    parse_int_literal,
    validate_patch,
)
from stitcher.union_find import _is_generic_name, _var_node, stitch_binary

_WIDTH_ONLY_SCALARS = frozenset(
    {
        "uint8_t",
        "int8_t",
        "uint16_t",
        "int16_t",
        "uint32_t",
        "int32_t",
        "uint64_t",
        "int64_t",
        "ulong",
        "long",
        "ulonglong",
        "longlong",
        "undefined",
        "undefined1",
        "undefined2",
        "undefined4",
        "undefined8",
        "unknown",
    }
)
_GENERIC_PTR_TYS = frozenset({"void*", "void *", "void**", "unknown*"})
_SPECIFIC_SCALARS = frozenset({"float", "double", "bool", "char"})
_FLOAT_TYS = frozenset({"float", "double"})

_CALL_NAME_RE = re.compile(r"\b(?:thunk_)?((?:FUN|fn)_[0-9a-fA-F]+)\s*\(")
_VAR_COPY_RE = re.compile(
    r"^\s*([pv]\d+)\s*=\s*(?:\([^;()=]+\)\s*)?([pv]\d+)\s*;\s*$", re.MULTILINE
)
_FIELD_LOAD_RE = re.compile(
    r"\b([pv]\d+)\s*=\s*(?:\([^;()=]+\)\s*)?\*\([^;*]+\*\)\(\s*(\([^;()=]+\)\s*)?([pv]\d+)\s*"
    r"(?:\+\s*(0x[0-9a-fA-F]+|\d+))?\s*\)\s*;"
)
_FIELD_INDEX_LOAD_RE = re.compile(
    r"\b([pv]\d+)\s*=\s*(?:\([^;()=]+\)\s*)?([pv]\d+)\s*\[\s*(0x[0-9a-fA-F]+|\d+)\s*\]\s*;"
)
_DEREF_EXPR_RE = re.compile(
    r"^(?:\([^()]+\)\s*)?\*\([^()*]+\*\)\(\s*(\([^()]+\)\s*)?([pv]\d+)\s*(?:\+\s*(0x[0-9a-fA-F]+|\d+))?\s*\)$"
)
_BARE_DEREF_EXPR_RE = re.compile(r"^(?:\([^()]+\)\s*)?\*\s*(?:\([^()*]+\*\)\s*)?([pv]\d+)\s*$")
_INDEX_DEREF_EXPR_RE = re.compile(
    r"^(?:\([^()]+\)\s*)?([pv]\d+)\s*\[\s*(0x[0-9a-fA-F]+|\d+)\s*\]\s*$"
)
_VAR_EXPR_RE = re.compile(r"^(?:\([^()]+\)\s*)?([pv]\d+)\s*$")
_STORE_CALL_RE = re.compile(
    r"\*\([^;*]+\*\)\(\s*(\([^;()=]+\)\s*)?([pv]\d+)\s*(?:\+\s*(0x[0-9a-fA-F]+|\d+))?\s*\)\s*=\s*"
    r"(?:\([^;()=]+\)\s*)?(?:thunk_)?((?:FUN|fn)_[0-9a-fA-F]+)\s*\("
)
_BARE_STORE_CALL_RE = re.compile(
    r"\*\([^;*]+\*\)\s*([pv]\d+)\s*=\s*(?:\([^;()=]+\)\s*)?(?:thunk_)?((?:FUN|fn)_[0-9a-fA-F]+)\s*\("
)
_RET_VAR_CALL_RE = re.compile(
    r"\b([pv]\d+)\s*=\s*(?:\([^;()=]+\)\s*)?(?:thunk_)?((?:FUN|fn)_[0-9a-fA-F]+)\s*\("
)
_STORE_VAR_RE = re.compile(
    r"\*\([^;*]+\*\)\(\s*(\([^;()=]+\)\s*)?([pv]\d+)\s*(?:\+\s*(0x[0-9a-fA-F]+|\d+))?\s*\)\s*=\s*"
    r"(?:\([^;()=]+\)\s*)?([pv]\d+)\s*;"
)
_BARE_STORE_VAR_RE = re.compile(
    r"\*\([^;*]+\*\)\s*([pv]\d+)\s*=\s*(?:\([^;()=]+\)\s*)?([pv]\d+)\s*;"
)


@dataclass(frozen=True)
class _FieldLoadEdge:
    caller: str
    base: str
    offset: int
    callee: str
    dst_param: str


@dataclass(frozen=True)
class _ReturnFieldEdge:
    caller: str
    base: str
    offset: int
    callee: str


@dataclass(frozen=True)
class _ReturnVarEdge:
    caller: str
    dst_var: str
    callee: str


@dataclass(frozen=True)
class _StoreVarEdge:
    fn_addr: str
    base: str
    offset: int
    src_var: str


@dataclass
class _ExtractedCallFacts:
    extra_bindings: list[CallerBinding]
    field_load_edges: list[_FieldLoadEdge]
    return_field_edges: list[_ReturnFieldEdge]
    return_var_edges: list[_ReturnVarEdge]
    store_var_edges: list[_StoreVarEdge]


def _parse_int_offset(raw: str | None) -> int:
    if not raw:
        return 0
    try:
        val = int(raw, 16) if raw.lower().startswith("0x") else int(raw, 10)
    except ValueError:
        return -1
    return val if 0 <= val <= 0x100000 else -1


def _split_top_level_args(arg_blob: str) -> list[str]:
    args: list[str] = []
    cur: list[str] = []
    depth = 0
    in_str: str | None = None
    i = 0
    n = len(arg_blob)
    while i < n:
        ch = arg_blob[i]
        if in_str:
            cur.append(ch)
            if ch == "\\" and i + 1 < n:
                i += 1
                cur.append(arg_blob[i])
            elif ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            cur.append(ch)
            i += 1
            continue
        if ch == "," and depth == 0:
            args.append("".join(cur).strip())
            cur = []
            i += 1
            continue
        if ch in "([":
            depth += 1
        elif ch in ")]" and depth > 0:
            depth -= 1
        cur.append(ch)
        i += 1
    tail = "".join(cur).strip()
    if tail:
        args.append(tail)
    return args


def _iter_balanced_calls(code: str) -> list[tuple[int, str, str]]:
    """Return `(name_start_idx, fn_name, raw_arg_str)` for balanced FUN_ calls."""
    calls: list[tuple[int, str, str]] = []
    n = len(code)
    for m in _CALL_NAME_RE.finditer(code):
        fn_name = m.group(1)
        pos = m.end() - 1  # points at '('
        depth = 0
        in_str: str | None = None
        j = pos
        while j < n:
            ch = code[j]
            if in_str:
                if ch == "\\" and j + 1 < n:
                    j += 2
                    continue
                if ch == in_str:
                    in_str = None
                j += 1
                continue
            if ch in ('"', "'"):
                in_str = ch
                j += 1
                continue
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    calls.append((m.start(), fn_name, code[pos + 1 : j]))
                    break
            j += 1
    return calls


def _resolve_root_alias(var: str, aliases: dict[str, str]) -> str:
    cur = var
    seen: set[str] = set()
    while cur in aliases and cur not in seen:
        seen.add(cur)
        cur = aliases[cur]
    return cur


def _extract_call_facts(functions: list[FunctionInput]) -> _ExtractedCallFacts:
    fn_by_name: dict[str, FunctionInput] = {}
    for fn in functions:
        fn_by_name[fn.name.lower()] = fn
        if fn.addr.lower().startswith("0x"):
            hex_part = fn.addr.lower()[2:]
            fn_by_name.setdefault(f"fun_{hex_part}", fn)
            fn_by_name.setdefault(f"fn_{hex_part}", fn)
            try:
                addr_int = int(hex_part, 16)
                fn_by_name.setdefault(f"fun_{addr_int:08x}", fn)
                fn_by_name.setdefault(f"fn_{addr_int:08x}", fn)
            except ValueError:
                pass

    extra_bindings: list[CallerBinding] = []
    seen_bindings: set[tuple[str, str, str, str]] = set()
    field_load_edges: list[_FieldLoadEdge] = []
    seen_field_edges: set[tuple[str, str, int, str, str]] = set()
    for fn in functions:
        for b in fn.graph.caller_bindings:
            b_kind = getattr(b, "kind", "var") or "var"
            if b_kind == "field_load" and b.src_base is not None and b.src_off is not None:
                fkey = (b.caller, b.src_base, int(b.src_off), b.callee, b.dst_param)
                if fkey not in seen_field_edges:
                    seen_field_edges.add(fkey)
                    field_load_edges.append(
                        _FieldLoadEdge(
                            caller=b.caller,
                            base=b.src_base,
                            offset=int(b.src_off),
                            callee=b.callee,
                            dst_param=b.dst_param,
                        )
                    )
            elif b_kind == "var" and b.src_var:
                seen_bindings.add((b.caller, b.callee, b.src_var, b.dst_param))

    return_field_edges: list[_ReturnFieldEdge] = []
    return_var_edges: list[_ReturnVarEdge] = []
    store_var_edges: list[_StoreVarEdge] = []

    for fn in functions:
        code = fn.code or ""
        if not code:
            continue
        ptr_bytes = max(1, int(fn.bitness or 64) // 8)
        _, strides = parse_ghidra_var_types(code, ptr_bytes, abi=fn.abi, bitness=fn.bitness)

        def _scale_off(
            base_var: str,
            raw_off_s: str | None,
            has_inner_cast: bool,
            fn_strides: dict[str, int] = strides,
        ) -> int:
            val = _parse_int_offset(raw_off_s)
            if val < 0:
                return -1
            if not has_inner_cast and val > 0:
                st = fn_strides.get(base_var, 1)
                if st > 1:
                    val *= st
            return val if 0 <= val <= 0x100000 else -1

        var_aliases: dict[str, str] = {}
        for m in _VAR_COPY_RE.finditer(code):
            dst, src = m.group(1), m.group(2)
            if dst != src:
                var_aliases[dst] = src

        field_loads: dict[str, tuple[str, int]] = {}
        for m in _FIELD_LOAD_RE.finditer(code):
            dst, cast_s, base, raw_off = m.group(1), m.group(2), m.group(3), m.group(4)
            off = _scale_off(base, raw_off, cast_s is not None)
            if off >= 0:
                field_loads[dst] = (base, off)
        for m in _FIELD_INDEX_LOAD_RE.finditer(code):
            dst, base, raw_idx = m.group(1), m.group(2), m.group(3)
            st = strides.get(base, ptr_bytes)
            off = parse_int_literal(raw_idx) * st
            if 0 <= off <= 0x100000:
                field_loads[dst] = (base, off)
        for m in re.finditer(
            r"\b([pv]\d+)\s*=\s*(?:\([^;()=]+\)\s*)?\*\([^;*]+\*\)\s*([pv]\d+)\s*;",
            code,
        ):
            field_loads[m.group(1)] = (m.group(2), 0)

        for m in _STORE_VAR_RE.finditer(code):
            cast_s, base, raw_off, rhs = m.group(1), m.group(2), m.group(3), m.group(4)
            off = _scale_off(base, raw_off, cast_s is not None)
            if off >= 0:
                store_var_edges.append(
                    _StoreVarEdge(
                        fn_addr=fn.addr,
                        base=base,
                        offset=off,
                        src_var=_resolve_root_alias(rhs, var_aliases),
                    )
                )
        for m in _BARE_STORE_VAR_RE.finditer(code):
            store_var_edges.append(
                _StoreVarEdge(
                    fn_addr=fn.addr,
                    base=m.group(1),
                    offset=0,
                    src_var=_resolve_root_alias(m.group(2), var_aliases),
                )
            )

        for m in _STORE_CALL_RE.finditer(code):
            callee_fn = fn_by_name.get(m.group(4).lower())
            off = _scale_off(m.group(2), m.group(3), m.group(1) is not None)
            if callee_fn is not None and off >= 0:
                return_field_edges.append(
                    _ReturnFieldEdge(
                        caller=fn.addr,
                        base=m.group(2),
                        offset=off,
                        callee=callee_fn.addr,
                    )
                )
        for m in _BARE_STORE_CALL_RE.finditer(code):
            callee_fn = fn_by_name.get(m.group(2).lower())
            if callee_fn is not None:
                return_field_edges.append(
                    _ReturnFieldEdge(
                        caller=fn.addr,
                        base=m.group(1),
                        offset=0,
                        callee=callee_fn.addr,
                    )
                )
        for m in _RET_VAR_CALL_RE.finditer(code):
            callee_fn = fn_by_name.get(m.group(2).lower())
            if callee_fn is not None:
                return_var_edges.append(
                    _ReturnVarEdge(caller=fn.addr, dst_var=m.group(1), callee=callee_fn.addr)
                )

        for _, fn_name, raw_arg_blob in _iter_balanced_calls(code):
            callee_fn = fn_by_name.get(fn_name.lower())
            if callee_fn is None or not callee_fn.params:
                continue
            args = _split_top_level_args(raw_arg_blob)
            for idx, arg in enumerate(args):
                if idx >= len(callee_fn.params):
                    break
                dst_param = callee_fn.params[idx]

                # Reject address arithmetic `(base + off)` or `&expr` so embedded structs
                # are never mistaken for dereferenced pointer fields.
                dm = _DEREF_EXPR_RE.match(arg)
                if dm:
                    off = _scale_off(dm.group(2), dm.group(3), dm.group(1) is not None)
                    if off >= 0:
                        field_load_edges.append(
                            _FieldLoadEdge(
                                caller=fn.addr,
                                base=dm.group(2),
                                offset=off,
                                callee=callee_fn.addr,
                                dst_param=dst_param,
                            )
                        )
                    continue
                bm = _BARE_DEREF_EXPR_RE.match(arg)
                if bm:
                    field_load_edges.append(
                        _FieldLoadEdge(
                            caller=fn.addr,
                            base=bm.group(1),
                            offset=0,
                            callee=callee_fn.addr,
                            dst_param=dst_param,
                        )
                    )
                    continue
                im = _INDEX_DEREF_EXPR_RE.match(arg)
                if im:
                    st = strides.get(im.group(1), ptr_bytes)
                    off = parse_int_literal(im.group(2)) * st
                    if 0 <= off <= 0x100000:
                        field_load_edges.append(
                            _FieldLoadEdge(
                                caller=fn.addr,
                                base=im.group(1),
                                offset=off,
                                callee=callee_fn.addr,
                                dst_param=dst_param,
                            )
                        )
                    continue

                vm = _VAR_EXPR_RE.match(arg)
                if vm:
                    var_name = vm.group(1)
                    if var_name in field_loads:
                        b_var, b_off = field_loads[var_name]
                        field_load_edges.append(
                            _FieldLoadEdge(
                                caller=fn.addr,
                                base=b_var,
                                offset=b_off,
                                callee=callee_fn.addr,
                                dst_param=dst_param,
                            )
                        )
                    root_var = _resolve_root_alias(var_name, var_aliases)
                    bkey = (fn.addr, callee_fn.addr, root_var, dst_param)
                    if bkey not in seen_bindings:
                        seen_bindings.add(bkey)
                        extra_bindings.append(
                            CallerBinding(
                                caller=fn.addr,
                                callee=callee_fn.addr,
                                src_var=root_var,
                                dst_param=dst_param,
                            )
                        )

    return _ExtractedCallFacts(
        extra_bindings=extra_bindings,
        field_load_edges=field_load_edges,
        return_field_edges=return_field_edges,
        return_var_edges=return_var_edges,
        store_var_edges=store_var_edges,
    )


def _type_rank(ty: str, kind: str = "data", ptr_to: str | None = None) -> int:
    s = ty.strip()
    low = s.lower()
    if kind == "vtbl":
        return 6
    if not s or low in {"void", "unknown"}:
        return 0
    if kind == "data" and low in _WIDTH_ONLY_SCALARS:
        return 1
    if kind == "data" and low in _SPECIFIC_SCALARS:
        return 2
    if kind == "data":
        # Non-width named struct/enum scalar
        return 3
    if low in _GENERIC_PTR_TYS:
        return 3
    if ptr_to and not _is_generic_name(ptr_to):
        return 5
    return 4


def _is_weak_scalar_or_generic_ptr(ty: str, kind: str) -> bool:
    low = ty.strip().lower()
    return (kind == "data" and low in _WIDTH_ONLY_SCALARS) or (low in _GENERIC_PTR_TYS)


def _reg_compatible(ty_a: str, reg_a: str, ty_b: str, reg_b: str) -> bool:
    if reg_a != reg_b:
        return False
    a_float = ty_a.strip().lower() in _FLOAT_TYS
    b_float = ty_b.strip().lower() in _FLOAT_TYS
    if reg_a == "float":
        return True
    return not (a_float or b_float)


def _field_matches_target_upgrade(
    cur_fld: StructField,
    cand_kind: str,
    cand_ty: str,
    cand_ptr_to: str | None,
    ptr_bytes: int,
) -> bool:
    if cand_kind in {"ptr", "vtbl"} and cur_fld.sz != ptr_bytes:
        return False
    cur_rank = _type_rank(cur_fld.ty, cur_fld.kind, cur_fld.ptr_to)
    cand_rank = _type_rank(cand_ty, cand_kind, cand_ptr_to)
    if cur_fld.kind == "vtbl":
        return False
    if cand_kind == "vtbl":
        return cur_fld.sz == ptr_bytes and cur_fld.kind != "vtbl"
    if cur_fld.kind == "data" and cur_fld.ty.strip().lower() in _WIDTH_ONLY_SCALARS:
        return cand_rank >= 2
    if cur_fld.kind == "ptr" and cand_kind == "ptr":
        cur_low = cur_fld.ty.strip().lower()
        return (cur_low in _GENERIC_PTR_TYS) and cand_rank > cur_rank
    return False


def _build_stitched_node_map(plan: BinaryPatchPlan) -> tuple[dict[str, str], dict[str, Any]]:
    node_to_st: dict[str, str] = {}
    st_by_name: dict[str, Any] = {}
    for st in plan.structs:
        st_by_name[st.name] = st
        for sb in st.source_bases:
            if ":" in sb:
                faddr, base = sb.split(":", 1)
                node_to_st[_var_node(faddr, base)] = st.name
    return node_to_st, st_by_name


def _get_param_ty(patch: TypePatchOutput, pid: str) -> str | None:
    for p in patch.sig.params:
        if p.id == pid:
            return p.ty
    return None


def _set_param_ty(patch: TypePatchOutput, pid: str, new_ty: str) -> bool:
    for p in patch.sig.params:
        if p.id == pid and p.ty != new_ty:
            p.ty = new_ty
            return True
    return False


def _get_local_ty(patch: TypePatchOutput, lid: str) -> str | None:
    for loc in patch.locals:
        if loc.id == lid:
            return loc.ty
    return None


def _set_var_ty(
    fn: FunctionInput, patch: TypePatchOutput, var_id: str, new_ty: str
) -> bool:
    if var_id in fn.params:
        for p in patch.sig.params:
            if p.id == var_id:
                if p.ty != new_ty:
                    p.ty = new_ty
                    return True
                return False
        patch.sig.params.append(ParamType(id=var_id, ty=new_ty))
        return True
    if var_id in fn.locals_:
        for loc in patch.locals:
            if loc.id == var_id:
                if loc.ty != new_ty:
                    loc.ty = new_ty
                    return True
                return False
        patch.locals.append(LocalType(id=var_id, ty=new_ty))
        return True
    return False


def _param_or_stitched_ptr(
    fn_addr: str,
    var_id: str,
    patch: TypePatchOutput,
    node_to_st: dict[str, str],
) -> tuple[str | None, str | None]:
    st_name = node_to_st.get(_var_node(fn_addr, var_id))
    if st_name:
        return f"{st_name}*", st_name
    raw_ty = _get_param_ty(patch, var_id) or _get_local_ty(patch, var_id)
    if raw_ty and "*" in raw_ty and raw_ty.strip().lower() not in _GENERIC_PTR_TYS:
        return raw_ty.strip(), None
    return None, None


def _can_upgrade_var_ty(
    cur_ty: str | None,
    cand_ty: str,
    reg_a: str,
    reg_b: str,
) -> bool:
    cand_s = cand_ty.strip()
    if not cand_s or cand_s.lower() in {"void", "unknown"}:
        return False
    if "*" in cand_s and (
        cand_s.lower() in _GENERIC_PTR_TYS or _is_generic_name(cand_s.rstrip("* "))
    ):
        # Never overwrite scalar/generic params with anonymous void*/unknown*/AutoStruct_*.
        return False
    if not _reg_compatible(cur_ty or "uint64_t", reg_a, cand_s, reg_b):
        return False
    if not cur_ty:
        return _type_rank(cand_s, "ptr" if "*" in cand_s else "data") >= 3
    cur_kind = "ptr" if "*" in cur_ty else "data"
    cand_kind = "ptr" if "*" in cand_s else "data"
    if not _is_weak_scalar_or_generic_ptr(cur_ty, cur_kind):
        return False
    return _type_rank(cand_s, cand_kind) > _type_rank(cur_ty, cur_kind)


def propagate_interprocedural(
    functions: list[FunctionInput],
    results_by_addr: dict[str, InferenceResult],
    plan: BinaryPatchPlan,
    *,
    arch: str,
    abi: str,
    bitness: int,
    confidence_threshold: float = 0.0,
    max_rounds: int = 3,
) -> tuple[BinaryPatchPlan, dict[str, InferenceResult]]:
    """Iteratively propagate stitched structs & callee/caller types across call edges."""
    ptr_bytes = max(1, bitness // 8)
    fn_by_addr: dict[str, FunctionInput] = {fn.addr: fn for fn in functions}
    reg_classes_by_fn: dict[str, dict[str, str]] = {
        fn.addr: _infer_ghidra_param_reg_classes(fn) for fn in functions
    }
    facts = _extract_call_facts(functions)

    # Initial Pass-1 backups for guaranteed 100% clean-apply revert on any anomaly.
    pass1_patches: dict[str, TypePatchOutput] = {
        addr: res.patch.model_copy(deep=True) for addr, res in results_by_addr.items()
    }
    working_results: dict[str, InferenceResult] = {
        addr: res.model_copy(deep=True) for addr, res in results_by_addr.items()
    }
    propagated_by_addr: dict[str, set[str]] = defaultdict(set)
    promoted_ptr_links: dict[tuple[str, str, int], str] = {}

    cur_plan = plan
    # Incorporate call-site bindings parsed from code before fixed-point iterations.
    if facts.extra_bindings:
        cur_plan = stitch_binary(
            functions=functions,
            results=working_results,
            arch=arch,
            abi=abi,
            bitness=bitness,
            confidence_threshold=confidence_threshold,
            extra_bindings=facts.extra_bindings,
        )

    total_ptrs = 0
    total_vtbls = 0
    total_scalars = 0
    total_params = 0
    total_rets = 0
    rounds_run = 0

    all_var_edges: list[CallerBinding] = list(facts.extra_bindings)
    seen_all_b = {(b.caller, b.callee, b.src_var, b.dst_param) for b in all_var_edges}
    for fn in functions:
        for b in fn.graph.caller_bindings:
            if (getattr(b, "kind", "var") or "var") != "var" or not b.src_var:
                continue
            key = (b.caller, b.callee, b.src_var, b.dst_param)
            if key not in seen_all_b:
                seen_all_b.add(key)
                all_var_edges.append(b)

    for _rnd in range(1, max_rounds + 1):
        rounds_run = _rnd
        node_to_st, st_by_name = _build_stitched_node_map(cur_plan)
        changed = False
        modified_addrs: set[str] = set()

        def _eligible(addr: str, active_plan: BinaryPatchPlan = cur_plan) -> bool:
            r = working_results.get(addr)
            if r is None or r.validation_errors:
                return False
            plan_rec = active_plan.functions.get(addr)
            return not (plan_rec is not None and plan_rec.confidence < confidence_threshold)

        # A. Stitcher-to-function consensus back-propagation (promotes abstained fields).
        for st in cur_plan.structs:
            consensus_by_off = {f.off: f for f in st.fields}
            for sb in st.source_bases:
                if ":" not in sb:
                    continue
                faddr, base = sb.split(":", 1)
                if not _eligible(faddr):
                    continue
                patch = working_results[faddr].patch
                sp = next((s for s in patch.structs if s.base == base), None)
                if sp is None:
                    continue
                for idx, fld in enumerate(sp.fields):
                    sf = consensus_by_off.get(fld.off)
                    if sf is None or sf.sz != fld.sz:
                        continue
                    if _field_matches_target_upgrade(fld, sf.kind, sf.ty, sf.ptr_to, ptr_bytes):
                        sp.fields[idx] = StructField(
                            off=fld.off,
                            sz=fld.sz,
                            kind=sf.kind,
                            ty=sf.ty,
                            ptr_to=sf.ptr_to,
                            arr=fld.arr,
                        )
                        propagated_by_addr[faddr].add(f"{base}:{fld.off}")
                        modified_addrs.add(faddr)
                        changed = True
                        if sf.kind == "vtbl":
                            total_vtbls += 1
                        elif sf.kind == "ptr":
                            total_ptrs += 1
                        else:
                            total_scalars += 1

        # B. Interprocedural FieldLoadToParam promotion: *(base + off) passed to callee param.
        for edge in facts.field_load_edges:
            if not _eligible(edge.caller) or not _eligible(edge.callee):
                continue
            c_patch = working_results[edge.caller].patch
            k_patch = working_results[edge.callee].patch
            cand_ty, cand_ptr_to = _param_or_stitched_ptr(
                edge.callee, edge.dst_param, k_patch, node_to_st
            )
            if not cand_ty:
                continue
            sp = next((s for s in c_patch.structs if s.base == edge.base), None)
            if sp is None:
                continue
            off_hx = f"0x{edge.offset:x}"
            for idx, fld in enumerate(sp.fields):
                if fld.off != off_hx:
                    continue
                if _field_matches_target_upgrade(fld, "ptr", cand_ty, cand_ptr_to, ptr_bytes):
                    sp.fields[idx] = StructField(
                        off=fld.off,
                        sz=fld.sz,
                        kind="ptr",
                        ty=cand_ty,
                        ptr_to=cand_ptr_to,
                        arr=fld.arr,
                    )
                    promoted_ptr_links[(edge.caller, edge.base, edge.offset)] = _var_node(
                        edge.callee, edge.dst_param
                    )
                    propagated_by_addr[edge.caller].add(f"{edge.base}:{off_hx}")
                    modified_addrs.add(edge.caller)
                    changed = True
                    total_ptrs += 1

        # C. ReturnToField & intra-fn StoreVarToField promotion.
        for edge in facts.return_field_edges:
            if not _eligible(edge.caller) or not _eligible(edge.callee):
                continue
            k_patch = working_results[edge.callee].patch
            ret_ty = k_patch.sig.ret.strip()
            if "*" not in ret_ty:
                continue
            c_patch = working_results[edge.caller].patch
            sp = next((s for s in c_patch.structs if s.base == edge.base), None)
            if sp is None:
                continue
            off_hx = f"0x{edge.offset:x}"
            cand_ptr_to = ret_ty.rstrip("* ") if ret_ty.rstrip("* ") in st_by_name else None
            for idx, fld in enumerate(sp.fields):
                if fld.off != off_hx:
                    continue
                if _field_matches_target_upgrade(fld, "ptr", ret_ty, cand_ptr_to, ptr_bytes):
                    sp.fields[idx] = StructField(
                        off=fld.off,
                        sz=fld.sz,
                        kind="ptr",
                        ty=ret_ty,
                        ptr_to=cand_ptr_to,
                        arr=fld.arr,
                    )
                    propagated_by_addr[edge.caller].add(f"{edge.base}:{off_hx}")
                    modified_addrs.add(edge.caller)
                    changed = True
                    total_ptrs += 1

        for edge in facts.store_var_edges:
            if not _eligible(edge.fn_addr):
                continue
            patch = working_results[edge.fn_addr].patch
            cand_ty, cand_ptr_to = _param_or_stitched_ptr(
                edge.fn_addr, edge.src_var, patch, node_to_st
            )
            if not cand_ty:
                continue
            sp = next((s for s in patch.structs if s.base == edge.base), None)
            if sp is None:
                continue
            off_hx = f"0x{edge.offset:x}"
            for idx, fld in enumerate(sp.fields):
                if fld.off != off_hx:
                    continue
                if _field_matches_target_upgrade(fld, "ptr", cand_ty, cand_ptr_to, ptr_bytes):
                    sp.fields[idx] = StructField(
                        off=fld.off,
                        sz=fld.sz,
                        kind="ptr",
                        ty=cand_ty,
                        ptr_to=cand_ptr_to,
                        arr=fld.arr,
                    )
                    promoted_ptr_links[(edge.fn_addr, edge.base, edge.offset)] = _var_node(
                        edge.fn_addr, edge.src_var
                    )
                    propagated_by_addr[edge.fn_addr].add(f"{edge.base}:{off_hx}")
                    modified_addrs.add(edge.fn_addr)
                    changed = True
                    total_ptrs += 1

        # D. Bidirectional parameter & return signature propagation (non-AutoStruct types only
        #    for signature params unless cur_ty is weak scalar, preserving C types).
        for b in all_var_edges:
            if not _eligible(b.caller) or not _eligible(b.callee):
                continue
            c_fn = fn_by_addr.get(b.caller)
            k_fn = fn_by_addr.get(b.callee)
            if c_fn is None or k_fn is None:
                continue
            c_patch = working_results[b.caller].patch
            k_patch = working_results[b.callee].patch
            c_reg = reg_classes_by_fn[b.caller].get(b.src_var, "int")
            k_reg = reg_classes_by_fn[b.callee].get(b.dst_param, "int")

            src_raw = _get_param_ty(c_patch, b.src_var) or _get_local_ty(c_patch, b.src_var)
            dst_raw = _get_param_ty(k_patch, b.dst_param)
            src_st = node_to_st.get(_var_node(b.caller, b.src_var))
            dst_st = node_to_st.get(_var_node(b.callee, b.dst_param))

            # Prefer explicit C types from Pass-1 (not AutoStruct_*) for param signatures;
            # fall back to `void*` or named stitched structs when upgrading width-only scalars.
            src_eff = src_raw
            if src_st and not _is_generic_name(src_st):
                src_eff = f"{src_st}*"
            elif (
                not src_eff
                or _is_weak_scalar_or_generic_ptr(src_eff, "ptr" if "*" in src_eff else "data")
            ) and src_st:
                src_eff = "void*"

            dst_eff = dst_raw
            if dst_st and not _is_generic_name(dst_st):
                dst_eff = f"{dst_st}*"
            elif (
                not dst_eff
                or _is_weak_scalar_or_generic_ptr(dst_eff, "ptr" if "*" in dst_eff else "data")
            ) and dst_st:
                dst_eff = "void*"

            if dst_eff and _can_upgrade_var_ty(src_raw, dst_eff, c_reg, k_reg):
                if _set_var_ty(c_fn, c_patch, b.src_var, dst_eff):
                    modified_addrs.add(b.caller)
                    changed = True
                    total_params += 1
            elif (
                src_eff
                and _can_upgrade_var_ty(dst_raw, src_eff, k_reg, c_reg)
                and _set_param_ty(k_patch, b.dst_param, src_eff)
            ):
                modified_addrs.add(b.callee)
                changed = True
                total_params += 1

        for edge in facts.return_var_edges:
            if not _eligible(edge.caller) or not _eligible(edge.callee):
                continue
            c_fn = fn_by_addr.get(edge.caller)
            if c_fn is None:
                continue
            c_patch = working_results[edge.caller].patch
            k_patch = working_results[edge.callee].patch
            cur_ret = k_patch.sig.ret.strip()
            dst_var_ty = _get_local_ty(c_patch, edge.dst_var) or _get_param_ty(
                c_patch, edge.dst_var
            )
            dst_reg = reg_classes_by_fn[edge.caller].get(edge.dst_var, "int")
            dst_st = node_to_st.get(_var_node(edge.caller, edge.dst_var))
            cand_ret = f"{dst_st}*" if (dst_st and not _is_generic_name(dst_st)) else (
                "void*" if dst_st else None
            )
            ret_kind = "ptr" if "*" in cur_ret else "data"
            if (
                cand_ret
                and _is_weak_scalar_or_generic_ptr(cur_ret, ret_kind)
                and _type_rank(cand_ret, "ptr") > _type_rank(cur_ret, ret_kind)
            ):
                k_patch.sig.ret = cand_ret
                modified_addrs.add(edge.callee)
                changed = True
                total_rets += 1
            elif _can_upgrade_var_ty(dst_var_ty, cur_ret, dst_reg, "int") and _set_var_ty(
                c_fn, c_patch, edge.dst_var, cur_ret
            ):
                modified_addrs.add(edge.caller)
                changed = True

        # Validate every touched function; revert any single failure to keep 100% clean apply.
        for addr in modified_addrs:
            fn = fn_by_addr.get(addr)
            if fn is None:
                continue
            cand_patch = working_results[addr].patch
            if validate_patch(fn, cand_patch) or _validate_patch_c_syntax(cand_patch):
                working_results[addr].patch = pass1_patches[addr].model_copy(deep=True)
                propagated_by_addr.pop(addr, None)

        if not changed:
            break

        cur_plan = stitch_binary(
            functions=functions,
            results=working_results,
            arch=arch,
            abi=abi,
            bitness=bitness,
            confidence_threshold=confidence_threshold,
            extra_bindings=facts.extra_bindings,
            extra_ptr_links=promoted_ptr_links,
        )

    # Finalize updated results_by_addr metadata (`raw_json` & `propagated_fields`).
    for addr, res in working_results.items():
        if addr in propagated_by_addr:
            res.propagated_fields = sorted(propagated_by_addr[addr])
        if res.patch != pass1_patches[addr]:
            res.raw_json = res.patch.model_dump_json()

    cur_plan.diagnostics["pass2_rounds"] = rounds_run
    cur_plan.diagnostics["pass2_promoted_ptrs"] = total_ptrs
    cur_plan.diagnostics["pass2_promoted_vtbls"] = total_vtbls
    cur_plan.diagnostics["pass2_promoted_scalars"] = total_scalars
    cur_plan.diagnostics["pass2_promoted_params"] = total_params
    cur_plan.diagnostics["pass2_promoted_rets"] = total_rets
    return cur_plan, working_results
