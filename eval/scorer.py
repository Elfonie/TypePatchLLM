"""Ground-truth evaluation scorer comparing TypePatch predictions against Rust DWARF/PDB oracle."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any

from serving.client import InferenceResult
from serving.schema import (
    BinaryPatchPlan,
    FunctionInput,
    StructField,
    TypePatchOutput,
    parse_hex_offset,
)

VALID_MULTIWORD_C_TYPES = {
    "signed char",
    "unsigned char",
    "short int",
    "signed short",
    "unsigned short",
    "signed int",
    "unsigned int",
    "long int",
    "signed long",
    "unsigned long",
    "long long",
    "signed long long",
    "unsigned long long",
    "long double",
}

SYNTAX_BAD_RE = re.compile(r"[\n\r{};]|^\s*\([^)]+\)\s*\w+")
GHIDRA_PARAM_SIG_RE = re.compile(r"^[^(]*\(([^)]*)\)")


def is_valid_c_type_syntax(ty: str) -> bool:
    """Reject empty or malformed C type strings (such as `(long) long`)."""
    s = re.sub(r"\s+", " ", ty.strip())
    if not s or len(s) > 64:
        return False
    if SYNTAX_BAD_RE.search(s):
        return False
    if ("(" in s or ")" in s) and s.count("(") != s.count(")"):
        return False
    base = s
    changed = True
    while changed:
        changed = False
        stripped = base.rstrip("*& ").strip()
        if stripped != base:
            base = stripped
            changed = True
        for suffix in (" const", " volatile", " restrict"):
            if base.endswith(suffix):
                base = base[: -len(suffix)].strip()
                changed = True
        for qual in ("const ", "volatile ", "restrict ", "struct ", "class ", "union ", "enum "):
            if base.startswith(qual):
                base = base[len(qual) :].strip()
                changed = True
    if not base:
        return False
    return not (" " in base and base.lower() not in VALID_MULTIWORD_C_TYPES)


def canonicalize_c_type(ty: str, abi: str = "sysv", bitness: int = 64) -> str:
    """Normalize C/Ghidra type spellings into canonical stdint/C types."""
    s = re.sub(r"\s+", " ", ty.strip())
    if not s:
        return ""

    # Strip pointer stars and surrounding cv-qualifiers in a loop (handles `int * const`).
    ptr_depth = 0
    changed = True
    while changed:
        changed = False
        for suffix in (" const", " volatile", " restrict"):
            if s.endswith(suffix):
                s = s[: -len(suffix)].strip()
                changed = True
        while s.endswith("*"):
            ptr_depth += 1
            s = s[:-1].strip()
            changed = True
        for prefix in ("const ", "volatile ", "restrict ", "struct ", "class ", "union ", "enum "):
            if s.startswith(prefix):
                s = s[len(prefix) :].strip()
                changed = True

    low = s.lower()
    is_64_sysv_long = bitness == 64 and "msvc" not in abi.lower()

    mapping: dict[str, str] = {
        "void": "void",
        "f32": "float",
        "float": "float",
        "f64": "double",
        "double": "double",
        "bool": "bool",
        "_bool": "bool",
        "char": "char",
        "signed char": "int8_t",
        "i8": "int8_t",
        "int8_t": "int8_t",
        "sbyte": "int8_t",
        "u8": "uint8_t",
        "uint8_t": "uint8_t",
        "byte": "uint8_t",
        "undefined1": "uint8_t",
        "unsigned char": "uint8_t",
        "i16": "int16_t",
        "int16_t": "int16_t",
        "short": "int16_t",
        "short int": "int16_t",
        "signed short": "int16_t",
        "u16": "uint16_t",
        "uint16_t": "uint16_t",
        "ushort": "uint16_t",
        "undefined2": "uint16_t",
        "unsigned short": "uint16_t",
        "i32": "int32_t",
        "int32_t": "int32_t",
        "int": "int32_t",
        "signed int": "int32_t",
        "u32": "uint32_t",
        "uint32_t": "uint32_t",
        "uint": "uint32_t",
        "undefined4": "uint32_t",
        "unsigned int": "uint32_t",
        "long": "int64_t" if is_64_sysv_long else "int32_t",
        "long int": "int64_t" if is_64_sysv_long else "int32_t",
        "signed long": "int64_t" if is_64_sysv_long else "int32_t",
        "ulong": "uint64_t" if is_64_sysv_long else "uint32_t",
        "unsigned long": "uint64_t" if is_64_sysv_long else "uint32_t",
        "i64": "int64_t",
        "int64_t": "int64_t",
        "longlong": "int64_t",
        "long long": "int64_t",
        "signed long long": "int64_t",
        "u64": "uint64_t",
        "uint64_t": "uint64_t",
        "ulonglong": "uint64_t",
        "unsigned long long": "uint64_t",
        "undefined8": "uint64_t",
        "size_t": "uint64_t" if bitness == 64 else "uint32_t",
        "ssize_t": "int64_t" if bitness == 64 else "int32_t",
        "code": "void",
        "undefined": "uint8_t",
    }

    norm = mapping.get(low, s)
    if ptr_depth > 0:
        return f"{norm}{'*' * ptr_depth}"
    return norm


def _strip_ns_from_type(ty: str) -> str:
    ptr_depth = 0
    s = ty.strip()
    while s.endswith("*"):
        ptr_depth += 1
        s = s[:-1].strip()
    # Split on the last top-level `::` outside `<...>` template arguments.
    angle_depth = 0
    split_pos = -1
    i = 0
    while i < len(s) - 1:
        ch = s[i]
        if ch == "<":
            angle_depth += 1
        elif ch == ">" and angle_depth > 0:
            angle_depth -= 1
        elif angle_depth == 0 and s[i : i + 2] == "::":
            split_pos = i
            i += 2
            continue
        i += 1
    if split_pos >= 0:
        s = s[split_pos + 2 :]
    return f"{s}{'*' * ptr_depth}"


_GENERIC_PTR_TYPES = frozenset({"void*", "void**", "unknown*"})
_BYTE_PTR_TYPES = frozenset({"char*", "uint8_t*", "int8_t*"})
_PRIMITIVE_C_SCALARS = frozenset(
    {
        "char",
        "bool",
        "int8_t",
        "uint8_t",
        "int16_t",
        "uint16_t",
        "int32_t",
        "uint32_t",
        "int64_t",
        "uint64_t",
        "float",
        "double",
    }
)
_WIDTH_INT_TYPES: dict[int, frozenset[str]] = {
    1: frozenset({"int8_t", "uint8_t", "char", "bool"}),
    2: frozenset({"int16_t", "uint16_t"}),
    4: frozenset({"int32_t", "uint32_t"}),
    8: frozenset({"int64_t", "uint64_t"}),
}
_AUTO_STRUCT_PTR_RE = re.compile(r"^AutoStruct_[0-9A-Fa-fx_]+\*+$")


def types_equivalent(pred_ty: str, gt_ty: str, abi: str = "sysv", bitness: int = 64) -> bool:
    """Compare predicted and ground-truth C types after ABI normalization."""
    p = canonicalize_c_type(pred_ty, abi=abi, bitness=bitness)
    g = canonicalize_c_type(gt_ty, abi=abi, bitness=bitness)
    if p == g:
        return True
    return _strip_ns_from_type(p) == _strip_ns_from_type(g)


def is_field_structurally_correct(
    pred_kind: str,
    pred_ty: str,
    gt_kind: str,
    gt_ty: str,
    abi: str = "sysv",
    bitness: int = 64,
    sz: int | None = None,
) -> bool:
    """Grade stripped-binary fields without penalizing anonymous pointers or enums."""
    if pred_kind != gt_kind:
        return False
    if gt_kind == "vtbl":
        return True
    if types_equivalent(pred_ty, gt_ty, abi=abi, bitness=bitness):
        return True

    p_canon = _strip_ns_from_type(canonicalize_c_type(pred_ty, abi=abi, bitness=bitness))
    g_canon = _strip_ns_from_type(canonicalize_c_type(gt_ty, abi=abi, bitness=bitness))
    if gt_kind == "ptr":
        p_low = p_canon.lower()
        g_low = g_canon.lower()
        if p_low in _GENERIC_PTR_TYPES or _AUTO_STRUCT_PTR_RE.match(p_canon):
            return "*" in g_canon
        return bool(p_low in _BYTE_PTR_TYPES and g_low in _BYTE_PTR_TYPES)

    if gt_kind == "data":
        g_low = g_canon.lower()
        if g_low in _PRIMITIVE_C_SCALARS or any(w in g_low for w in ("vec", "mat", "color")):
            return False
        if "::" in gt_ty or any(
            k in g_low for k in ("_t", "enum", "status", "flag", "mode", "type", "enc", "kind")
        ):
            eff_sz = sz if sz in _WIDTH_INT_TYPES else (4 if p_canon in _WIDTH_INT_TYPES[4] else 8)
            return p_canon in _WIDTH_INT_TYPES.get(eff_sz, frozenset())
    return False


def _infer_ghidra_param_reg_classes(fn: FunctionInput) -> dict[str, str]:
    """Classify Ghidra fn.params into 'float' vs 'int' using fn.code / raw_signature."""
    classes = {p: "int" for p in fn.params}
    sig_src = fn.raw_signature.strip() or (
        fn.code.strip().splitlines()[0] if fn.code.strip() else ""
    )
    m = GHIDRA_PARAM_SIG_RE.search(sig_src)
    if not m:
        return classes
    raw_args = [a.strip() for a in m.group(1).split(",") if a.strip() and a.strip() != "void"]
    for idx, arg in enumerate(raw_args):
        if idx >= len(fn.params):
            break
        low = arg.lower()
        if ("float" in low or "double" in low or "f32" in low or "f64" in low) and "*" not in low:
            classes[fn.params[idx]] = "float"
    return classes


def _score_base_against_struct(
    accesses: list[Any],
    gt_struct: dict[str, Any],
) -> tuple[float, int]:
    """Return (match_score, in_bounds_count) for observed accesses against a GT struct."""
    size = int(gt_struct.get("size") or 0)
    flat_fields = gt_struct.get("flat_fields") or gt_struct.get("fields") or []
    direct_fields = gt_struct.get("fields") or []

    flat_exact: set[tuple[int, int]] = set()
    flat_by_off: dict[int, list[int]] = defaultdict(list)
    for fld in flat_fields:
        off = int(fld["offset"])
        sz = int(fld["sz"])
        flat_exact.add((off, sz))
        flat_by_off[off].append(sz)
    for fld in direct_fields:
        off = int(fld["offset"])
        sz = int(fld["sz"])
        flat_exact.add((off, sz))
        flat_by_off[off].append(sz)

    score = 0.0
    in_bounds = 0
    for acc in accesses:
        off = int(acc.offset)
        sz = int(acc.size)
        if off < 0 or (size > 0 and off >= size):
            score -= 5.0
            continue
        in_bounds += 1
        if (off, sz) in flat_exact:
            score += 3.0
        elif off in flat_by_off:
            score += 2.0
        else:
            # Check if access lands inside an array or field interval.
            hit_interval = any(
                int(f["offset"])
                <= off
                < int(f["offset"]) + int(f["sz"]) * max(1, int(f.get("arr", 1)))
                for f in flat_fields
            )
            score += 1.2 if hit_interval else 0.5
    return score, in_bounds


def match_bases_to_gt(
    fn: FunctionInput,
    gt_fn: dict[str, Any],
    gt_structs: dict[str, dict[str, Any]],
) -> dict[str, tuple[dict[str, Any], dict[str, Any]]]:
    """Deterministically match Ghidra accessed parameter bases to GT pointer params/structs.

    Model-independent: relies strictly on static access offsets and ABI register classes.
    Returns {ghidra_base: (gt_param, gt_struct)}.
    """
    accesses_by_base: dict[str, list[Any]] = defaultdict(list)
    for acc in fn.accesses:
        accesses_by_base[acc.base].append(acc)

    reg_classes = _infer_ghidra_param_reg_classes(fn)
    param_bases = [
        b for b in fn.params if b in accesses_by_base and reg_classes.get(b, "int") == "int"
    ]
    if not param_bases:
        return {}

    gt_ptr_params = [
        gp
        for gp in (gt_fn.get("params") or [])
        if gp.get("points_to_struct") and gp["points_to_struct"] in gt_structs
    ]
    if not gt_ptr_params:
        return {}

    # Relative order within the int register bank for weak tie-breaking.
    int_ghidra_order = [p for p in fn.params if reg_classes.get(p, "int") == "int"]
    int_gt_order = [gp for gp in (gt_fn.get("params") or []) if gp.get("reg_class", "int") == "int"]
    ghidra_rank = {p: i for i, p in enumerate(int_ghidra_order)}
    gt_rank = {int(gp["index"]): i for i, gp in enumerate(int_gt_order)}

    # Build compatibility score matrix.
    pair_score: dict[tuple[str, int], float] = {}
    for b in param_bases:
        accs = accesses_by_base[b]
        for j, gp in enumerate(gt_ptr_params):
            st = gt_structs[gp["points_to_struct"]]
            sc, in_b = _score_base_against_struct(accs, st)
            if in_b > 0:
                if ghidra_rank.get(b, -1) == gt_rank.get(int(gp["index"]), -2):
                    sc += 0.25
                pair_score[(b, j)] = sc

    # Exact assignment over small candidate set (usually 1..3 params).
    bases = param_bases[:6]
    cand_indices = list(range(len(gt_ptr_params)))[:6]
    best_total = -1e9
    best_assign: dict[str, int] = {}

    def dfs(pos: int, used: set[int], cur_assign: dict[str, int], cur_score: float) -> None:
        nonlocal best_total, best_assign
        if pos == len(bases):
            if cur_score > best_total:
                best_total = cur_score
                best_assign = dict(cur_assign)
            return
        b = bases[pos]
        # Option 1: match b to an unused GT pointer param.
        for j in cand_indices:
            if j in used or (b, j) not in pair_score:
                continue
            used.add(j)
            cur_assign[b] = j
            dfs(pos + 1, used, cur_assign, cur_score + pair_score[(b, j)])
            del cur_assign[b]
            used.remove(j)
        # Option 2: leave b unmatched.
        dfs(pos + 1, used, cur_assign, cur_score)

    dfs(0, set(), {}, 0.0)
    return {
        b: (gt_ptr_params[j], gt_structs[gt_ptr_params[j]["points_to_struct"]])
        for b, j in best_assign.items()
    }


def align_params_to_gt(
    fn: FunctionInput,
    gt_fn: dict[str, Any],
    base_matches: dict[str, tuple[dict[str, Any], dict[str, Any]]],
) -> list[tuple[str, dict[str, Any]]]:
    """Deterministically pair Ghidra params with GT params respecting SysV int/float banks."""
    reg_classes = _infer_ghidra_param_reg_classes(fn)
    gt_params = list(gt_fn.get("params") or [])

    pairs: list[tuple[str, dict[str, Any]]] = []
    used_ghidra: set[str] = set()
    used_gt: set[int] = set()

    # Anchors from matched struct-pointer bases.
    for b, (gp, _) in base_matches.items():
        if b in fn.params:
            pairs.append((b, gp))
            used_ghidra.add(b)
            used_gt.add(int(gp["index"]))

    for bank in ("float", "int"):
        g_rem = [p for p in fn.params if p not in used_ghidra and reg_classes.get(p, "int") == bank]
        gt_rem = [
            gp
            for gp in gt_params
            if int(gp["index"]) not in used_gt and gp.get("reg_class", "int") == bank
        ]
        for gp_id, gt_p in zip(g_rem, gt_rem, strict=False):
            pairs.append((gp_id, gt_p))
            used_ghidra.add(gp_id)
            used_gt.add(int(gt_p["index"]))

    return pairs


def _compute_ece_10bin(confidences: list[float], accuracies: list[float]) -> tuple[float, float]:
    """Return (10-bin ECE, Brier score) over per-function confidences and accuracies."""
    n = len(confidences)
    if n == 0:
        return 0.0, 0.0
    brier = sum((c - a) ** 2 for c, a in zip(confidences, accuracies, strict=True)) / n
    ece = 0.0
    for b in range(10):
        lo = b * 0.1
        hi = (b + 1) * 0.1
        idxs = [
            i for i, c in enumerate(confidences) if (c >= lo and (c < hi or (b == 9 and c <= 1.0)))
        ]
        if not idxs:
            continue
        avg_conf = sum(confidences[i] for i in idxs) / len(idxs)
        avg_acc = sum(accuracies[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_acc - avg_conf)
    return ece, brier


def _gt_field_lookup(gt_struct: dict[str, Any]) -> dict[tuple[int, int], dict[str, Any]]:
    """Map (offset, sz) -> GT field dict, preferring direct fields then flat leaf fields."""
    lookup: dict[tuple[int, int], dict[str, Any]] = {}
    for fld in gt_struct.get("flat_fields") or []:
        lookup[(int(fld["offset"]), int(fld["sz"]))] = fld
    for fld in gt_struct.get("fields") or []:
        key = (int(fld["offset"]), int(fld["sz"]))
        lookup.setdefault(key, fld)
    return lookup


def _gt_field_by_offset(gt_struct: dict[str, Any]) -> dict[int, list[dict[str, Any]]]:
    by_off: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for fld in gt_struct.get("flat_fields") or []:
        by_off[int(fld["offset"])].append(fld)
    for fld in gt_struct.get("fields") or []:
        off = int(fld["offset"])
        if fld not in by_off[off]:
            by_off[off].append(fld)
    return by_off


def compute_selective_prediction_metrics(
    confidences: list[float],
    accuracies: list[float],
    coverages: tuple[float, ...] = (0.5, 0.7, 0.8, 0.9),
) -> dict[str, float]:
    """Compute AURC, Excess-AURC (E-AURC), and Precision@Coverage from confidences & accuracies."""
    n = len(confidences)
    if n == 0 or n != len(accuracies):
        out: dict[str, float] = {"aurc": 0.0, "e_aurc": 0.0}
        for cov in coverages:
            out[f"prec_at_{int(round(cov * 100))}"] = 0.0
        return out

    order = sorted(range(n), key=lambda i: -confidences[i])
    oracle_accs = sorted(accuracies, reverse=True)

    cum_acc = 0.0
    oracle_cum = 0.0
    risk_sum = 0.0
    oracle_risk_sum = 0.0
    for k in range(1, n + 1):
        cum_acc += float(accuracies[order[k - 1]])
        oracle_cum += float(oracle_accs[k - 1])
        risk_sum += 1.0 - (cum_acc / k)
        oracle_risk_sum += 1.0 - (oracle_cum / k)

    aurc = risk_sum / n
    oracle_aurc = oracle_risk_sum / n
    e_aurc = max(0.0, aurc - oracle_aurc)

    out = {"aurc": round(aurc, 4), "e_aurc": round(e_aurc, 4)}
    for cov in coverages:
        k = max(1, min(n, math.ceil(cov * n)))
        prec = sum(float(accuracies[order[j]]) for j in range(k)) / k
        out[f"prec_at_{int(round(cov * 100))}"] = round(prec, 4)
    return out


def _effective_confidence(res: InferenceResult | None) -> float:
    if res is None or res.validation_errors:
        return 0.0
    if res.free_choice_mean_logprob is not None:
        return min(1.0, max(0.0, math.exp(max(res.free_choice_mean_logprob, -10.0))))
    if res.mean_logprob is not None:
        return min(1.0, max(0.0, math.exp(max(res.mean_logprob, -10.0))))
    return 1.0


def _fn_has_semantic_clues(fn: FunctionInput) -> bool:
    if fn.graph.strings:
        return True
    for c in fn.graph.callees:
        low = c.lower()
        if not low.startswith("fun_") and not low.startswith("sub_") and not low.startswith("__"):
            return True
    return False


def _validate_patch_c_syntax(patch: TypePatchOutput) -> list[str]:
    errs: list[str] = []
    if not is_valid_c_type_syntax(patch.sig.ret):
        errs.append(f"Invalid C syntax in sig.ret: {patch.sig.ret!r}")
    for p in patch.sig.params:
        if not is_valid_c_type_syntax(p.ty):
            errs.append(f"Invalid C syntax in sig.params[{p.id}]: {p.ty!r}")
    for loc in patch.locals:
        if not is_valid_c_type_syntax(loc.ty):
            errs.append(f"Invalid C syntax in locals[{loc.id}]: {loc.ty!r}")
    for sp in patch.structs:
        for fld in sp.fields:
            if not is_valid_c_type_syntax(fld.ty):
                errs.append(f"Invalid C syntax in struct {sp.base}+{fld.off}: {fld.ty!r}")
    return errs


def score_benchmark_split(
    functions: list[FunctionInput],
    results_by_addr: dict[str, InferenceResult],
    gt_payload: dict[str, Any],
    plan: BinaryPatchPlan | None = None,
    rva_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Score per-function predictions & stitched structs against ground-truth DWARF/PDB oracle."""
    abi = str(gt_payload.get("abi") or (functions[0].abi if functions else "sysv"))
    bitness = int(gt_payload.get("bitness") or (functions[0].bitness if functions else 64))
    ptr_bytes = bitness // 8

    rva_map_low = {str(k).lower(): str(v) for k, v in (rva_map or {}).items()}
    gt_structs: dict[str, dict[str, Any]] = dict(gt_payload.get("structs") or {})
    gt_fns_by_rva: dict[str, dict[str, Any]] = {
        str(gf["rva"]).lower(): gf for gf in (gt_payload.get("functions") or [])
    }

    total_fns = len(functions)
    clean_apply_count = 0

    # Offset / field metrics
    tp_off = fp_off = fn_off = 0
    kind_all_correct = kind_all_total = 0
    kind_ptr_sz_correct = kind_ptr_sz_total = 0
    ptr_tp = ptr_fp = ptr_fn = 0
    vtbl_tp = vtbl_total = 0
    field_type_correct = field_type_total = 0
    scalar_type_correct = scalar_type_total = 0

    # Signature metrics
    sig_ret_ok = sig_cc_ok = sig_this_ok = sig_exact_ok = sig_total = 0
    sig_param_ok = sig_param_total = 0

    # Calibration & abstention
    fn_confs: list[float] = []
    fn_strict_acc: list[float] = []
    fn_soft_acc: list[float] = []
    clue_free_total = clue_free_abstain = 0
    with_clues_total = with_clues_abstain = 0

    # Stitched coverage & whole-binary stitcher merge P/R/F1
    stitched_gt_total = 0
    stitched_gt_hit = 0
    stitched_by_name_or_fields = list(plan.structs) if plan else []
    gt_struct_by_tag: dict[str, str] = {}

    aligned_count = 0
    latencies: list[float] = []
    per_fn_details: list[dict[str, Any]] = []
    per_field_details: list[dict[str, Any]] = []

    from data_factory.synthesize_sft import compute_field_observability

    for fn in functions:
        res = results_by_addr.get(fn.addr)
        if res is not None:
            latencies.append(res.latency_s)
        patch = res.patch if res is not None else None

        syntax_errs = _validate_patch_c_syntax(patch) if patch is not None else ["Missing patch"]
        val_errs = list(res.validation_errors) if res is not None else ["Missing result"]
        is_clean = len(val_errs) == 0 and len(syntax_errs) == 0
        if is_clean:
            clean_apply_count += 1

        # Abstention rate tracking.
        if patch is not None:
            fn_name_pred = next((ne.name for ne in patch.names if ne.id == "fn"), "unknown")
            abstained = fn_name_pred.lower() in {"unknown", ""} or fn_name_pred.startswith("fn_")
            if _fn_has_semantic_clues(fn):
                with_clues_total += 1
                if abstained:
                    with_clues_abstain += 1
            else:
                clue_free_total += 1
                if abstained:
                    clue_free_abstain += 1

        # Resolve ground-truth function by RVA (case-insensitive).
        target_rva = rva_map_low.get(fn.addr.lower()) or fn.addr
        gt_fn = gt_fns_by_rva.get(target_rva.lower())
        if gt_fn is None or patch is None:
            continue

        aligned_count += 1
        base_matches = match_bases_to_gt(fn, gt_fn, gt_structs)

        # Signature scoring.
        sig_total += 1
        ret_ok = types_equivalent(patch.sig.ret, str(gt_fn["ret"]), abi=abi, bitness=bitness)
        expected_cc = str(gt_fn["cc"])
        cc_ok = patch.sig.cc == expected_cc
        this_ok = patch.sig.has_this == bool(gt_fn["has_this"])
        if ret_ok:
            sig_ret_ok += 1
        if cc_ok:
            sig_cc_ok += 1
        if this_ok:
            sig_this_ok += 1

        param_pairs = align_params_to_gt(fn, gt_fn, base_matches)
        pred_param_map = {p.id: p.ty for p in patch.sig.params}
        all_params_ok = True
        for gp_id, gt_p in param_pairs:
            sig_param_total += 1
            pred_pty = pred_param_map.get(gp_id, "")
            gt_pty = str(gt_p["ty"])
            if types_equivalent(pred_pty, gt_pty, abi=abi, bitness=bitness):
                sig_param_ok += 1
            else:
                all_params_ok = False
        if ret_ok and cc_ok and this_ok and all_params_ok:
            sig_exact_ok += 1

        # Field / offset / kind / type scoring on matched bases.
        obs_map = compute_field_observability(fn)
        base_acc_counts: dict[str, int] = defaultdict(int)
        for acc in fn.accesses:
            base_acc_counts[acc.base] += 1
        pred_structs_by_base = {sp.base: sp for sp in patch.structs}
        fn_field_hits = 0
        fn_field_total = 0

        for base_id, (_, gt_st) in base_matches.items():
            raw_gt_name = str(gt_st.get("name") or "").strip()
            for pfx in ("struct ", "class ", "union "):
                if raw_gt_name.startswith(pfx):
                    raw_gt_name = raw_gt_name[len(pfx) :].strip()
            if raw_gt_name:
                gt_struct_by_tag[f"{fn.addr}:{base_id}"] = raw_gt_name
            obs_accs = [a for a in fn.accesses if a.base == base_id]
            exact_lookup = _gt_field_lookup(gt_st)
            by_off_lookup = _gt_field_by_offset(gt_st)

            # GT targets for offsets actually observed in this function.
            gt_expected: dict[tuple[int, int], dict[str, Any]] = {}
            for acc in obs_accs:
                key = (acc.offset, acc.size)
                if key in exact_lookup:
                    gt_expected[key] = exact_lookup[key]
                elif acc.offset in by_off_lookup:
                    # Pick closest matching field at same offset.
                    gt_expected[(acc.offset, acc.size)] = by_off_lookup[acc.offset][0]

            sp = pred_structs_by_base.get(base_id)
            pred_by_key: dict[tuple[int, int], StructField] = {}
            if sp is not None:
                for fld in sp.fields:
                    off_i = parse_hex_offset(fld.off)
                    if off_i is not None:
                        pred_by_key[(off_i, fld.sz)] = fld

            gt_keys = set(gt_expected.keys())
            pred_keys = set(pred_by_key.keys())

            tp_off += len(gt_keys & pred_keys)
            fp_off += len(pred_keys - gt_keys)
            fn_off += len(gt_keys - pred_keys)

            for key, gt_fld in gt_expected.items():
                fn_field_total += 1
                gt_kind = str(gt_fld["kind"])
                if gt_kind == "struct":
                    gt_kind = "data"
                if gt_kind == "vtbl":
                    vtbl_total += 1

                pf = pred_by_key.get(key)
                obs_flags = obs_map.get(
                    (base_id, key[0]),
                    {
                        "has_deref_chain": False,
                        "has_vtable_call": False,
                        "has_float_op": False,
                        "has_string_or_api_clue": False,
                    },
                )
                fconf = (
                    res.field_confidences.get(f"{base_id}:0x{key[0]:x}")
                    if res is not None
                    else None
                )
                if fconf is not None:
                    f_mlp = fconf.mean_logprob
                    f_mg = fconf.min_top1_top2_margin
                elif res is not None and res.free_choice_mean_logprob is not None:
                    f_mlp = res.free_choice_mean_logprob
                    f_mg = float(res.free_choice_min_margin or 0.0)
                elif res is not None and res.mean_logprob is not None:
                    f_mlp = res.mean_logprob
                    f_mg = 0.0
                else:
                    f_mlp = -2.0
                    f_mg = 0.0
                align_mod = max(1, min(key[1], max(1, ptr_bytes)))
                is_aligned_off = (key[0] % align_mod) == 0

                if pf is None:
                    if gt_kind == "ptr":
                        ptr_fn += 1
                    per_field_details.append(
                        {
                            "addr": fn.addr,
                            "base": base_id,
                            "off": f"0x{key[0]:x}",
                            "sz": key[1],
                            "pred_kind": "missing",
                            "pred_ty": "",
                            "gt_kind": gt_kind,
                            "gt_ty": str(gt_fld["ty"]),
                            "correct": 0,
                            "field_mean_logprob": f_mlp,
                            "field_min_margin": f_mg,
                            "has_deref_chain": obs_flags["has_deref_chain"],
                            "has_vtable_call": obs_flags["has_vtable_call"],
                            "has_float_op": obs_flags["has_float_op"],
                            "has_string_or_api_clue": obs_flags["has_string_or_api_clue"],
                            "aligned_offset": is_aligned_off,
                            "base_access_count": base_acc_counts.get(base_id, 0),
                            "has_interproc_support": False,
                        }
                    )
                    continue

                kind_all_total += 1
                if pf.kind == gt_kind:
                    kind_all_correct += 1
                    fn_field_hits += 1
                if key[1] == ptr_bytes:
                    kind_ptr_sz_total += 1
                    if pf.kind == gt_kind:
                        kind_ptr_sz_correct += 1

                if gt_kind == "vtbl" and pf.kind == "vtbl":
                    vtbl_tp += 1

                if pf.kind == "ptr" and gt_kind == "ptr":
                    ptr_tp += 1
                elif pf.kind == "ptr" and gt_kind != "ptr":
                    ptr_fp += 1
                elif pf.kind != "ptr" and gt_kind == "ptr":
                    ptr_fn += 1

                field_type_total += 1
                gt_ty = str(gt_fld["ty"])
                ty_eq = types_equivalent(pf.ty, gt_ty, abi=abi, bitness=bitness)
                if ty_eq:
                    field_type_correct += 1
                if gt_kind == "data":
                    scalar_type_total += 1
                    if ty_eq:
                        scalar_type_correct += 1

                struct_ok = is_field_structurally_correct(
                    pf.kind, pf.ty, gt_kind, gt_ty, abi=abi, bitness=bitness, sz=key[1]
                )
                per_field_details.append(
                    {
                        "addr": fn.addr,
                        "base": base_id,
                        "off": pf.off,
                        "sz": key[1],
                        "pred_kind": pf.kind,
                        "pred_ty": pf.ty,
                        "gt_kind": gt_kind,
                        "gt_ty": gt_ty,
                        "correct": 1 if struct_ok else 0,
                        "exact_type_ok": 1 if (pf.kind == gt_kind and ty_eq) else 0,
                        "field_mean_logprob": f_mlp,
                        "field_min_margin": f_mg,
                        "has_deref_chain": obs_flags["has_deref_chain"],
                        "has_vtable_call": obs_flags["has_vtable_call"],
                        "has_float_op": obs_flags["has_float_op"],
                        "has_string_or_api_clue": obs_flags["has_string_or_api_clue"],
                        "aligned_offset": is_aligned_off,
                        "base_access_count": base_acc_counts.get(base_id, 0),
                        "has_interproc_support": (
                            f"{base_id}:0x{key[0]:x}"
                            in (res.propagated_fields if res is not None else ())
                        ),
                    }
                )

            # Check stitched global struct coverage if plan provided.
            if stitched_by_name_or_fields and gt_expected:
                stitched_gt_total += len(gt_expected)
                # Find global stitched struct that references this (fn.addr, base_id).
                tag = f"{fn.addr}:{base_id}"
                matched_stitched = [
                    st for st in stitched_by_name_or_fields if tag in st.source_bases
                ]
                if matched_stitched:
                    st_offs = {
                        (parse_hex_offset(sf.off), sf.sz)
                        for st in matched_stitched
                        for sf in st.fields
                    }
                    stitched_gt_hit += len(gt_keys & st_offs)

        conf = _effective_confidence(res) if is_clean else 0.0
        fn_confs.append(conf)
        soft_score = (
            (fn_field_hits / fn_field_total)
            if fn_field_total > 0
            else (1.0 if (ret_ok and this_ok) else 0.0)
        )
        strict_ok = (
            1.0 if (is_clean and ret_ok and this_ok and fn_field_hits == fn_field_total) else 0.0
        )
        fn_soft_acc.append(soft_score)
        fn_strict_acc.append(strict_ok)

        per_fn_details.append(
            {
                "addr": fn.addr,
                "rva": target_rva,
                "gt_name": gt_fn["demangled_name"],
                "clean": is_clean,
                "syntax_errs": syntax_errs,
                "ret_ok": ret_ok,
                "this_ok": this_ok,
                "field_hits": fn_field_hits,
                "field_total": fn_field_total,
                "confidence": round(conf, 4),
            }
        )

    def _div(num: int, den: int) -> float:
        return round(num / den, 4) if den > 0 else 0.0

    # Whole-binary stitcher pairwise co-clustering precision/recall/F1.
    merge_tp = merge_fp = merge_fn = 0
    if stitched_by_name_or_fields and gt_struct_by_tag:
        pred_cluster_by_tag: dict[str, int] = {}
        for c_idx, st in enumerate(stitched_by_name_or_fields):
            for tag in st.source_bases:
                pred_cluster_by_tag.setdefault(tag, c_idx)

        gt_counts: dict[str, int] = defaultdict(int)
        pred_counts: dict[int, int] = defaultdict(int)
        pair_counts: dict[tuple[str, int], int] = defaultdict(int)
        for tag, gt_name in gt_struct_by_tag.items():
            gt_counts[gt_name] += 1
            if tag in pred_cluster_by_tag:
                c_idx = pred_cluster_by_tag[tag]
                pred_counts[c_idx] += 1
                pair_counts[(gt_name, c_idx)] += 1

        total_gt_same = sum(k * (k - 1) // 2 for k in gt_counts.values())
        total_pred_same = sum(k * (k - 1) // 2 for k in pred_counts.values())
        merge_tp = sum(k * (k - 1) // 2 for k in pair_counts.values())
        merge_fp = total_pred_same - merge_tp
        merge_fn = total_gt_same - merge_tp

    merge_prec = _div(merge_tp, merge_tp + merge_fp)
    merge_rec = _div(merge_tp, merge_tp + merge_fn)
    merge_f1 = (
        round(2 * merge_prec * merge_rec / (merge_prec + merge_rec), 4)
        if (merge_prec + merge_rec) > 0
        else 0.0
    )

    off_prec = _div(tp_off, tp_off + fp_off)
    off_rec = _div(tp_off, tp_off + fn_off)
    off_f1 = (
        round(2 * off_prec * off_rec / (off_prec + off_rec), 4) if (off_prec + off_rec) > 0 else 0.0
    )

    ptr_prec = _div(ptr_tp, ptr_tp + ptr_fp)
    ptr_rec = _div(ptr_tp, ptr_tp + ptr_fn)
    ptr_f1 = (
        round(2 * ptr_prec * ptr_rec / (ptr_prec + ptr_rec), 4) if (ptr_prec + ptr_rec) > 0 else 0.0
    )

    ece_strict, brier_strict = _compute_ece_10bin(fn_confs, fn_strict_acc)
    ece_soft, brier_soft = _compute_ece_10bin(fn_confs, fn_soft_acc)
    sel_strict = compute_selective_prediction_metrics(fn_confs, fn_strict_acc)

    diag = plan.diagnostics if plan else {}
    return {
        "abi": abi,
        "bitness": bitness,
        "total_functions": total_fns,
        "aligned_functions": aligned_count,
        "clean_apply_count": clean_apply_count,
        "clean_apply_rate": _div(clean_apply_count, total_fns),
        "offset_tp": tp_off,
        "offset_fp": fp_off,
        "offset_fn": fn_off,
        "offset_precision": off_prec,
        "offset_recall": off_rec,
        "offset_f1": off_f1,
        "kind_acc_all": _div(kind_all_correct, kind_all_total),
        "kind_all_total": kind_all_total,
        "kind_acc_ptr_sized": _div(kind_ptr_sz_correct, kind_ptr_sz_total),
        "kind_ptr_sz_total": kind_ptr_sz_total,
        "ptr_precision": ptr_prec,
        "ptr_recall": ptr_rec,
        "ptr_f1": ptr_f1,
        "vtbl_recall": _div(vtbl_tp, vtbl_total),
        "vtbl_total": vtbl_total,
        "field_type_acc": _div(field_type_correct, field_type_total),
        "scalar_type_acc": _div(scalar_type_correct, scalar_type_total),
        "sig_ret_acc": _div(sig_ret_ok, sig_total),
        "sig_cc_acc": _div(sig_cc_ok, sig_total),
        "sig_has_this_acc": _div(sig_this_ok, sig_total),
        "sig_param_type_acc": _div(sig_param_ok, sig_param_total),
        "sig_exact_acc": _div(sig_exact_ok, sig_total),
        "ece_10bin": round(ece_strict, 4),
        "brier_score": round(brier_strict, 4),
        "ece_soft_10bin": round(ece_soft, 4),
        "brier_soft": round(brier_soft, 4),
        **sel_strict,
        "abstention_rate_clue_free": _div(clue_free_abstain, clue_free_total),
        "abstention_rate_with_clues": _div(with_clues_abstain, with_clues_total),
        "stitched_struct_coverage": _div(stitched_gt_hit, stitched_gt_total),
        "stitched_structs_count": len(stitched_by_name_or_fields),
        "stitch_merge_precision": merge_prec,
        "stitch_merge_recall": merge_rec,
        "stitch_merge_f1": merge_f1,
        "stitch_merge_tp": merge_tp,
        "stitch_merge_fp": merge_fp,
        "stitch_merge_fn": merge_fn,
        "avg_latency_s": round(sum(latencies) / len(latencies), 4) if latencies else 0.0,
        "throughput_fn_per_s": diag.get("throughput_fn_per_s", 0.0),
        "inference_wall_s": diag.get("inference_wall_s", 0.0),
        "per_function": per_fn_details,
        "per_field": per_field_details,
        # Raw counts for micro-averaging across splits:
        "_counts": {
            "total_functions": total_fns,
            "aligned_functions": aligned_count,
            "clean_apply_count": clean_apply_count,
            "tp_off": tp_off,
            "fp_off": fp_off,
            "fn_off": fn_off,
            "kind_all_correct": kind_all_correct,
            "kind_all_total": kind_all_total,
            "kind_ptr_sz_correct": kind_ptr_sz_correct,
            "kind_ptr_sz_total": kind_ptr_sz_total,
            "ptr_tp": ptr_tp,
            "ptr_fp": ptr_fp,
            "ptr_fn": ptr_fn,
            "vtbl_tp": vtbl_tp,
            "vtbl_total": vtbl_total,
            "field_type_correct": field_type_correct,
            "field_type_total": field_type_total,
            "scalar_type_correct": scalar_type_correct,
            "scalar_type_total": scalar_type_total,
            "sig_ret_ok": sig_ret_ok,
            "sig_cc_ok": sig_cc_ok,
            "sig_this_ok": sig_this_ok,
            "sig_exact_ok": sig_exact_ok,
            "sig_total": sig_total,
            "sig_param_ok": sig_param_ok,
            "sig_param_total": sig_param_total,
            "clue_free_abstain": clue_free_abstain,
            "clue_free_total": clue_free_total,
            "with_clues_abstain": with_clues_abstain,
            "with_clues_total": with_clues_total,
            "stitched_gt_hit": stitched_gt_hit,
            "stitched_gt_total": stitched_gt_total,
            "merge_tp": merge_tp,
            "merge_fp": merge_fp,
            "merge_fn": merge_fn,
            "rt_before_derefs": 0,
            "rt_after_derefs": 0,
            "fn_confs": fn_confs,
            "fn_strict_acc": fn_strict_acc,
            "fn_soft_acc": fn_soft_acc,
            "wall_s": float(diag.get("inference_wall_s", 0.0) or 0.0),
        },
    }


def aggregate_split_scores(split_scores: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Micro-average metrics across multiple benchmark splits."""
    c_sum: dict[str, Any] = defaultdict(float)
    all_confs: list[float] = []
    all_strict: list[float] = []
    all_soft: list[float] = []
    total_stitched = 0

    for sc in split_scores.values():
        total_stitched += int(sc.get("stitched_structs_count", 0))
        c = sc.get("_counts") or {}
        for k, v in c.items():
            if isinstance(v, list):
                if k == "fn_confs":
                    all_confs.extend(v)
                elif k == "fn_strict_acc":
                    all_strict.extend(v)
                elif k == "fn_soft_acc":
                    all_soft.extend(v)
            else:
                c_sum[k] += float(v)

    def _div(k_num: str, k_den: str) -> float:
        d = c_sum[k_den]
        return round(c_sum[k_num] / d, 4) if d > 0 else 0.0

    tp_off = int(c_sum["tp_off"])
    fp_off = int(c_sum["fp_off"])
    fn_off = int(c_sum["fn_off"])
    off_p = round(tp_off / (tp_off + fp_off), 4) if (tp_off + fp_off) > 0 else 0.0
    off_r = round(tp_off / (tp_off + fn_off), 4) if (tp_off + fn_off) > 0 else 0.0
    off_f1 = round(2 * off_p * off_r / (off_p + off_r), 4) if (off_p + off_r) > 0 else 0.0

    ptr_tp = int(c_sum["ptr_tp"])
    ptr_fp = int(c_sum["ptr_fp"])
    ptr_fn = int(c_sum["ptr_fn"])
    ptr_p = round(ptr_tp / (ptr_tp + ptr_fp), 4) if (ptr_tp + ptr_fp) > 0 else 0.0
    ptr_r = round(ptr_tp / (ptr_tp + ptr_fn), 4) if (ptr_tp + ptr_fn) > 0 else 0.0
    ptr_f1 = round(2 * ptr_p * ptr_r / (ptr_p + ptr_r), 4) if (ptr_p + ptr_r) > 0 else 0.0

    ece_strict, brier_strict = _compute_ece_10bin(all_confs, all_strict)
    ece_soft, brier_soft = _compute_ece_10bin(all_confs, all_soft)
    sel_strict = compute_selective_prediction_metrics(all_confs, all_strict)

    m_tp = int(c_sum["merge_tp"])
    m_fp = int(c_sum["merge_fp"])
    m_fn = int(c_sum["merge_fn"])
    m_p = round(m_tp / (m_tp + m_fp), 4) if (m_tp + m_fp) > 0 else 0.0
    m_r = round(m_tp / (m_tp + m_fn), 4) if (m_tp + m_fn) > 0 else 0.0
    m_f1 = round(2 * m_p * m_r / (m_p + m_r), 4) if (m_p + m_r) > 0 else 0.0

    rt_before = int(c_sum["rt_before_derefs"])
    rt_after = int(c_sum["rt_after_derefs"])
    rt_elim = round((rt_before - rt_after) / rt_before, 4) if rt_before > 0 else None

    tot_fns = int(c_sum["total_functions"])
    wall_s = c_sum["wall_s"]
    return {
        "total_functions": tot_fns,
        "aligned_functions": int(c_sum["aligned_functions"]),
        "clean_apply_rate": _div("clean_apply_count", "total_functions"),
        "offset_precision": off_p,
        "offset_recall": off_r,
        "offset_f1": off_f1,
        "kind_acc_all": _div("kind_all_correct", "kind_all_total"),
        "kind_acc_ptr_sized": _div("kind_ptr_sz_correct", "kind_ptr_sz_total"),
        "ptr_precision": ptr_p,
        "ptr_recall": ptr_r,
        "ptr_f1": ptr_f1,
        "vtbl_recall": _div("vtbl_tp", "vtbl_total"),
        "field_type_acc": _div("field_type_correct", "field_type_total"),
        "scalar_type_acc": _div("scalar_type_correct", "scalar_type_total"),
        "sig_ret_acc": _div("sig_ret_ok", "sig_total"),
        "sig_cc_acc": _div("sig_cc_ok", "sig_total"),
        "sig_has_this_acc": _div("sig_this_ok", "sig_total"),
        "sig_param_type_acc": _div("sig_param_ok", "sig_param_total"),
        "sig_exact_acc": _div("sig_exact_ok", "sig_total"),
        "ece_10bin": round(ece_strict, 4),
        "brier_score": round(brier_strict, 4),
        "ece_soft_10bin": round(ece_soft, 4),
        "brier_soft": round(brier_soft, 4),
        **sel_strict,
        "abstention_rate_clue_free": _div("clue_free_abstain", "clue_free_total"),
        "abstention_rate_with_clues": _div("with_clues_abstain", "with_clues_total"),
        "stitched_struct_coverage": _div("stitched_gt_hit", "stitched_gt_total"),
        "stitched_structs_count": total_stitched,
        "stitch_merge_precision": m_p,
        "stitch_merge_recall": m_r,
        "stitch_merge_f1": m_f1,
        "raw_deref_elimination_rate": rt_elim,
        "roundtrip_before_raw_derefs": rt_before,
        "roundtrip_after_raw_derefs": rt_after,
        "inference_wall_s": round(wall_s, 4),
        "throughput_fn_per_s": round(tot_fns / wall_s, 2) if wall_s > 0 else 0.0,
    }
