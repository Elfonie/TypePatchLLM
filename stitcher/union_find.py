"""RecStruct Stack-Driven Union-Find cross-function struct stitcher."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from serving.client import InferenceResult
from serving.schema import (
    BinaryPatchPlan,
    FunctionInput,
    FunctionPatchRecord,
    StitchedStruct,
    StructField,
    parse_hex_offset,
)

GENERIC_NAME_RE = re.compile(
    r"^(unknown|struct|anon|anonymous|object|type|data|ptr|autostruct_[0-9a-fx_]+|struct_[0-9a-fx_]+)$",
    re.IGNORECASE,
)


def _is_generic_name(name: str) -> bool:
    stripped = name.strip()
    if not stripped:
        return True
    if stripped.endswith("_Target"):
        return True
    return bool(GENERIC_NAME_RE.match(stripped))


def _sanitize_c_ident(name: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        return fallback
    if cleaned[0].isdigit():
        cleaned = f"S_{cleaned}"
    return cleaned


def _normalize_target_name(raw: str | None) -> str | None:
    if not raw:
        return None
    s = raw.strip()
    while s.endswith("*"):
        s = s[:-1].strip()
    if s.startswith("struct "):
        s = s[7:].strip()
    if not s or s.lower() in {"void", "unknown", "null", "none"}:
        return None
    return s


def _specificity_bonus(ty: str, kind: str) -> float:
    low = ty.strip().lower()
    bonus = 0.0
    if kind == "vtbl":
        bonus += 3.0
    elif kind == "ptr":
        bonus += 2.0
    if low in {"float", "double", "bool", "char"}:
        bonus += 0.6
    elif low.endswith("*") and low not in {"void*", "void *"}:
        bonus += 0.8
    elif low in {"int8_t", "int16_t", "int32_t", "int64_t"}:
        bonus += 0.2
    return bonus


class UnionFind:
    """Disjoint-set forest with path compression and union by rank."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}
        self.rank: dict[str, int] = {}

    def add(self, node: str) -> str:
        if node not in self.parent:
            self.parent[node] = node
            self.rank[node] = 0
        return node

    def find(self, node: str) -> str:
        self.add(node)
        cur = node
        while self.parent[cur] != cur:
            self.parent[cur] = self.parent[self.parent[cur]]
            cur = self.parent[cur]
        return cur

    def union(self, a: str, b: str) -> tuple[str, bool]:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return ra, False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return ra, True


@dataclass
class _FieldObs:
    fn_addr: str
    field: StructField
    weight: float
    ptr_target_node: str | None = None


@dataclass
class _StructObs:
    fn_addr: str
    base: str
    name: str
    weight: float
    fields: list[StructField] = field(default_factory=list)


def _var_node(fn_addr: str, var_id: str) -> str:
    return f"var:{fn_addr}:{var_id}"


def _type_node(name: str) -> str:
    return f"type:{name}"


def _layouts_compatible(fields_a: list[StructField], fields_b: list[StructField]) -> bool:
    """Reject soft name merges when overlapping byte offsets have incompatible sizes."""
    map_a: dict[int, int] = {}
    for fa in fields_a:
        off = parse_hex_offset(fa.off)
        if off is not None:
            map_a[off] = fa.sz * fa.arr
    for fb in fields_b:
        off = parse_hex_offset(fb.off)
        if off is not None and off in map_a and map_a[off] != fb.sz * fb.arr:
            return False
    return True


def _extract_ptr_var_links(fn: FunctionInput) -> dict[tuple[str, int], str]:
    """Find local vars assigned from *(base + off) in canonicalized C."""
    pat = re.compile(
        r"\b([pv]\d+)\s*=\s*(?:\([^)]+\)\s*)?\*\([^)]+\*\)\(\s*([pv]\d+)\s*(?:\+\s*(0x[0-9a-fA-F]+|\d+))?\s*\)"
    )
    links: dict[tuple[str, int], str] = {}
    for m in pat.finditer(fn.code):
        dst, base, raw_off = m.group(1), m.group(2), m.group(3)
        off = (
            0
            if not raw_off
            else (int(raw_off, 16) if raw_off.lower().startswith("0x") else int(raw_off, 10))
        )
        links[(base, off)] = dst
    return links


def stitch_binary(
    functions: list[FunctionInput],
    results: dict[str, InferenceResult],
    arch: str,
    abi: str,
    bitness: int,
    confidence_threshold: float = 0.0,
    merge_by_name: bool = False,
    extra_bindings: list[Any] | None = None,
    extra_ptr_links: dict[tuple[str, str, int], str] | None = None,
) -> BinaryPatchPlan:
    """Stitch per-function struct patches into global consistent binary structs.

    Merges strictly via structural `caller_bindings` and transitive `LinkDref` edges by default
    (`merge_by_name=False`) to prevent unrelated structs with colliding or leaked names from
    fusing into conflicting layouts.
    """
    ptr_bytes = bitness // 8
    uf = UnionFind()

    records: dict[str, FunctionPatchRecord] = {}
    all_struct_obs: list[_StructObs] = []
    obs_by_var_node: dict[str, _StructObs] = {}
    var_links_by_fn: dict[str, dict[tuple[str, int], str]] = {}

    for fn in functions:
        res = results.get(fn.addr)
        if res is None:
            continue
        var_links_by_fn[fn.addr] = _extract_ptr_var_links(fn)
        patch = res.patch.model_copy(deep=True)
        if res.validation_errors:
            confidence = 0.0
        elif res.mean_logprob is not None:
            confidence = round(min(1.0, math.exp(max(res.mean_logprob, -10.0))), 4)
        else:
            confidence = 1.0

        records[fn.addr] = FunctionPatchRecord(
            addr=fn.addr,
            orig_name=fn.name,
            var_map=dict(fn.var_map),
            patch=patch,
            mean_logprob=res.mean_logprob,
            confidence=confidence,
            validation_errors=list(res.validation_errors),
        )

        if confidence < confidence_threshold or res.validation_errors:
            continue

        for sp in patch.structs:
            node = _var_node(fn.addr, sp.base)
            uf.add(node)
            obs = _StructObs(
                fn_addr=fn.addr,
                base=sp.base,
                name=sp.name,
                weight=max(confidence, 0.1),
                fields=list(sp.fields),
            )
            all_struct_obs.append(obs)
            obs_by_var_node[node] = obs

    cross_function_merges = 0

    # 1. Inter-procedural caller_bindings edges (static graph + Pass-2 extracted calls).
    all_bindings: list[tuple[str, str, str, str]] = []
    for fn in functions:
        for binding in fn.graph.caller_bindings:
            all_bindings.append(
                (binding.caller, binding.callee, binding.src_var, binding.dst_param)
            )
    for binding in extra_bindings or []:
        all_bindings.append(
            (binding.caller, binding.callee, binding.src_var, binding.dst_param)
        )

    for caller_addr, callee_addr, src_var, dst_param in all_bindings:
        caller_rec = records.get(caller_addr)
        callee_rec = records.get(callee_addr)
        if caller_rec and (
            caller_rec.confidence < confidence_threshold or caller_rec.validation_errors
        ):
            continue
        if callee_rec and (
            callee_rec.confidence < confidence_threshold or callee_rec.validation_errors
        ):
            continue
        n_src = _var_node(caller_addr, src_var)
        n_dst = _var_node(callee_addr, dst_param)
        if n_src in obs_by_var_node or n_dst in obs_by_var_node:
            _, merged = uf.union(n_src, n_dst)
            if merged:
                cross_function_merges += 1

    # 2. Track named struct observations; only bind unambiguous singleton names to `_type_node`
    #    unless explicit `merge_by_name=True` is requested.
    obs_by_name: dict[str, list[_StructObs]] = defaultdict(list)
    for obs in all_struct_obs:
        if not _is_generic_name(obs.name):
            obs_by_name[obs.name].append(obs)

    unique_type_names: set[str] = set()
    for sname, group in obs_by_name.items():
        if len(group) == 1:
            unique_type_names.add(sname)
            uf.union(_var_node(group[0].fn_addr, group[0].base), _type_node(sname))
            continue
        if merge_by_name:
            unique_type_names.add(sname)
            anchor = group[0]
            uf.union(_var_node(anchor.fn_addr, anchor.base), _type_node(sname))
            for other in group[1:]:
                if _layouts_compatible(anchor.fields, other.fields):
                    _, merged = uf.union(
                        _var_node(anchor.fn_addr, anchor.base),
                        _var_node(other.fn_addr, other.base),
                    )
                    if merged:
                        cross_function_merges += 1

    # 3. Record pointer edges (LinkDref) per struct observation.
    # ptr_edges[var_node][off_int] -> target_node
    raw_ptr_edges: dict[str, dict[int, str]] = defaultdict(dict)
    for obs in all_struct_obs:
        vnode = _var_node(obs.fn_addr, obs.base)
        fn_links = var_links_by_fn.get(obs.fn_addr, {})
        for fld in obs.fields:
            if fld.kind != "ptr":
                continue
            off_int = parse_hex_offset(fld.off)
            if off_int is None:
                continue
            target_node: str | None = (extra_ptr_links or {}).get(
                (obs.fn_addr, obs.base, off_int)
            )
            if (
                target_node is not None
                and target_node not in obs_by_var_node
                and target_node not in uf.parent
            ):
                target_node = None
            linked_local = fn_links.get((obs.base, off_int))
            if target_node is None and linked_local is not None:
                cand = _var_node(obs.fn_addr, linked_local)
                if cand in obs_by_var_node or cand in uf.parent:
                    target_node = cand
            t_name = _normalize_target_name(fld.ptr_to) or _normalize_target_name(fld.ty)
            if (
                target_node is None
                and t_name
                and not _is_generic_name(t_name)
                and (merge_by_name or t_name in unique_type_names)
            ):
                target_node = _type_node(t_name)
                uf.add(target_node)
            elif (
                target_node is not None
                and t_name
                and not _is_generic_name(t_name)
                and (merge_by_name or t_name in unique_type_names)
            ):
                # Link the local dereferenced var and its unambiguous target type
                t_node = _type_node(t_name)
                uf.add(t_node)
                uf.union(target_node, t_node)
            if target_node is not None:
                raw_ptr_edges[vnode][off_int] = target_node

    # 4. Stack-Driven Transitive LinkDref Propagation (RecStruct-style).
    # Collect ptr edges per root and push pairs of distinct target roots onto worklist.
    worklist: list[str] = list({uf.find(n) for n in uf.parent})
    in_worklist: set[str] = set(worklist)

    while worklist:
        root = uf.find(worklist.pop())
        in_worklist.discard(root)

        # Gather all ptr edges belonging to members of `root`.
        targets_by_off: dict[int, list[str]] = defaultdict(list)
        for node, off_map in raw_ptr_edges.items():
            if uf.find(node) != root:
                continue
            for off_int, tnode in off_map.items():
                targets_by_off[off_int].append(tnode)

        for targets in targets_by_off.values():
            if len(targets) < 2:
                continue
            first = targets[0]
            for other in targets[1:]:
                r1 = uf.find(first)
                r2 = uf.find(other)
                if r1 != r2:
                    new_root, merged = uf.union(r1, r2)
                    if merged:
                        cross_function_merges += 1
                        if new_root not in in_worklist:
                            worklist.append(new_root)
                            in_worklist.add(new_root)

    # 5. Group all struct observations by final UF root.
    obs_by_root: dict[str, list[_StructObs]] = defaultdict(list)
    for obs in all_struct_obs:
        root = uf.find(_var_node(obs.fn_addr, obs.base))
        obs_by_root[root].append(obs)

    # Assign canonical names to each non-empty stitched struct root.
    root_to_name: dict[str, str] = {}
    used_names: set[str] = set()
    auto_idx = 1

    # Deterministic order: roots sorted by first observation (fn_addr, base)
    ordered_roots = sorted(
        obs_by_root.keys(),
        key=lambda r: min((o.fn_addr, o.base) for o in obs_by_root[r]),
    )
    for root in ordered_roots:
        name_scores: dict[str, float] = defaultdict(float)
        for obs in obs_by_root[root]:
            if not _is_generic_name(obs.name):
                clean = _sanitize_c_ident(obs.name, "")
                if clean:
                    name_scores[clean] += obs.weight
        if name_scores:
            chosen = max(
                name_scores.items(),
                key=lambda kv: (kv[1], -len(kv[0]), kv[0]),
            )[0]
        else:
            chosen = f"AutoStruct_{auto_idx:03d}"
            auto_idx += 1

        candidate = chosen
        suffix = 2
        while candidate in used_names:
            candidate = f"{chosen}_{suffix}"
            suffix += 1
        used_names.add(candidate)
        root_to_name[root] = candidate

    # 6. Build consensus fields and resolve interval conflicts for each root.
    stitched_structs: list[StitchedStruct] = []
    root_to_stitched: dict[str, StitchedStruct] = {}
    all_conflicts: list[str] = []

    for root in ordered_roots:
        canon_name = root_to_name[root]
        group = obs_by_root[root]

        fields_by_off: dict[int, list[_FieldObs]] = defaultdict(list)
        source_bases: list[str] = []
        for obs in group:
            source_bases.append(f"{obs.fn_addr}:{obs.base}")
            vnode = _var_node(obs.fn_addr, obs.base)
            ptr_map = raw_ptr_edges.get(vnode, {})
            for fld in obs.fields:
                off_int = parse_hex_offset(fld.off)
                if off_int is None:
                    continue
                t_node = ptr_map.get(off_int)
                fields_by_off[off_int].append(
                    _FieldObs(
                        fn_addr=obs.fn_addr,
                        field=fld,
                        weight=obs.weight,
                        ptr_target_node=t_node,
                    )
                )

        # Consensus pick at each byte offset
        candidates: list[tuple[int, StructField, float]] = []
        for off_int in sorted(fields_by_off):
            obs_list = fields_by_off[off_int]
            # Key by (sz, kind, resolved_ty, resolved_ptr_to, arr)
            bucket_scores: dict[tuple[int, str, str, str | None, int], float] = defaultdict(float)
            bucket_field: dict[tuple[int, str, str, str | None, int], StructField] = {}

            for fobs in obs_list:
                fld = fobs.field
                kind = fld.kind
                ptr_to = _normalize_target_name(fld.ptr_to)
                ty = fld.ty

                if kind == "ptr" and fobs.ptr_target_node is not None:
                    t_root = uf.find(fobs.ptr_target_node)
                    if t_root in root_to_name:
                        ptr_to = root_to_name[t_root]
                        ty = f"{ptr_to}*"
                elif kind == "ptr" and ptr_to is not None:
                    t_root = uf.find(_type_node(ptr_to))
                    if t_root in root_to_name:
                        ptr_to = root_to_name[t_root]
                        ty = f"{ptr_to}*"

                if kind == "vtbl":
                    ty = "void**"
                    ptr_to = None

                key = (fld.sz, kind, ty, ptr_to, fld.arr)
                eff_align = min(max(1, fld.sz), ptr_bytes)
                align_bonus = 0.15 if (eff_align <= 1 or off_int % eff_align == 0) else -0.25
                score = fobs.weight + _specificity_bonus(ty, kind) + align_bonus
                bucket_scores[key] += score
                if key not in bucket_field:
                    bucket_field[key] = StructField(
                        off=f"0x{off_int:x}",
                        sz=fld.sz,
                        kind=kind,
                        ty=ty,
                        ptr_to=ptr_to,
                        arr=fld.arr,
                    )

            best_key = max(bucket_scores.items(), key=lambda kv: kv[1])[0]
            candidates.append((off_int, bucket_field[best_key], bucket_scores[best_key]))

        # Deterministic interval conflict resolution
        kept: list[tuple[int, int, StructField, float]] = []
        struct_conflicts: list[str] = []
        for off_int, fld, score in candidates:
            end_int = off_int + fld.sz * fld.arr
            overlapping = [idx for idx, k in enumerate(kept) if k[0] < end_int and off_int < k[1]]
            if not overlapping:
                kept.append((off_int, end_int, fld, score))
                continue

            # Compare candidate score against sum/max of overlapping kept fields
            overlap_score = sum(kept[idx][3] for idx in overlapping)
            if score > overlap_score:
                for idx in sorted(overlapping, reverse=True):
                    dropped_start, dropped_end, dropped_fld, _ = kept.pop(idx)
                    msg = (
                        f"{canon_name}: dropped 0x{dropped_start:x} ({dropped_fld.ty}, "
                        f"{dropped_end - dropped_start}B) overlapped by 0x{off_int:x} "
                        f"({fld.ty}, {end_int - off_int}B)"
                    )
                    struct_conflicts.append(msg)
                    all_conflicts.append(msg)
                kept.append((off_int, end_int, fld, score))
            else:
                first_kept = kept[overlapping[0]]
                msg = (
                    f"{canon_name}: dropped 0x{off_int:x} ({fld.ty}, {end_int - off_int}B) "
                    f"overlapped by 0x{first_kept[0]:x} ({first_kept[2].ty}, "
                    f"{first_kept[1] - first_kept[0]}B)"
                )
                struct_conflicts.append(msg)
                all_conflicts.append(msg)

        kept.sort(key=lambda item: item[0])
        final_fields = [item[2] for item in kept]
        raw_end = max((item[1] for item in kept), default=ptr_bytes)
        max_align = max((min(item[2].sz, ptr_bytes) for item in kept), default=1)
        align = max(1, max_align)
        aligned_size = ((raw_end + align - 1) // align) * align

        stitched = StitchedStruct(
            name=canon_name,
            size=aligned_size,
            fields=final_fields,
            source_bases=sorted(set(source_bases)),
            conflicts=struct_conflicts,
        )
        stitched_structs.append(stitched)
        root_to_stitched[root] = stitched

    # 7. Rewrite per-function parameter, local, and struct references to canonical stitched names.
    for fn_addr, rec in records.items():
        if rec.confidence < confidence_threshold or rec.validation_errors:
            continue
        patch = rec.patch

        for sp in patch.structs:
            root = uf.find(_var_node(fn_addr, sp.base))
            if root in root_to_name:
                canon_name = root_to_name[root]
                sp.name = canon_name
                stitched_by_off = {f.off: f for f in root_to_stitched[root].fields}
                updated_fields: list[StructField] = []
                for fld in sp.fields:
                    if fld.off in stitched_by_off:
                        updated_fields.append(stitched_by_off[fld.off].model_copy())
                    else:
                        updated_fields.append(fld)
                sp.fields = updated_fields

        for param in patch.sig.params:
            vnode = _var_node(fn_addr, param.id)
            if vnode in uf.parent:
                root = uf.find(vnode)
                if root in root_to_name:
                    param.ty = f"{root_to_name[root]}*"

        for loc in patch.locals:
            vnode = _var_node(fn_addr, loc.id)
            if vnode in uf.parent:
                root = uf.find(vnode)
                if root in root_to_name:
                    loc.ty = f"{root_to_name[root]}*"

    clean_apply_candidates = sum(
        1
        for rec in records.values()
        if not rec.validation_errors and rec.confidence >= confidence_threshold
    )
    diagnostics: dict[str, Any] = {
        "total_functions": len(functions),
        "patched_functions": len(records),
        "clean_apply_candidates": clean_apply_candidates,
        "raw_struct_patches": len(all_struct_obs),
        "stitched_structs": len(stitched_structs),
        "cross_function_merges": cross_function_merges,
        "conflicts": all_conflicts,
    }

    return BinaryPatchPlan(
        arch=arch,
        abi=abi,
        bitness=bitness,
        structs=stitched_structs,
        functions=records,
        diagnostics=diagnostics,
    )
