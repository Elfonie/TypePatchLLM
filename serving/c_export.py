"""Export stitched BinaryPatchPlan structs into a clean C header (`recovered_types.h`)."""

from __future__ import annotations

import re
from pathlib import Path

from serving.schema import BinaryPatchPlan, StitchedStruct

_IDENT_RE = re.compile(r"[^A-Za-z0-9_]")
_SKIP_NAMES = {"unknown", "none", "null"}


def _sanitize_ident(raw: str, fallback: str) -> str:
    cleaned = _IDENT_RE.sub("_", raw.strip())
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"f_{cleaned}" if cleaned else fallback
    if cleaned.lower() in _SKIP_NAMES or cleaned.lower().startswith("autostruct_"):
        return fallback
    return cleaned


def _is_valid_forward_ident(name: str | None) -> bool:
    if not name:
        return False
    low = name.strip().lower()
    if low in _SKIP_NAMES or low in {"void", "char", "float", "double", "bool"}:
        return False
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name.strip()))


def _format_c_field(
    kind: str,
    ty: str,
    ptr_to: str | None,
    sz: int,
    arr: int,
    field_name: str,
    known_structs: set[str],
    extra_forward_structs: set[str],
) -> tuple[str, int]:
    """Return `(C declaration line without leading indent, consumed bytes)`."""
    if kind == "vtbl":
        decl = f"const void **{field_name}"
    elif kind == "ptr" and ptr_to and (ptr_to in known_structs or ptr_to in extra_forward_structs):
        decl = f"{ptr_to} *{field_name}"
    else:
        c_ty = ty.strip()
        if not c_ty:
            if sz in {1, 2, 4, 8}:
                c_ty = f"uint{sz * 8}_t"
                decl = f"{c_ty} {field_name}"
            else:
                total_bytes = max(1, sz) * max(1, arr)
                return f"uint8_t {field_name}[{total_bytes}];", total_bytes
        elif c_ty.rstrip("* ").lower() in _SKIP_NAMES and "*" in c_ty:
            stars = "*" * c_ty.count("*")
            decl = f"void {stars}{field_name}"
        else:
            decl = f"{c_ty}{field_name}" if c_ty.endswith("*") else f"{c_ty} {field_name}"

    if arr > 1:
        decl = f"{decl}[{arr}]"
    return f"{decl};", max(1, sz) * max(1, arr)


def _collect_field_name_hints(plan: BinaryPatchPlan) -> dict[tuple[str, str], str]:
    """Collect unambiguous semantic field-name hints per (struct_name, off_hex)."""
    hints: dict[tuple[str, str], str] = {}
    for rec in plan.functions.values():
        field_names: dict[str, str] = {}
        for item in rec.patch.names:
            if item.id.startswith("0x"):
                nm = item.name.strip()
                low_nm = nm.lower()
                if nm and low_nm not in _SKIP_NAMES and not low_nm.startswith("autostruct_"):
                    field_names[item.id.lower()] = nm
        if not field_names:
            continue
        structs_by_off: dict[str, list[str]] = {}
        for st in rec.patch.structs:
            for fld in st.fields:
                structs_by_off.setdefault(fld.off.lower(), []).append(st.name)
        for off_hex, nm in field_names.items():
            owners = structs_by_off.get(off_hex, [])
            if len(owners) == 1:
                hints.setdefault((owners[0], off_hex), nm)
    return hints


def _render_struct(
    st: StitchedStruct,
    known_structs: set[str],
    extra_forward_structs: set[str],
    name_hints: dict[tuple[str, str], str],
) -> list[str]:
    lines = [f"struct {st.name} {{"]
    sorted_fields = sorted(st.fields, key=lambda f: int(f.off, 16))
    cursor = 0
    used_names: set[str] = set()

    for f in sorted_fields:
        off_int = int(f.off, 16)
        if off_int < cursor:
            lines.append(
                f"    /* overlap +{f.off} ({f.sz}B): {f.ty}"
                + (f" -> {f.ptr_to}*" if f.ptr_to else "")
                + " */"
            )
            continue
        if off_int > cursor:
            gap = off_int - cursor
            lines.append(f"    uint8_t _pad_0x{cursor:x}[{gap}];")
            cursor = off_int

        fallback_nm = f"field_{f.off}"
        raw_hint = name_hints.get((st.name, f.off.lower()), "")
        cand = _sanitize_ident(raw_hint, fallback_nm) if raw_hint else fallback_nm
        if cand in used_names:
            cand = fallback_nm
        if cand in used_names:
            cand = f"{fallback_nm}_{off_int}"
        used_names.add(cand)

        decl, span = _format_c_field(
            kind=f.kind,
            ty=f.ty,
            ptr_to=f.ptr_to,
            sz=f.sz,
            arr=f.arr,
            field_name=cand,
            known_structs=known_structs,
            extra_forward_structs=extra_forward_structs,
        )
        lines.append(f"    {decl} /* +{f.off} ({span}B) */")
        cursor = off_int + span

    if st.size > cursor:
        lines.append(f"    uint8_t _tail_pad_0x{cursor:x}[{st.size - cursor}];")
    lines.append(f"}}; /* sizeof = 0x{st.size:x} ({st.size}B) */")
    return lines


def export_plan_to_c_header(
    plan: BinaryPatchPlan,
    binary_name: str = "binary",
) -> str:
    """Render all recovered structs from a BinaryPatchPlan as a C header string."""
    known_structs = {st.name for st in plan.structs}
    extra_forward_structs: set[str] = set()
    for st in plan.structs:
        for fld in st.fields:
            if (
                fld.kind == "ptr"
                and fld.ptr_to
                and fld.ptr_to not in known_structs
                and _is_valid_forward_ident(fld.ptr_to)
            ):
                extra_forward_structs.add(fld.ptr_to.strip())

    name_hints = _collect_field_name_hints(plan)

    out: list[str] = [
        "/* Auto-generated by TypePatch */",
        f"/* Target: {binary_name} (arch={plan.arch}, abi={plan.abi}, bitness={plan.bitness}) */",
        "#ifndef TYPEPATCH_RECOVERED_TYPES_H",
        "#define TYPEPATCH_RECOVERED_TYPES_H",
        "",
        "#include <stdbool.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "",
        "#ifdef __cplusplus",
        'extern "C" {',
        "#endif",
        "",
    ]

    all_forward = [st.name for st in plan.structs] + sorted(extra_forward_structs)
    if all_forward:
        out.append("/* Forward declarations */")
        for sname in all_forward:
            out.append(f"typedef struct {sname} {sname};")
        out.append("")
    if plan.structs:
        for st in plan.structs:
            out.extend(_render_struct(st, known_structs, extra_forward_structs, name_hints))
            out.append("")
    else:
        out.append("/* No multi-field structs recovered for this target. */")
        out.append("")

    out.extend(
        [
            "#ifdef __cplusplus",
            "}",
            "#endif",
            "",
            "#endif /* TYPEPATCH_RECOVERED_TYPES_H */",
            "",
        ]
    )
    return "\n".join(out)


def write_c_header(
    plan: BinaryPatchPlan,
    out_path: Path,
    binary_name: str = "binary",
) -> Path:
    """Write `recovered_types.h` to disk cleanly."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(export_plan_to_c_header(plan, binary_name=binary_name), encoding="utf-8")
    return out_path
