"""Generate before/after Markdown audit reports & failure-mode checklists."""

from __future__ import annotations

import re
from typing import Any

from serving.client import InferenceResult
from serving.schema import BinaryPatchPlan, FunctionInput, StitchedStruct, parse_hex_offset

RAW_DEREF_RE = re.compile(r"\*\([^)]+\*\)\([^)]*\+\s*(?:0x[0-9a-fA-F]+|\d+)\)")


def _render_struct_c(struct: StitchedStruct) -> str:
    lines = [f"struct {struct.name} {{ // size = 0x{struct.size:x} ({struct.size} bytes)"]
    for fld in struct.fields:
        suffix = f"[{fld.arr}]" if fld.arr > 1 else ""
        lines.append(f"    {fld.ty} field_{fld.off}{suffix}; // +{fld.off} ({fld.sz}B, {fld.kind})")
    lines.append("};")
    return "\n".join(lines)


def generate_audit_report(
    extracted: dict[str, Any],
    plan: BinaryPatchPlan,
    after_data: dict[str, Any] | None,
    results: dict[str, InferenceResult],
) -> str:
    """Create a rich Markdown before/after comparison and failure-mode audit."""
    functions = [FunctionInput.model_validate(item) for item in (extracted.get("functions") or [])]
    after_c_map: dict[str, str] = {}
    apply_stats: dict[str, Any] = {}
    if after_data:
        after_c_map = {
            str(k).lower(): str(v) for k, v in (after_data.get("after_c") or {}).items()
        }
        apply_stats = dict(after_data.get("stats") or {})

    total_fns = len(functions)
    clean_fns = sum(1 for rec in plan.functions.values() if not rec.validation_errors)
    clean_rate = (100.0 * clean_fns / total_fns) if total_fns else 0.0

    latencies = [res.latency_s for res in results.values()]
    avg_lat = (sum(latencies) / len(latencies)) if latencies else 0.0
    logprobs = [res.mean_logprob for res in results.values() if res.mean_logprob is not None]
    avg_lp = (sum(logprobs) / len(logprobs)) if logprobs else None

    diag = plan.diagnostics
    throughput = diag.get("throughput_fn_per_s", 0.0)
    conflicts = diag.get("conflicts") or []

    lines: list[str] = [
        "# TypePatch Binary Audit Report",
        "",
        "## 1. Summary Metrics",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Target Architecture | `{plan.arch}` (`{plan.abi}`, {plan.bitness}-bit) |",
        f"| Functions Extracted / Patched | {total_fns} / {len(plan.functions)} |",
        f"| Clean Schema & Grounding Rate | {clean_fns}/{total_fns} ({clean_rate:.1f}%) |",
        (
            f"| Stitched Global Structs | {len(plan.structs)} "
            f"(from {diag.get('raw_struct_patches', 0)} per-fn patches) |"
        ),
        f"| Cross-Function Merges | {diag.get('cross_function_merges', 0)} |",
        f"| Layout Conflicts Resolved | {len(conflicts)} |",
        f"| Avg Per-Function Latency | {avg_lat:.3f}s (Batch Throughput: {throughput} fn/s) |",
    ]
    if avg_lp is not None:
        lines.append(f"| Mean Token Log-Probability | {avg_lp:.4f} |")
    if apply_stats:
        lines.append(
            f"| Ghidra DB Applied | structs={apply_stats.get('applied_structs', 0)}, "
            f"functions={apply_stats.get('applied_functions', 0)}, "
            f"vars={apply_stats.get('applied_vars', 0)}, "
            f"errors={len(apply_stats.get('errors') or [])} |"
        )

    lines.extend(["", "## 2. Recovered Global Structs (`/TypePatch`)", ""])
    if not plan.structs:
        lines.append("_No structs recovered._")
    else:
        for st in plan.structs:
            lines.append(
                f"### `{st.name}` (`{st.size} bytes`, bases: `{', '.join(st.source_bases)}`)"
            )
            lines.append("")
            lines.append("```c")
            lines.append(_render_struct_c(st))
            lines.append("```")
            if st.conflicts:
                lines.append("")
                lines.append("Conflicts:")
                for c in st.conflicts:
                    lines.append(f"- {c}")
            lines.append("")

    lines.extend(["## 3. Before vs. After Decompilation", ""])
    unknown_fn_addrs: list[str] = []
    remaining_raw_derefs: list[str] = []
    validation_issues: list[str] = []

    for fn in functions:
        rec = plan.functions.get(fn.addr)
        res = results.get(fn.addr)
        before = (fn.before_c or fn.code).strip()
        after = after_c_map.get(
            fn.addr.lower(), "_(No post-patch re-decompilation recorded)_"
        ).strip()

        fn_name_pred = "unknown"
        if rec:
            for ne in rec.patch.names:
                if ne.id == "fn":
                    fn_name_pred = ne.name
                    break
            if fn_name_pred == "unknown" or any(
                sp.name.startswith("AutoStruct_") for sp in rec.patch.structs
            ):
                unknown_fn_addrs.append(f"{fn.name} (`{fn.addr}`)")
            if rec.validation_errors:
                validation_issues.append(f"{fn.name} (`{fn.addr}`): {rec.validation_errors}")

        raw_derefs_after = RAW_DEREF_RE.findall(after)
        if raw_derefs_after:
            remaining_raw_derefs.append(
                f"{fn.name} (`{fn.addr}`): {len(raw_derefs_after)} raw offset derefs remain"
            )

        lines.append(f"### `{fn.name}` @ `{fn.addr}` -> predicted `{fn_name_pred}`")
        lines.append("")
        if rec:
            param_summary = ", ".join(f"{p.id}:{p.ty}" for p in rec.patch.sig.params) or "void"
            lines.append(
                f"- **Signature:** `{rec.patch.sig.ret} ({param_summary})` | "
                f"`cc={rec.patch.sig.cc}` | `has_this={rec.patch.sig.has_this}` | "
                f"`confidence={rec.confidence}`"
            )
            if res:
                lines.append(f"- **Latency:** `{res.latency_s:.3f}s`")
            if rec.validation_errors:
                lines.append(f"- **Validation Errors:** `{rec.validation_errors}`")
            lines.append("")

        lines.append("**Before (Stripped Ghidra):**")
        lines.append("```c")
        lines.append(before)
        lines.append("```")
        lines.append("")
        if after_data is not None:
            lines.append("**After (TypePatch Applied):**")
            lines.append("```c")
            lines.append(after)
            lines.append("```")
        elif rec is not None:
            lines.append("**Predicted Patch JSON (No Local Ghidra Apply):**")
            lines.append("```json")
            lines.append(rec.patch.model_dump_json(indent=2))
            lines.append("```")
        lines.append("")

    lines.extend(["## 4. Failure-Mode Checklist (Phase 3 Training Signal)", ""])
    lines.append(
        f"- **Conservative `unknown` / Generic Structs:** {len(unknown_fn_addrs)} functions "
        + (f"({', '.join(unknown_fn_addrs[:8])})" if unknown_fn_addrs else "(none)")
    )
    lines.append(
        f"- **Remaining Raw Offset Derefs in `After`:** {len(remaining_raw_derefs)} functions "
        + (f"({'; '.join(remaining_raw_derefs[:8])})" if remaining_raw_derefs else "(none)")
    )
    lines.append(
        f"- **Stitcher Layout Conflicts:** {len(conflicts)} "
        + (f"({'; '.join(conflicts[:5])})" if conflicts else "(none)")
    )
    lines.append(
        f"- **Patch Validation Failures:** {len(validation_issues)} "
        + (f"({'; '.join(validation_issues[:5])})" if validation_issues else "(none)")
    )
    apply_errs = apply_stats.get("errors") or []
    lines.append(
        f"- **Ghidra Apply Errors:** {len(apply_errs)} "
        + (f"({'; '.join(str(e) for e in apply_errs[:5])})" if apply_errs else "(none)")
    )
    lines.append("")

    # Sanity reference check on parsed offsets
    _ = parse_hex_offset("0x0")
    return "\n".join(lines)
