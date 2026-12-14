"""Benchmark runner & side-by-side scoreboard generator for TypePatch."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from eval.audit import RAW_DEREF_RE
from eval.scorer import aggregate_split_scores, score_benchmark_split
from serving.client import TypePatchBackend
from serving.daemon import analyze_extracted_payload
from serving.schema import FunctionInput


def _strip_internal_counts(score_dict: dict[str, Any]) -> dict[str, Any]:
    return {
        k: v for k, v in score_dict.items() if k not in {"_counts", "per_function", "per_field"}
    }


def compute_roundtrip_deref_metrics(
    extracted: dict[str, Any], after_data: dict[str, Any]
) -> dict[str, Any]:
    """Compare raw offset-deref counts before vs after headless Ghidra struct application."""
    after_c_map = {
        str(k).lower(): v.strip()
        for k, v in (after_data.get("after_c") or {}).items()
        if isinstance(v, str) and v.strip()
    }
    apply_stats = dict(after_data.get("stats") or {})

    before_raw_derefs = 0
    after_raw_derefs = 0
    redecompiled_fns = 0
    for fn in extracted.get("functions") or []:
        before_c = str(fn.get("before_c") or fn.get("code") or "")
        before_cnt = len(RAW_DEREF_RE.findall(before_c))
        before_raw_derefs += before_cnt

        addr_key = str(fn.get("addr") or "").lower()
        after_c = after_c_map.get(addr_key)
        if after_c is not None:
            after_raw_derefs += len(RAW_DEREF_RE.findall(after_c))
            redecompiled_fns += 1
        else:
            after_raw_derefs += before_cnt

    elim_rate = (
        round((before_raw_derefs - after_raw_derefs) / before_raw_derefs, 4)
        if before_raw_derefs > 0
        else 0.0
    )
    return {
        "roundtrip_before_raw_derefs": before_raw_derefs,
        "roundtrip_after_raw_derefs": after_raw_derefs,
        "roundtrip_redecompiled_fns": redecompiled_fns,
        "raw_deref_elimination_rate": elim_rate,
        "roundtrip_applied_structs": int(apply_stats.get("applied_structs", 0) or 0),
        "roundtrip_applied_vars": int(apply_stats.get("applied_vars", 0) or 0),
    }


def run_benchmark_eval(
    benchmark_dir: Path,
    out_dir: Path,
    backend: TypePatchBackend,
    backend_label: str,
    workers: int = 8,
    min_confidence: float = 0.0,
    compare_paths: list[Path] | None = None,
    ghidra_roundtrip: bool = False,
    ghidra_home: str | None = None,
    two_pass: bool = True,
) -> dict[str, Any]:
    """Run inference + stitcher + ground-truth scoring over all splits in a benchmark."""
    benchmark_dir = benchmark_dir.resolve()
    manifest_path = benchmark_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Benchmark manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_split_scores: dict[str, dict[str, Any]] = {}
    clean_split_scores: dict[str, dict[str, Any]] = {}
    split_artifacts: dict[str, dict[str, str]] = {}
    per_fn_all: dict[str, list[dict[str, Any]]] = {}
    per_field_all: dict[str, list[dict[str, Any]]] = {}

    for split in manifest.get("splits") or []:
        split_name = str(split["name"])
        ext_path = benchmark_dir / split["extracted"]
        gt_path = benchmark_dir / split["ground_truth"]
        rva_map = dict(split.get("rva_map") or {})

        extracted = json.loads(ext_path.read_text(encoding="utf-8"))
        gt_payload = json.loads(gt_path.read_text(encoding="utf-8"))

        functions = [
            FunctionInput.model_validate(item) for item in (extracted.get("functions") or [])
        ]
        plan, results_by_addr = analyze_extracted_payload(
            payload=extracted,
            backend=backend,
            max_workers=workers,
            confidence_threshold=min_confidence,
            two_pass=two_pass,
        )

        split_out = out_dir / split_name
        split_out.mkdir(parents=True, exist_ok=True)
        plan_path = split_out / "plan.json"
        raw_res_path = split_out / "raw_results.json"
        plan_path.write_text(json.dumps(plan.model_dump(mode="json"), indent=2), encoding="utf-8")
        raw_res_path.write_text(
            json.dumps(
                {addr: res.model_dump(mode="json") for addr, res in results_by_addr.items()},
                indent=2,
            ),
            encoding="utf-8",
        )
        split_artifacts[split_name] = {
            "plan_path": str(plan_path),
            "raw_results_path": str(raw_res_path),
        }

        sc = score_benchmark_split(
            functions=functions,
            results_by_addr=results_by_addr,
            gt_payload=gt_payload,
            plan=plan,
            rva_map=rva_map,
        )
        if ghidra_roundtrip and split.get("binary"):
            bin_rel = Path(str(split["binary"]))
            bin_path = bin_rel if bin_rel.is_absolute() else (benchmark_dir / bin_rel)
            if bin_path.is_file():
                from serving.cli import apply_plan_pipeline

                rt_dir = split_out / "roundtrip"
                rt_summary = apply_plan_pipeline(
                    binary_path=bin_path,
                    plan_path=plan_path,
                    out_dir=rt_dir,
                    extracted_path=ext_path,
                    min_confidence=min_confidence,
                    ghidra_home=ghidra_home,
                )
                after_path = Path(rt_summary["after_path"])
                after_data = json.loads(after_path.read_text(encoding="utf-8"))
                rt_metrics = compute_roundtrip_deref_metrics(extracted, after_data)
                sc.update(rt_metrics)
                sc["_counts"]["rt_before_derefs"] = rt_metrics["roundtrip_before_raw_derefs"]
                sc["_counts"]["rt_after_derefs"] = rt_metrics["roundtrip_after_raw_derefs"]
                split_artifacts[split_name]["after_path"] = str(after_path)
        raw_split_scores[split_name] = sc
        clean_split_scores[split_name] = _strip_internal_counts(sc)
        per_fn_all[split_name] = sc.get("per_function") or []
        per_field_all[split_name] = sc.get("per_field") or []

    overall = aggregate_split_scores(raw_split_scores)
    scores_payload: dict[str, Any] = {
        "benchmark": manifest.get("name", benchmark_dir.name),
        "backend": backend_label,
        "overall": overall,
        "splits": clean_split_scores,
        "artifacts": split_artifacts,
    }

    scores_path = out_dir / "scores.json"
    scores_path.write_text(json.dumps(scores_payload, indent=2), encoding="utf-8")

    details_path = out_dir / "per_function_scores.json"
    details_path.write_text(json.dumps(per_fn_all, indent=2), encoding="utf-8")

    field_details_path = out_dir / "per_field_scores.json"
    field_details_path.write_text(json.dumps(per_field_all, indent=2), encoding="utf-8")

    runs_to_compare: list[dict[str, Any]] = []
    for cp in compare_paths or []:
        cp_resolved = cp.resolve()
        if cp_resolved.is_file():
            runs_to_compare.append(json.loads(cp_resolved.read_text(encoding="utf-8")))
    runs_to_compare.append(scores_payload)

    scoreboard_md = generate_comparison_scoreboard_md(runs_to_compare)
    scoreboard_path = out_dir / "scoreboard.md"
    scoreboard_path.write_text(scoreboard_md, encoding="utf-8")

    return {
        "scores_path": str(scores_path),
        "scoreboard_path": str(scoreboard_path),
        "details_path": str(details_path),
        "overall": overall,
        "splits": clean_split_scores,
    }


def _fmt_pct(val: Any) -> str:
    if isinstance(val, (int, float)):
        return f"{val * 100:.1f}%"
    return "n/a"


def _fmt_num(val: Any, digits: int = 4) -> str:
    if isinstance(val, (int, float)):
        return f"{val:.{digits}f}"
    return "n/a"


def generate_comparison_scoreboard_md(runs: list[dict[str, Any]]) -> str:
    """Render a side-by-side Markdown scoreboard across one or more evaluated backends."""
    if not runs:
        return "# TypePatch Benchmark Scoreboard\n\n_No evaluation runs provided._\n"

    bench_name = runs[0].get("benchmark", "heldout_benchmark")
    labels = [str(r.get("backend", f"run_{i}")) for i, r in enumerate(runs)]

    lines: list[str] = [
        f"# TypePatch Benchmark Scoreboard — `{bench_name}`",
        "",
        "## 1. Overall (Micro-Averaged Across All Splits)",
        "",
    ]

    metric_rows: list[tuple[str, str, str]] = [
        ("Total / Aligned Functions", "total_functions", "int_pair"),
        ("Clean Apply Rate (Schema + C Syntax)", "clean_apply_rate", "pct"),
        ("Byte-Offset Precision", "offset_precision", "pct"),
        ("Byte-Offset Recall", "offset_recall", "pct"),
        ("Byte-Offset F1", "offset_f1", "pct"),
        ("Field Kind Acc (All Fields)", "kind_acc_all", "pct"),
        ("Field Kind Acc (Ptr-Sized Only)", "kind_acc_ptr_sized", "pct"),
        ("Pointer Precision", "ptr_precision", "pct"),
        ("Pointer Recall", "ptr_recall", "pct"),
        ("Pointer F1", "ptr_f1", "pct"),
        ("Vtable Slot (`+0x0`) Recall", "vtbl_recall", "pct"),
        ("Field C-Type Acc (All Matched)", "field_type_acc", "pct"),
        ("Scalar C-Type Acc", "scalar_type_acc", "pct"),
        ("Signature Return Acc", "sig_ret_acc", "pct"),
        ("Signature Calling-Conv Acc", "sig_cc_acc", "pct"),
        ("Signature `has_this` Acc", "sig_has_this_acc", "pct"),
        ("Signature Param-Type Acc", "sig_param_type_acc", "pct"),
        ("Signature Exact Acc", "sig_exact_acc", "pct"),
        ("ECE (10-bin, Strict Fn Correct)", "ece_10bin", "f4"),
        ("Brier Score (Strict)", "brier_score", "f4"),
        ("ECE (10-bin, Soft Field Acc)", "ece_soft_10bin", "f4"),
        ("AURC (Strict)", "aurc", "f4"),
        ("Precision@80% Coverage", "prec_at_80", "pct"),
        ("Abstention Rate (With Clues)", "abstention_rate_with_clues", "pct"),
        ("Abstention Rate (Clue-Free)", "abstention_rate_clue_free", "pct"),
        ("Stitched Struct Coverage", "stitched_struct_coverage", "pct"),
        ("Stitched Global Structs Count", "stitched_structs_count", "int"),
        ("Whole-Binary Stitcher Merge Precision", "stitch_merge_precision", "pct"),
        ("Whole-Binary Stitcher Merge Recall", "stitch_merge_recall", "pct"),
        ("Whole-Binary Stitcher Merge F1", "stitch_merge_f1", "pct"),
        ("Ghidra Round-Trip Raw Deref Elimination", "raw_deref_elimination_rate", "pct"),
        ("Throughput (fn/s)", "throughput_fn_per_s", "f2"),
    ]

    def _render_table(section_blocks: list[dict[str, Any]]) -> list[str]:
        header = "| Metric | " + " | ".join(labels) + " |"
        sep = "| --- | " + " | ".join("---:" for _ in labels) + " |"
        out = [header, sep]
        for title, key, fmt in metric_rows:
            vals: list[str] = []
            for blk in section_blocks:
                if fmt == "int_pair":
                    vals.append(
                        f"{blk.get('total_functions', 0)} / {blk.get('aligned_functions', 0)}"
                    )
                elif fmt == "int":
                    vals.append(str(blk.get(key, 0)))
                elif fmt == "pct":
                    vals.append(_fmt_pct(blk.get(key)))
                elif fmt == "f2":
                    vals.append(_fmt_num(blk.get(key), 2))
                else:
                    vals.append(_fmt_num(blk.get(key), 4))
            out.append(f"| {title} | " + " | ".join(vals) + " |")
        return out

    lines.extend(_render_table([r.get("overall") or {} for r in runs]))

    split_names: list[str] = []
    for r in runs:
        for sname in r.get("splits") or {}:
            if sname not in split_names:
                split_names.append(sname)

    if split_names:
        lines.extend(["", "## 2. Per-ABI Split Breakdown", ""])
        for sname in split_names:
            lines.append(f"### `{sname}`")
            lines.append("")
            lines.extend(_render_table([((r.get("splits") or {}).get(sname) or {}) for r in runs]))
            lines.append("")

    return "\n".join(lines)
