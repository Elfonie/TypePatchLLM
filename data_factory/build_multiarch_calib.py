"""Build a strictly disjoint Multi-Arch + Rust Split-Conformal calibration benchmark."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from data_factory.build_expansion_corpus import EXPANSION_BUILD_DIR
from data_factory.build_rl_dataset import _prune_gt_structs
from data_factory.synthesize_sft import (
    CORPUS_BUILD_DIR,
    EXCLUDED_TRAIN_REPOS,
    _ghidra_addr_to_rva,
)
from serving.schema import FunctionInput

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "tools" / "val_calib_multiarch_bench"
VAL_CALIB_V3_DIR = REPO_ROOT / "tools" / "sft_dataset_v3" / "val_calib_bench"


def _load_all_train_hashes() -> set[str]:
    hashes: set[str] = set()
    candidates = [
        REPO_ROOT / "tools" / "sft_dataset_v3" / "train.jsonl",
        REPO_ROOT / "tools" / "sft_dataset_expansion" / "train.jsonl",
        REPO_ROOT / "tools" / "sft_dataset_cooldown" / "train.jsonl",
        REPO_ROOT / "runs" / "phase3_cooldown" / "train.jsonl.gz",
        REPO_ROOT / "runs" / "phase4_grpo" / "warmup_sft.jsonl.gz",
        REPO_ROOT / "runs" / "phase4_grpo" / "rl_prompts.jsonl.gz",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                sha = rec.get("code_sha256")
                if sha:
                    hashes.add(str(sha))
                elif isinstance(rec.get("fn_input"), dict) and rec["fn_input"].get("code"):
                    c = str(rec["fn_input"]["code"])
                    hashes.add(hashlib.sha256(c.encode("utf-8")).hexdigest())
    return hashes


def _load_benchmark_only_hashes() -> set[str]:
    hashes: set[str] = set()
    bench_root = REPO_ROOT / "benchmarks"
    if bench_root.exists():
        for ext_path in bench_root.rglob("*extracted*.json"):
            data = json.loads(ext_path.read_text(encoding="utf-8"))
            for fn in data.get("functions", []):
                code = fn.get("code") or ""
                if code:
                    hashes.add(hashlib.sha256(code.encode("utf-8")).hexdigest())
    return hashes


def _sample_split_from_entries(
    entries: list[dict[str, Any]],
    *,
    split_name: str,
    target_count: int,
    train_hashes: set[str],
    bench_hashes: set[str],
    used_hashes: set[str],
    rng: random.Random,
    max_code_chars: int = 6000,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str], dict[str, Any]]:
    """Collect aligned unseen functions cleanly preserving intra-binary call graphs."""
    candidates_by_source: list[tuple[str, list[Any]]] = []
    ext_meta: tuple[str, str, int] | None = None

    shuffled_entries = list(entries)
    rng.shuffle(shuffled_entries)
    for entry in shuffled_entries:
        ext_path = Path(entry["ext_json"])
        gt_path = Path(entry["gt_json"])
        if not ext_path.is_file() or not gt_path.is_file():
            continue
        ext = json.loads(ext_path.read_text(encoding="utf-8"))
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        if ext_meta is None:
            ext_meta = (
                str(ext.get("arch") or gt.get("arch") or "x86_64"),
                str(ext.get("abi") or gt.get("abi") or "sysv"),
                int(ext.get("bitness") or gt.get("bitness") or 64),
            )
        gt_structs = gt.get("structs") or {}
        gt_by_rva = {
            str(g.get("rva")).lower(): g for g in gt.get("functions", []) if g.get("rva")
        }

        items: list[tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]], str]] = []
        for fn_d in ext.get("functions", []):
            code = fn_d.get("code") or ""
            if not code or len(code) > max_code_chars or not fn_d.get("accesses"):
                continue
            sha = hashlib.sha256(code.encode("utf-8")).hexdigest()
            if sha in train_hashes or sha in bench_hashes or sha in used_hashes:
                continue
            rva = (_ghidra_addr_to_rva(fn_d.get("addr"), gt) or "").lower()
            gt_fn = gt_by_rva.get(rva)
            if not gt_fn:
                continue
            items.append((fn_d, gt_fn, gt_structs, sha))
        if items:
            candidates_by_source.append((f"{entry.get('repo')}:{entry.get('opt')}", items))

    assert ext_meta is not None, f"No valid extracted data for {split_name}"
    arch, abi, bitness = ext_meta

    picked_fns: list[dict[str, Any]] = []
    picked_gt_fns: list[dict[str, Any]] = []
    merged_gt_structs: dict[str, dict[str, Any]] = {}
    rva_map: dict[str, str] = {}
    seen_addrs: set[str] = set()
    repo_counts: Counter[str] = Counter()

    # Take contiguous chunks per binary source so caller/callee edges co-occur, while bounding
    # any single repo so multi-crate/multi-repo diversity stays high.
    per_source_cap = max(35, target_count // max(1, min(len(candidates_by_source), 4)))
    for src_label, items in candidates_by_source:
        if len(picked_fns) >= target_count:
            break
        rng.shuffle(items)
        taken_here = 0
        for fn_d, gt_fn, gt_structs, sha in items:
            if len(picked_fns) >= target_count or taken_here >= per_source_cap:
                break
            if sha in used_hashes:
                continue
            orig_addr = str(fn_d["addr"])
            if orig_addr in seen_addrs:
                continue
            fn_obj = FunctionInput(**fn_d)
            pruned = _prune_gt_structs(fn_obj, gt_fn, gt_structs)
            merged_gt_structs.update(pruned)

            used_hashes.add(sha)
            seen_addrs.add(orig_addr)
            picked_fns.append(fn_d)
            picked_gt_fns.append(gt_fn)
            rva_map[orig_addr] = str(gt_fn["rva"])
            repo_counts[src_label] += 1
            taken_here += 1

    ext_payload = {"arch": arch, "abi": abi, "bitness": bitness, "functions": picked_fns}
    gt_payload = {
        "arch": arch,
        "abi": abi,
        "bitness": bitness,
        "structs": merged_gt_structs,
        "functions": picked_gt_fns,
    }
    meta = {
        "name": split_name,
        "count": len(picked_fns),
        "arch": arch,
        "abi": abi,
        "bitness": bitness,
        "sources": dict(repo_counts),
    }
    return ext_payload, gt_payload, rva_map, meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Build disjoint Multi-Arch + Rust calib suite.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    train_hashes = _load_all_train_hashes()
    bench_hashes = _load_benchmark_only_hashes()
    print(
        f"[multiarch_calib] train_hashes={len(train_hashes)}, bench_hashes={len(bench_hashes)}",
        flush=True,
    )

    x64_manifest = json.loads(
        (CORPUS_BUILD_DIR / "corpus_manifest.json").read_text(encoding="utf-8")
    )
    exp_manifest = json.loads(
        (EXPANSION_BUILD_DIR / "corpus_manifest.json").read_text(encoding="utf-8")
    )
    vcb_manifest = json.loads((VAL_CALIB_V3_DIR / "manifest.json").read_text(encoding="utf-8"))

    splits_spec: list[dict[str, Any]] = []
    stats_splits: dict[str, Any] = {}
    used_hashes: set[str] = set()

    # 1 & 2. Disjoint x64 C++ (val_calib pugixml MSVC & SysV, capped to 120 + 80 functions)
    for sp in vcb_manifest["splits"]:
        ext = json.loads((VAL_CALIB_V3_DIR / sp["extracted"]).read_text(encoding="utf-8"))
        gt = json.loads((VAL_CALIB_V3_DIR / sp["ground_truth"]).read_text(encoding="utf-8"))
        rva_map = dict(sp["rva_map"])
        cap = 120 if "msvc" in sp["name"] else 80
        gt_structs = gt.get("structs") or {}
        gt_by_rva = {str(g.get("rva")).lower(): g for g in gt.get("functions", []) if g.get("rva")}

        pool = [
            fn
            for fn in ext["functions"]
            if fn.get("accesses")
            and len(fn.get("code") or "") <= 6000
            and hashlib.sha256(fn["code"].encode("utf-8")).hexdigest() not in bench_hashes
        ]
        rng.shuffle(pool)
        picked_fns = pool[:cap]
        picked_gt_fns: list[dict[str, Any]] = []
        pruned_structs: dict[str, dict[str, Any]] = {}
        new_rva: dict[str, str] = {}
        for fn_d in picked_fns:
            sha = hashlib.sha256(fn_d["code"].encode("utf-8")).hexdigest()
            used_hashes.add(sha)
            rv = str(rva_map.get(fn_d["addr"]) or _ghidra_addr_to_rva(fn_d["addr"], gt) or "")
            new_rva[fn_d["addr"]] = rv
            gf = gt_by_rva.get(rv.lower())
            if gf:
                picked_gt_fns.append(gf)
                pruned_structs.update(_prune_gt_structs(FunctionInput(**fn_d), gf, gt_structs))

        sname = f"calib_{sp['name']}"
        ext_out = {
            "arch": ext["arch"],
            "abi": ext["abi"],
            "bitness": ext["bitness"],
            "functions": picked_fns,
        }
        gt_out = {
            "arch": gt["arch"],
            "abi": gt["abi"],
            "bitness": gt["bitness"],
            "structs": pruned_structs,
            "functions": picked_gt_fns,
        }
        (out_dir / f"{sname}_extracted.json").write_text(json.dumps(ext_out), encoding="utf-8")
        (out_dir / f"{sname}_gt.json").write_text(json.dumps(gt_out), encoding="utf-8")
        splits_spec.append(
            {
                "name": sname,
                "extracted": f"{sname}_extracted.json",
                "ground_truth": f"{sname}_gt.json",
                "rva_map": new_rva,
            }
        )
        stats_splits[sname] = {"count": len(picked_fns), "arch": ext["arch"], "abi": ext["abi"]}

    # 3. Unseen x64 C (-O2/-O3 elf)
    x64_c_entries = [
        e
        for e in x64_manifest.get("entries", [])
        if e.get("lang") == "c"
        and e.get("opt") in ("O2", "O3")
        and e.get("target") == "elf"
        and str(e.get("repo") or "").lower() not in EXCLUDED_TRAIN_REPOS
    ]
    ext_p, gt_p, r_map, meta = _sample_split_from_entries(
        x64_c_entries,
        split_name="calib_x64_c_sysv",
        target_count=160,
        train_hashes=train_hashes,
        bench_hashes=bench_hashes,
        used_hashes=used_hashes,
        rng=rng,
    )
    (out_dir / "calib_x64_c_sysv_extracted.json").write_text(json.dumps(ext_p), encoding="utf-8")
    (out_dir / "calib_x64_c_sysv_gt.json").write_text(json.dumps(gt_p), encoding="utf-8")
    splits_spec.append(
        {
            "name": "calib_x64_c_sysv",
            "extracted": "calib_x64_c_sysv_extracted.json",
            "ground_truth": "calib_x64_c_sysv_gt.json",
            "rva_map": r_map,
        }
    )
    stats_splits["calib_x64_c_sysv"] = meta

    # 4-7. Unseen Expansion buckets: x86_32, arm32, arm64, rust
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in exp_manifest.get("targets", []):
        if t.get("opt") not in ("O2", "O3", "Os"):
            continue
        if str(t.get("repo") or "").lower() in EXCLUDED_TRAIN_REPOS:
            continue
        by_bucket[str(t["bucket"])].append(t)

    bucket_quotas = (("x86_32", 180), ("arm32", 180), ("arm64", 180), ("rust", 200))
    for bucket, quota in bucket_quotas:
        sname = f"calib_{bucket}"
        ext_p, gt_p, r_map, meta = _sample_split_from_entries(
            by_bucket[bucket],
            split_name=sname,
            target_count=quota,
            train_hashes=train_hashes,
            bench_hashes=bench_hashes,
            used_hashes=used_hashes,
            rng=rng,
        )
        (out_dir / f"{sname}_extracted.json").write_text(json.dumps(ext_p), encoding="utf-8")
        (out_dir / f"{sname}_gt.json").write_text(json.dumps(gt_p), encoding="utf-8")
        splits_spec.append(
            {
                "name": sname,
                "extracted": f"{sname}_extracted.json",
                "ground_truth": f"{sname}_gt.json",
                "rva_map": r_map,
            }
        )
        stats_splits[sname] = meta

    # Verify zero overlap between newly sampled non-v3 splits and train_hashes, and zero overlap
    # across ALL splits vs benchmark hashes.
    train_overlap = 0
    bench_overlap = 0
    for sp in splits_spec:
        ext = json.loads((out_dir / sp["extracted"]).read_text(encoding="utf-8"))
        for fn_d in ext["functions"]:
            sha = hashlib.sha256((fn_d.get("code") or "").encode("utf-8")).hexdigest()
            if sha in bench_hashes:
                bench_overlap += 1
            if not sp["name"].startswith("calib_pugixml_") and sha in train_hashes:
                train_overlap += 1

    if bench_overlap > 0 or train_overlap > 0:
        raise RuntimeError(f"Leakage check failed: bench={bench_overlap}, train={train_overlap}")

    manifest_out = {"name": "val_calib_multiarch_bench", "splits": splits_spec}
    (out_dir / "manifest.json").write_text(json.dumps(manifest_out, indent=2), encoding="utf-8")
    summary = {
        "total_functions": sum(
            m["count"] for m in stats_splits.values()
        ),
        "bench_overlap": bench_overlap,
        "train_overlap_non_valcalib": train_overlap,
        "splits": stats_splits,
    }
    (out_dir / "calib_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
