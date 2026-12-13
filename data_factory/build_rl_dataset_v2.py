"""Build multi-arch TypePatch v2.0 Cooldown + RLCR/GRPO datasets across 8 buckets (0 CUs)."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_factory.build_rl_dataset import (  # noqa: E402
    _audit_sft_records,
    _category_of,
    _classify_unobs_ptr,
    _has_forbidden_text,
    _load_all_excluded_hashes,
    _prune_gt_structs,
    _reservoir_add,
    _select_bucket_mix,
    _strip_rl_fields,
)
from data_factory.synthesize_expansion import _load_benchmark_symbols  # noqa: E402
from data_factory.synthesize_sft import (  # noqa: E402
    EXCLUDED_TRAIN_REPOS,
    _ghidra_addr_to_rva,
    synthesize_function_target,
)
from data_factory.synthesize_v2_dataset import _collect_manifest_entries  # noqa: E402
from serving.schema import FunctionInput, format_function_prompt  # noqa: E402

V2_BUCKETS = ("x64", "x86_32", "arm64", "arm32", "mips32", "ppc32", "riscv", "rust")
DEFAULT_OUT_DIR = REPO_ROOT / "runs" / "phase8_v2" / "grpo_colab"
PROMPTS_V2_PATH = REPO_ROOT / "tools" / "sft_dataset_v2" / "prompts.json"
HF_REPO_ID = os.environ.get("TYPEPATCH_HF_REPO", "Elfonie/typepatch-lfm3-1.7b-v2")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while blk := fh.read(8 * 1024 * 1024):
            h.update(blk)
    return h.hexdigest()


def _load_v2_exclusions() -> tuple[set[str], set[str], set[str]]:
    """Return (raw_code_hashes, norm_code_hashes, bench_symbols) across all benchmarks."""
    raw_hashes = set(_load_all_excluded_hashes())
    norm_hashes: set[str] = set()
    bench_syms = set(_load_benchmark_symbols())
    bench_root = REPO_ROOT / "benchmarks"
    if bench_root.exists():
        for ext_p in bench_root.rglob("*extracted*.json"):
            try:
                data = json.loads(ext_p.read_text(encoding="utf-8"))
            except Exception:
                continue
            for fn in data.get("functions") or []:
                code = str(fn.get("code") or "")
                if code:
                    raw_hashes.add(hashlib.sha256(code.encode("utf-8")).hexdigest())
                    norm = re.sub(r"\s+", " ", code).strip()
                    norm_hashes.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
        for gt_p in bench_root.rglob("*.json"):
            if "extracted" in gt_p.name or gt_p.name == "manifest.json":
                continue
            try:
                data = json.loads(gt_p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(data, dict) or "functions" not in data:
                continue
            for gf in data.get("functions") or []:
                sym = str(gf.get("demangled_name") or gf.get("name") or "")
                if sym:
                    bench_syms.add(sym)
    return raw_hashes, norm_hashes, bench_syms


def _collect_v2_pools(
    *,
    raw_hashes: set[str],
    norm_hashes: set[str],
    bench_syms: set[str],
    seed: int,
    max_prompt_chars: int = 5200,
    max_target_chars: int = 1800,
    pool_cap_per_cat: int = 2400,
) -> tuple[dict[str, dict[str, list[dict[str, Any]]]], Counter[str]]:
    """Scan all 3 v2 corpus manifests into bounded 8-bucket pools with v2 evidence tags."""
    rng = random.Random(seed)
    stats: Counter[str] = Counter()
    pools: dict[str, dict[str, list[dict[str, Any]]]] = {
        b: {c: [] for c in ("obs_vtbl", "obs_ptr", "unobs_ptr", "scalar")} for b in V2_BUCKETS
    }
    seen_cnt: dict[tuple[str, str], int] = defaultdict(int)
    seen_shas: set[str] = set()

    entries = _collect_manifest_entries()
    for idx, entry in enumerate(entries, start=1):
        bucket = str(entry.get("bucket") or "x64")
        if bucket not in V2_BUCKETS:
            continue
        repo = str(entry.get("repo") or "")
        if repo.lower() in EXCLUDED_TRAIN_REPOS or entry.get("split_role") == "val_calib":
            stats["skipped_excluded"] += 1
            continue
        lang = str(entry.get("lang") or "cpp")
        opt = str(entry.get("opt") or "O2")
        target_name = str(entry.get("target") or "")
        ext_p = Path(entry["ext_json"])
        gt_p = Path(entry["gt_json"])
        if not ext_p.is_file() or not gt_p.is_file():
            stats["skipped_missing_json"] += 1
            continue

        ext_data = json.loads(ext_p.read_text(encoding="utf-8"))
        gt_data = json.loads(gt_p.read_text(encoding="utf-8"))
        abi = str(ext_data.get("abi") or gt_data.get("abi") or "sysv")
        bitness = int(ext_data.get("bitness") or gt_data.get("bitness") or 64)
        gt_structs = gt_data.get("structs") or {}
        gt_by_rva = {
            str(g.get("rva")).lower(): g for g in gt_data.get("functions", []) if g.get("rva")
        }

        for fn_d in ext_data.get("functions", []):
            code = fn_d.get("code") or ""
            if not code or len(code) > max_prompt_chars:
                stats["skipped_code_len"] += 1
                continue
            raw_sha = hashlib.sha256(code.encode("utf-8")).hexdigest()
            norm_sha = hashlib.sha256(re.sub(r"\s+", " ", code).strip().encode("utf-8")).hexdigest()
            if raw_sha in raw_hashes or norm_sha in norm_hashes:
                stats["skipped_bench_hash"] += 1
                continue
            if raw_sha in seen_shas:
                stats["skipped_dup_hash"] += 1
                continue

            rva = (_ghidra_addr_to_rva(fn_d.get("addr"), gt_data) or "").lower()
            if not rva or rva not in gt_by_rva:
                stats["skipped_unmatched_rva"] += 1
                continue
            gt_fn = gt_by_rva[rva]

            gt_sym = str(gt_fn.get("demangled_name") or gt_fn.get("name") or "")
            if gt_sym and gt_sym in bench_syms:
                stats["skipped_bench_sym"] += 1
                continue
            if _has_forbidden_text(code, gt_fn, fn_d, is_rust=(lang == "rust")):
                stats["skipped_forbidden"] += 1
                continue

            try:
                fn = FunctionInput(**fn_d)
            except Exception:
                stats["skipped_bad_fn"] += 1
                continue

            target = synthesize_function_target(
                fn, gt_fn, gt_structs, abi, bitness, observability_filter=True
            )
            if target is None:
                stats["skipped_synth_none"] += 1
                continue

            prompt = format_function_prompt(fn, include_hints=True)
            if len(prompt) > max_prompt_chars:
                stats["skipped_prompt_len"] += 1
                continue
            target_json = json.dumps(target, ensure_ascii=False, separators=(",", ":"))
            if len(target_json) > max_target_chars:
                stats["skipped_target_len"] += 1
                continue

            seen_shas.add(raw_sha)
            fields = [f for s in target.get("structs", []) for f in s.get("fields", [])]
            has_vtbl = any(f.get("kind") == "vtbl" for f in fields)
            has_ptr = any(f.get("kind") == "ptr" for f in fields)
            has_unobs = _classify_unobs_ptr(fn, gt_fn, gt_structs, target)
            cat = _category_of(has_vtbl, has_ptr, has_unobs)
            stats[f"valid_{bucket}_{cat}"] += 1

            seen_cnt[(bucket, cat)] += 1
            pool = pools[bucket][cat]
            keep = (
                len(pool) < pool_cap_per_cat
                or rng.randrange(seen_cnt[(bucket, cat)]) < pool_cap_per_cat
            )
            if keep:
                rec = {
                    "bucket": bucket,
                    "repo": repo,
                    "lang": lang,
                    "opt": opt,
                    "target": target_name,
                    "abi": abi,
                    "bitness": bitness,
                    "addr": fn.addr,
                    "rva": rva,
                    "code_sha256": raw_sha,
                    "norm_sha256": norm_sha,
                    "category": cat,
                    "prompt": prompt,
                    "target_json": target_json,
                    "fn_input": fn.model_dump(by_alias=True),
                    "gt_fn": gt_fn,
                    "gt_structs": _prune_gt_structs(fn, gt_fn, gt_structs),
                }
                _reservoir_add(pool, seen_cnt[(bucket, cat)], rec, pool_cap_per_cat, rng)

        if idx % 50 == 0 or idx == len(entries):
            print(f"[build_rl_v2] Scanned {idx}/{len(entries)} targets...", flush=True)

    return pools, stats


def _top_up_bucket(
    chosen: list[dict[str, Any]],
    pool_by_cat: dict[str, list[dict[str, Any]]],
    target_n: int,
    excluded_shas: set[str],
    rng: random.Random,
) -> list[dict[str, Any]]:
    have = {r["code_sha256"] for r in chosen} | excluded_shas
    if len(chosen) >= target_n:
        return chosen[:target_n]
    for cat in ("obs_ptr", "obs_vtbl", "unobs_ptr", "scalar"):
        items = list(pool_by_cat.get(cat, []))
        rng.shuffle(items)
        for item in items:
            if len(chosen) >= target_n:
                return chosen
            sha = item["code_sha256"]
            if sha not in have:
                have.add(sha)
                chosen.append(item)
    return chosen


def _filter_pool_excluding(
    pool_by_cat: dict[str, list[dict[str, Any]]],
    excluded_shas: set[str],
) -> dict[str, list[dict[str, Any]]]:
    return {
        cat: [r for r in items if r["code_sha256"] not in excluded_shas]
        for cat, items in pool_by_cat.items()
    }


def _push_to_hf(out_dir: Path, files: list[tuple[str, Path]]) -> None:
    from huggingface_hub import CommitOperationAdd, HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        token_file = os.environ.get("HF_TOKEN_FILE")
        if token_file and Path(token_file).is_file():
            token = Path(token_file).read_text(encoding="utf-8").strip()
    if not token:
        raise RuntimeError("Set HF_TOKEN or HF_TOKEN_FILE to push dataset artifacts")
    api = HfApi(token=token)
    ops = [
        CommitOperationAdd(path_in_repo=f"datasets/v2_grpo/{remote_name}", path_or_fileobj=str(p))
        for remote_name, p in files
    ]
    api.create_commit(
        repo_id=HF_REPO_ID,
        repo_type="model",
        operations=ops,
        commit_message="Stage TypePatch v2.0 multi-arch GRPO and cooldown datasets",
    )
    print(f"[build_rl_v2] HF_GRPO_DATASET_STAGE_OK files={len(ops)}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build TypePatch v2 multi-arch RL/warmup datasets."
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--push-hf", action="store_true")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_hashes, norm_hashes, bench_syms = _load_v2_exclusions()
    print(
        f"[build_rl_v2] Loaded {len(raw_hashes)} raw + {len(norm_hashes)} norm excluded hashes, "
        f"{len(bench_syms)} benchmark symbols.",
        flush=True,
    )

    pools, scan_stats = _collect_v2_pools(
        raw_hashes=raw_hashes,
        norm_hashes=norm_hashes,
        bench_syms=bench_syms,
        seed=args.seed,
    )

    # 1. Draw rl_val_v2 FIRST (160 total: 20 per bucket across all 8 buckets).
    val_quotas = {"obs_vtbl": 6, "obs_ptr": 8, "unobs_ptr": 3, "scalar": 3}
    val_records: list[dict[str, Any]] = []
    for bucket in V2_BUCKETS:
        picked = _select_bucket_mix(pools[bucket], val_quotas, rng=rng)
        picked = _top_up_bucket(picked, pools[bucket], 20, set(), rng)
        val_records.extend(picked)
    rng.shuffle(val_records)
    val_shas = {r["code_sha256"] for r in val_records}

    # 2. Draw warmup_sft_v2 (8,000 total: 2,400 x64 + 800/bucket), disjoint from val.
    warmup_records_full: list[dict[str, Any]] = []
    for bucket in V2_BUCKETS:
        avail = _filter_pool_excluding(pools[bucket], val_shas)
        if bucket == "x64":
            q = {"obs_vtbl": 720, "obs_ptr": 960, "unobs_ptr": 360, "scalar": 360}
            target_n = 2400
        else:
            q = {"obs_vtbl": 240, "obs_ptr": 320, "unobs_ptr": 120, "scalar": 120}
            target_n = 800
        picked = _select_bucket_mix(avail, q, rng=rng)
        picked = _top_up_bucket(picked, avail, target_n, val_shas, rng)
        warmup_records_full.extend(picked)
    fn_lookup = {r["code_sha256"]: r["fn_input"] for r in warmup_records_full}
    warmup_records = [_strip_rl_fields(r) for r in warmup_records_full]
    rng.shuffle(warmup_records)

    audit_res = _audit_sft_records(warmup_records[:1200], fn_lookup)
    if audit_res["failed"] > 0:
        raise RuntimeError(f"Warmup SFT v2 audit failed: {audit_res}")

    # 3. Draw rl_prompts_v2 (3,200 total: 400/bucket), disjoint from val.
    warmup_shas = {r["code_sha256"] for r in warmup_records}
    rl_quotas = {"obs_vtbl": 120, "obs_ptr": 180, "unobs_ptr": 60, "scalar": 40}
    rl_records: list[dict[str, Any]] = []
    for bucket in V2_BUCKETS:
        avail_disjoint = _filter_pool_excluding(pools[bucket], val_shas | warmup_shas)
        picked = _select_bucket_mix(avail_disjoint, rl_quotas, rng=rng)
        if len(picked) < 400:
            picked = _top_up_bucket(picked, avail_disjoint, 400, val_shas, rng)
        if len(picked) < 400:
            avail_non_val = _filter_pool_excluding(pools[bucket], val_shas)
            picked = _top_up_bucket(picked, avail_non_val, 400, val_shas, rng)
        if len(picked) < 100:
            raise RuntimeError(f"Bucket {bucket} too small for RL prompts: {len(picked)}")
        rl_records.extend(picked)
    rng.shuffle(rl_records)

    # Zero-leak and val-disjoint assertions.
    leaks = 0
    val_overlap = 0
    for rec in warmup_records + rl_records:
        if rec["code_sha256"] in raw_hashes or rec.get("norm_sha256") in norm_hashes:
            leaks += 1
        if rec["repo"].lower() in EXCLUDED_TRAIN_REPOS:
            leaks += 1
        if rec["code_sha256"] in val_shas:
            val_overlap += 1
    if leaks > 0 or val_overlap > 0:
        raise RuntimeError(f"Leak/overlap failure: leaks={leaks}, val_overlap={val_overlap}")

    warmup_path = out_dir / "warmup_sft_v2.jsonl.gz"
    rl_prompts_path = out_dir / "rl_prompts_v2.jsonl.gz"
    rl_val_path = out_dir / "rl_val_v2.jsonl"
    stats_path = out_dir / "grpo_v2_stats.json"
    sha_path = out_dir / "grpo_v2_sha256.json"

    with gzip.open(warmup_path, "wt", encoding="utf-8") as fh:
        for rec in warmup_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with gzip.open(rl_prompts_path, "wt", encoding="utf-8") as fh:
        for rec in rl_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with rl_val_path.open("w", encoding="utf-8") as fh:
        for rec in val_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    manifest = {
        name: {"sha256": _sha256_file(p), "bytes": p.stat().st_size}
        for name, p in (
            ("warmup_sft_v2.jsonl.gz", warmup_path),
            ("rl_prompts_v2.jsonl.gz", rl_prompts_path),
            ("rl_val_v2.jsonl", rl_val_path),
            ("prompts.json", PROMPTS_V2_PATH),
        )
    }
    sha_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    stats_payload = {
        "warmup_sft_v2": {
            "count": len(warmup_records),
            "by_bucket": dict(Counter(r["bucket"] for r in warmup_records)),
            "by_category": dict(Counter(r["category"] for r in warmup_records)),
            "audit": audit_res,
        },
        "rl_prompts_v2": {
            "count": len(rl_records),
            "by_bucket": dict(Counter(r["bucket"] for r in rl_records)),
            "by_category": dict(Counter(r["category"] for r in rl_records)),
        },
        "rl_val_v2": {
            "count": len(val_records),
            "by_bucket": dict(Counter(r["bucket"] for r in val_records)),
            "by_category": dict(Counter(r["category"] for r in val_records)),
        },
        "scan_summary": dict(scan_stats),
        "leaks_detected": leaks,
        "val_overlap": val_overlap,
    }
    stats_path.write_text(json.dumps(stats_payload, indent=2), encoding="utf-8")
    print(json.dumps(stats_payload, indent=2), flush=True)

    if args.push_hf:
        _push_to_hf(
            out_dir,
            [
                ("warmup_sft_v2.jsonl.gz", warmup_path),
                ("rl_prompts_v2.jsonl.gz", rl_prompts_path),
                ("rl_val_v2.jsonl", rl_val_path),
                ("prompts.json", PROMPTS_V2_PATH),
                ("grpo_v2_sha256.json", sha_path),
            ],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
