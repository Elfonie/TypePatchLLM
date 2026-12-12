"""Curate Phase 4 RLCR/GRPO warmup SFT, RL prompt pool, and RL validation set (0 Colab CUs)."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from data_factory.build_expansion_corpus import EXPANSION_BUILD_DIR, rust_crate_root
from data_factory.synthesize_expansion import (
    EXTRA_RUST_FORBIDDEN,
    _load_benchmark_symbols,
    _load_val_calib_hashes,
)
from data_factory.synthesize_sft import (
    C_LANG_REPOS,
    CORPUS_BUILD_DIR,
    EXCLUDED_TRAIN_REPOS,
    FORBIDDEN_TRAIN_SUBSTRS,
    _ghidra_addr_to_rva,
    _load_benchmark_code_hashes,
    compute_field_observability,
    synthesize_function_target,
)
from eval.scorer import (
    _gt_field_by_offset,
    _gt_field_lookup,
    _validate_patch_c_syntax,
    match_bases_to_gt,
)
from serving.client import LlamaServerBackend
from serving.schema import FunctionInput, TypePatchOutput, format_function_prompt, validate_patch
from train.grpo_rewards import RewardConfig, compute_patch_reward

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "runs" / "phase4_grpo"
VAL_CALIB_BENCH_DIR = REPO_ROOT / "tools" / "sft_dataset_v3" / "val_calib_bench"
BUCKETS = ("x64", "x86_32", "arm64", "arm32", "rust")


def _load_all_excluded_hashes() -> set[str]:
    hashes = set(_load_benchmark_code_hashes()) | set(_load_val_calib_hashes())
    bench_root = REPO_ROOT / "benchmarks"
    if bench_root.exists():
        for ext_path in bench_root.rglob("*extracted*.json"):
            try:
                data = json.loads(ext_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            for fn in data.get("functions", []):
                code = fn.get("code") or ""
                if code:
                    hashes.add(hashlib.sha256(code.encode("utf-8")).hexdigest())
    return hashes


def _prune_gt_structs(
    fn: FunctionInput,
    gt_fn: dict[str, Any],
    gt_structs: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Keep only matched/param GT structs and 1-hop pointer targets for compact RL storage."""
    needed: set[str] = {
        str(gp["points_to_struct"])
        for gp in (gt_fn.get("params") or [])
        if gp.get("points_to_struct") and gp["points_to_struct"] in gt_structs
    }
    matches = match_bases_to_gt(fn, gt_fn, gt_structs)
    for _, (gp, gt_st) in matches.items():
        if gp.get("points_to_struct"):
            needed.add(str(gp["points_to_struct"]))
        if isinstance(gt_st.get("name"), str) and gt_st["name"] in gt_structs:
            needed.add(gt_st["name"])
    for st_name in list(needed):
        st = gt_structs.get(st_name)
        if not st:
            continue
        for fld in st.get("flat_fields") or st.get("fields") or []:
            pt = fld.get("ptr_to")
            if isinstance(pt, str) and pt in gt_structs:
                needed.add(pt)
    return {name: gt_structs[name] for name in sorted(needed) if name in gt_structs}


def _has_forbidden_text(
    text: str,
    gt_fn: dict[str, Any],
    fn_d: dict[str, Any],
    *,
    is_rust: bool,
) -> bool:
    bad_substrs = list(FORBIDDEN_TRAIN_SUBSTRS)
    if is_rust:
        bad_substrs.extend(EXTRA_RUST_FORBIDDEN)
    haystack = " ".join(
        [
            text,
            str(gt_fn.get("name") or ""),
            str(gt_fn.get("demangled_name") or ""),
            str(fn_d.get("name") or ""),
        ]
    ).lower()
    return any(s in haystack for s in bad_substrs)


def _classify_unobs_ptr(
    fn: FunctionInput,
    gt_fn: dict[str, Any],
    gt_structs: dict[str, dict[str, Any]],
    target: dict[str, Any],
) -> bool:
    """Return True if GT has a ptr/vtbl field at an accessed offset that obs_filter downgraded."""
    obs_map = compute_field_observability(fn)
    matches = match_bases_to_gt(fn, gt_fn, gt_structs)
    pred_kinds = {
        (sp["base"], fld["off"].lower()): fld["kind"]
        for sp in target.get("structs", [])
        for fld in sp.get("fields", [])
    }
    for base_id, (_, gt_st) in matches.items():
        exact_lk = _gt_field_lookup(gt_st)
        by_off_lk = _gt_field_by_offset(gt_st)
        for acc in fn.accesses:
            if acc.base != base_id:
                continue
            gt_fld = exact_lk.get((acc.offset, acc.size))
            if gt_fld is None and acc.offset in by_off_lk:
                gt_fld = by_off_lk[acc.offset][0]
            if not gt_fld:
                continue
            gt_kind = str(gt_fld.get("kind") or "data")
            if gt_kind not in ("ptr", "vtbl"):
                continue
            obs = obs_map.get((base_id, acc.offset), {})
            pred_k = pred_kinds.get((base_id, f"0x{acc.offset:x}"))
            if (
                pred_k == "data"
                and not obs.get("has_deref_chain")
                and not obs.get("has_vtable_call")
            ):
                return True
    return False


def _category_of(has_vtbl: bool, has_ptr: bool, has_unobs_ptr: bool) -> str:
    if has_vtbl:
        return "obs_vtbl"
    if has_ptr:
        return "obs_ptr"
    if has_unobs_ptr:
        return "unobs_ptr"
    return "scalar"


def _reservoir_add(
    pool: list[dict[str, Any]],
    seen_count: int,
    item: dict[str, Any],
    cap: int,
    rng: random.Random,
) -> None:
    if len(pool) < cap:
        pool.append(item)
        return
    idx = rng.randrange(seen_count)
    if idx < cap:
        pool[idx] = item


def _load_manifest_entries() -> list[dict[str, Any]]:
    x64_manifest = json.loads(
        (CORPUS_BUILD_DIR / "corpus_manifest.json").read_text(encoding="utf-8")
    )
    exp_manifest = json.loads(
        (EXPANSION_BUILD_DIR / "corpus_manifest.json").read_text(encoding="utf-8")
    )

    entries: list[dict[str, Any]] = []
    for entry in x64_manifest.get("entries", []):
        if entry.get("split_role") != "train":
            continue
        item = dict(entry)
        item["bucket"] = "x64"
        item["check_forbidden"] = False
        entries.append(item)

    for target_entry in exp_manifest.get("targets", []):
        item = dict(target_entry)
        item["check_forbidden"] = True
        entries.append(item)
    return entries


def _collect_pools(
    *,
    excluded_hashes: set[str],
    bench_syms: set[str],
    seed: int,
    max_prompt_chars: int = 5800,
    max_target_chars: int = 2000,
) -> tuple[
    dict[str, dict[str, list[dict[str, Any]]]],
    dict[str, dict[str, list[dict[str, Any]]]],
    Counter[str],
]:
    """Scan manifests once into bounded reservoir pools for SFT warmup and RL prompts."""
    rng = random.Random(seed)
    stats: Counter[str] = Counter()

    sft_caps = {"obs_vtbl": 5000, "obs_ptr": 5000, "unobs_ptr": 2200, "scalar": 2200}
    rl_caps = {"obs_vtbl": 2000, "obs_ptr": 1200, "unobs_ptr": 500, "scalar": 400}

    sft_pools: dict[str, dict[str, list[dict[str, Any]]]] = {
        b: {k: [] for k in sft_caps} for b in BUCKETS
    }
    rl_pools: dict[str, dict[str, list[dict[str, Any]]]] = {
        b: {k: [] for k in rl_caps} for b in BUCKETS
    }
    sft_seen: dict[tuple[str, str], int] = defaultdict(int)
    rl_seen: dict[tuple[str, str], int] = defaultdict(int)
    seen_code_hashes: set[str] = set()

    entries = _load_manifest_entries()
    for idx, entry in enumerate(entries, start=1):
        bucket = str(entry.get("bucket") or "x64")
        if bucket not in BUCKETS:
            continue
        repo = str(entry.get("repo") or "")
        if repo.lower() in EXCLUDED_TRAIN_REPOS:
            stats["skipped_excluded_repo"] += 1
            continue
        lang = str(entry.get("lang") or ("c" if repo in C_LANG_REPOS else "cpp"))
        if bucket == "rust" or rust_crate_root(repo):
            lang = "rust"
        opt = str(entry.get("opt") or "O2")
        target_name = str(entry.get("target") or "")
        ext_path = Path(entry["ext_json"])
        gt_path = Path(entry["gt_json"])
        if not ext_path.exists() or not gt_path.exists():
            stats["skipped_missing_json"] += 1
            continue

        ext_data = json.loads(ext_path.read_text(encoding="utf-8"))
        gt_data = json.loads(gt_path.read_text(encoding="utf-8"))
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
            code_sha = hashlib.sha256(code.encode("utf-8")).hexdigest()
            if code_sha in excluded_hashes:
                stats["skipped_bench_hash"] += 1
                continue
            if code_sha in seen_code_hashes:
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
            if entry.get("check_forbidden") and _has_forbidden_text(
                code, gt_fn, fn_d, is_rust=(lang == "rust")
            ):
                stats["skipped_forbidden_substr"] += 1
                continue

            try:
                fn = FunctionInput(**fn_d)
            except Exception:
                stats["skipped_bad_fn_input"] += 1
                continue

            target = synthesize_function_target(
                fn, gt_fn, gt_structs, abi, bitness, observability_filter=True
            )
            if target is None:
                stats["skipped_synth_none"] += 1
                continue

            prompt = format_function_prompt(fn)
            if len(prompt) > max_prompt_chars:
                stats["skipped_prompt_len"] += 1
                continue
            target_json = json.dumps(target, ensure_ascii=False, separators=(",", ":"))
            if len(target_json) > max_target_chars:
                stats["skipped_target_len"] += 1
                continue

            seen_code_hashes.add(code_sha)
            fields = [f for s in target.get("structs", []) for f in s.get("fields", [])]
            has_vtbl = any(f.get("kind") == "vtbl" for f in fields)
            has_ptr = any(f.get("kind") == "ptr" for f in fields)
            has_unobs_ptr = _classify_unobs_ptr(fn, gt_fn, gt_structs, target)
            cat = _category_of(has_vtbl, has_ptr, has_unobs_ptr)
            stats[f"valid_{bucket}_{cat}"] += 1

            sft_rec = {
                "bucket": bucket,
                "repo": repo,
                "lang": lang,
                "opt": opt,
                "target": target_name,
                "abi": abi,
                "bitness": bitness,
                "addr": fn.addr,
                "rva": rva,
                "code_sha256": code_sha,
                "has_accesses": bool(fn.accesses),
                "has_this": bool(target.get("sig", {}).get("has_this")),
                "has_vtbl": has_vtbl,
                "has_ptr": has_ptr,
                "has_unobs_ptr": has_unobs_ptr,
                "category": cat,
                "prompt": prompt,
                "target_json": target_json,
            }
            sft_seen[(bucket, cat)] += 1
            _reservoir_add(
                sft_pools[bucket][cat],
                sft_seen[(bucket, cat)],
                sft_rec,
                sft_caps[cat],
                rng,
            )

            # RL prompts keep compact fn_input + gt_fn + pruned gt_structs.
            if len(prompt) <= 5500 and len(target_json) <= 1800 and (
                fn.accesses or opt in ("O2", "O3")
            ):
                rl_seen[(bucket, cat)] += 1
                pool_rl = rl_pools[bucket][cat]
                cap_rl = rl_caps[cat]
                should_add = len(pool_rl) < cap_rl or rng.randrange(rl_seen[(bucket, cat)]) < cap_rl
                if should_add:
                    pruned_structs = _prune_gt_structs(fn, gt_fn, gt_structs)
                    rl_rec = {
                        **sft_rec,
                        "mined_abstain": False,
                        "fn_input": fn.model_dump(by_alias=True),
                        "gt_fn": gt_fn,
                        "gt_structs": pruned_structs,
                    }
                    if len(pool_rl) < cap_rl:
                        pool_rl.append(rl_rec)
                    else:
                        pool_rl[rng.randrange(cap_rl)] = rl_rec

        if idx % 40 == 0 or idx == len(entries):
            print(f"[build_rl] Scanned {idx}/{len(entries)} manifest targets...", flush=True)

    return sft_pools, rl_pools, stats


def _mine_cooldown_abstentions(
    rl_pools: dict[str, dict[str, list[dict[str, Any]]]],
    *,
    server_url: str,
    mine_per_bucket: int,
    workers: int,
    seed: int,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Query Cooldown Q8_0 locally on observable ptr/vtbl candidates to mine abstentions."""
    rng = random.Random(seed + 101)
    candidates: list[dict[str, Any]] = []
    for bucket in BUCKETS:
        vtbls = list(rl_pools[bucket]["obs_vtbl"])
        ptrs = list(rl_pools[bucket]["obs_ptr"])
        # Prefer -O2/-O3 and multi-pointer / vtable candidates.
        vtbls.sort(key=lambda r: (r["opt"] not in ("O2", "O3"), len(r["prompt"])))
        ptrs.sort(
            key=lambda r: (
                r["opt"] not in ("O2", "O3"),
                -len(r["fn_input"].get("accesses") or []),
                len(r["prompt"]),
            )
        )
        rng.shuffle(ptrs[: min(len(ptrs), mine_per_bucket * 2)])
        picked = vtbls[: min(len(vtbls), max(40, mine_per_bucket // 3))]
        need_ptr = mine_per_bucket - len(picked)
        picked.extend(ptrs[:need_ptr])
        candidates.extend(picked)

    print(
        f"[build_rl] Mining Cooldown abstentions on {len(candidates)} "
        f"observable ptr/vtbl candidates via {server_url}...",
        flush=True,
    )
    backend = LlamaServerBackend(base_url=server_url, temperature=0.0, timeout_s=120.0)
    fns = [FunctionInput(**rec["fn_input"]) for rec in candidates]
    results = backend.infer_batch(fns, max_workers=workers)

    reward_cfg = RewardConfig(sig_weight=0.25)
    mined_stats: Counter[str] = Counter()
    mined_records: list[dict[str, Any]] = []
    for rec, fn, res in zip(candidates, fns, results, strict=True):
        bd = compute_patch_reward(
            fn,
            res.raw_json,
            rec["gt_fn"],
            rec["gt_structs"],
            abi=rec["abi"],
            bitness=rec["bitness"],
            config=reward_cfg,
        )
        mined_stats[f"mined_checked_{rec['bucket']}"] += 1
        c_abstain = bd.counts.get("conservative_abstain", 0)
        c_wrong = bd.counts.get("wrong_specific", 0)
        if not bd.valid or c_abstain > 0 or c_wrong > 0:
            rec["mined_abstain"] = True
            mined_records.append(rec)
            mined_stats[f"mined_hard_{rec['bucket']}"] += 1
            if c_abstain > 0:
                mined_stats[f"mined_conservative_abstain_{rec['bucket']}"] += 1
            if c_wrong > 0:
                mined_stats[f"mined_wrong_or_missed_{rec['bucket']}"] += 1
        else:
            mined_stats[f"mined_already_correct_{rec['bucket']}"] += 1

    print(
        f"[build_rl] Mining complete: {len(mined_records)}/{len(candidates)} "
        "flagged hard/abstention cases.",
        flush=True,
    )
    return mined_records, mined_stats


def _build_rl_val(
    *,
    target_total: int = 160,
    max_prompt_chars: int = 6500,
    max_target_chars: int = 1800,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = random.Random(seed + 7)
    manifest = json.loads((VAL_CALIB_BENCH_DIR / "manifest.json").read_text(encoding="utf-8"))
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for sp in manifest.get("splits", []):
        ext = json.loads((VAL_CALIB_BENCH_DIR / sp["extracted"]).read_text(encoding="utf-8"))
        gt = json.loads((VAL_CALIB_BENCH_DIR / sp["ground_truth"]).read_text(encoding="utf-8"))
        rva_map: dict[str, str] = sp.get("rva_map") or {}
        abi = str(ext.get("abi") or gt.get("abi") or "sysv")
        bitness = int(ext.get("bitness") or gt.get("bitness") or 64)
        gt_structs = gt.get("structs") or {}
        gt_by_rva = {
            str(g.get("rva")).lower(): g for g in gt.get("functions", []) if g.get("rva")
        }

        for fn_d in ext.get("functions", []):
            rva = (
                rva_map.get(fn_d.get("addr", ""))
                or _ghidra_addr_to_rva(fn_d.get("addr"), gt)
                or ""
            ).lower()
            gt_fn = gt_by_rva.get(rva)
            if not gt_fn:
                continue
            fn = FunctionInput(**fn_d)
            target = synthesize_function_target(
                fn, gt_fn, gt_structs, abi, bitness, observability_filter=True
            )
            if target is None:
                continue
            prompt = format_function_prompt(fn)
            target_json = json.dumps(target, ensure_ascii=False, separators=(",", ":"))
            if len(prompt) > max_prompt_chars or len(target_json) > max_target_chars:
                continue
            fields = [f for s in target.get("structs", []) for f in s.get("fields", [])]
            has_vtbl = any(f.get("kind") == "vtbl" for f in fields)
            has_ptr = any(f.get("kind") == "ptr" for f in fields)
            has_unobs_ptr = _classify_unobs_ptr(fn, gt_fn, gt_structs, target)
            cat = _category_of(has_vtbl, has_ptr, has_unobs_ptr)
            code_sha = hashlib.sha256((fn.code or "").encode("utf-8")).hexdigest()
            pruned_structs = _prune_gt_structs(fn, gt_fn, gt_structs)
            by_cat[cat].append(
                {
                    "bucket": "val_calib",
                    "repo": "pugixml",
                    "lang": "cpp",
                    "opt": "O2",
                    "target": sp["name"],
                    "abi": abi,
                    "bitness": bitness,
                    "addr": fn.addr,
                    "rva": rva,
                    "code_sha256": code_sha,
                    "has_accesses": bool(fn.accesses),
                    "has_this": bool(target.get("sig", {}).get("has_this")),
                    "has_vtbl": has_vtbl,
                    "has_ptr": has_ptr,
                    "has_unobs_ptr": has_unobs_ptr,
                    "category": cat,
                    "prompt": prompt,
                    "target_json": target_json,
                    "fn_input": fn.model_dump(by_alias=True),
                    "gt_fn": gt_fn,
                    "gt_structs": pruned_structs,
                }
            )

    selected: list[dict[str, Any]] = []
    # Keep all observable vtable cases + balanced ptr/unobs_ptr/scalar up to target_total.
    vtbls = list(by_cat["obs_vtbl"])
    rng.shuffle(vtbls)
    selected.extend(vtbls[: min(len(vtbls), 31)])

    ptrs = list(by_cat["obs_ptr"])
    rng.shuffle(ptrs)
    take_ptr = min(len(ptrs), 85)
    selected.extend(ptrs[:take_ptr])

    rem = target_total - len(selected)
    unobs = list(by_cat["unobs_ptr"])
    scalars = list(by_cat["scalar"])
    rng.shuffle(unobs)
    rng.shuffle(scalars)
    take_unobs = min(len(unobs), rem // 2)
    selected.extend(unobs[:take_unobs])
    rem -= take_unobs
    selected.extend(scalars[:rem])

    if len(selected) < target_total:
        leftovers = ptrs[take_ptr:] + unobs[take_unobs:] + scalars[rem:]
        selected.extend(leftovers[: target_total - len(selected)])

    rng.shuffle(selected)
    return selected[:target_total]


def _audit_sft_records(
    records: list[dict[str, Any]], fn_lookup: dict[str, dict[str, Any]]
) -> dict[str, int]:
    """Validate 100% schema/C-syntax on sampled warmup SFT records."""
    ok = 0
    failed = 0
    for rec in records:
        try:
            patch = TypePatchOutput.model_validate_json(rec["target_json"])
            c_errs = _validate_patch_c_syntax(patch)
            if c_errs:
                failed += 1
                continue
            fn_d = fn_lookup.get(rec["code_sha256"])
            if fn_d is not None:
                v_errs = validate_patch(FunctionInput(**fn_d), patch)
                if v_errs:
                    failed += 1
                    continue
            ok += 1
        except Exception:
            failed += 1
    return {"checked": len(records), "passed": ok, "failed": failed}


def _strip_rl_fields(rec: dict[str, Any]) -> dict[str, Any]:
    return {
        k: v
        for k, v in rec.items()
        if k not in ("fn_input", "gt_fn", "gt_structs", "mined_abstain")
    }


def _select_bucket_mix(
    pool_by_cat: dict[str, list[dict[str, Any]]],
    quotas: dict[str, int],
    *,
    rng: random.Random,
    priority_hashes: set[str] | None = None,
    mined_by_hash: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    chosen: list[dict[str, Any]] = []
    seen_sha: set[str] = set()
    p_set = priority_hashes or set()

    # For RL/warmup, seed mined abstentions first in obs_vtbl and obs_ptr.
    for cat, quota in quotas.items():
        items = list(pool_by_cat.get(cat, []))
        rng.shuffle(items)
        # Stable sort puts mined hard cases first within the randomized order.
        items.sort(key=lambda r: (0 if r["code_sha256"] in p_set else 1))
        taken = 0
        for item in items:
            if taken >= quota:
                break
            sha = item["code_sha256"]
            if sha in seen_sha:
                continue
            if mined_by_hash and sha in mined_by_hash:
                item = mined_by_hash[sha]
            seen_sha.add(sha)
            chosen.append(item)
            taken += 1
    return chosen


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Phase 4 RLCR/GRPO datasets.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--server-url", type=str, default="http://127.0.0.1:8080")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mine-per-bucket", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    excluded_hashes = _load_all_excluded_hashes()
    bench_syms = _load_benchmark_symbols()
    print(
        f"[build_rl] Loaded {len(excluded_hashes)} excluded code hashes "
        f"and {len(bench_syms)} benchmark symbols.",
        flush=True,
    )

    sft_pools, rl_pools, scan_stats = _collect_pools(
        excluded_hashes=excluded_hashes,
        bench_syms=bench_syms,
        seed=args.seed,
    )

    mined_records, mined_stats = _mine_cooldown_abstentions(
        rl_pools,
        server_url=args.server_url,
        mine_per_bucket=args.mine_per_bucket,
        workers=args.workers,
        seed=args.seed,
    )
    mined_by_hash = {r["code_sha256"]: r for r in mined_records}
    mined_hashes = set(mined_by_hash.keys())
    fn_lookup = {
        r["code_sha256"]: r["fn_input"]
        for b in BUCKETS
        for cat in rl_pools[b]
        for r in rl_pools[b][cat]
    }

    # Build ~12,000 warmup SFT records: 6,000 x64 + 1,500 each of x86_32/arm64/arm32/rust.
    warmup_records: list[dict[str, Any]] = []
    warmup_mixes = {
        "x64": {"obs_vtbl": 1800, "obs_ptr": 2200, "unobs_ptr": 1100, "scalar": 900},
        "x86_32": {"obs_vtbl": 350, "obs_ptr": 600, "unobs_ptr": 280, "scalar": 270},
        "arm64": {"obs_vtbl": 350, "obs_ptr": 600, "unobs_ptr": 280, "scalar": 270},
        "arm32": {"obs_vtbl": 350, "obs_ptr": 600, "unobs_ptr": 280, "scalar": 270},
        "rust": {"obs_vtbl": 150, "obs_ptr": 750, "unobs_ptr": 300, "scalar": 300},
    }
    for bucket in BUCKETS:
        picked = _select_bucket_mix(
            sft_pools[bucket],
            warmup_mixes[bucket],
            rng=rng,
            priority_hashes=mined_hashes,
        )
        # Top up from remaining obs_ptr / scalar if any sub-category was short (e.g. rust obs_vtbl).
        target_n = 6000 if bucket == "x64" else 1500
        if len(picked) < target_n:
            have = {r["code_sha256"] for r in picked}
            extra_pool = (
                sft_pools[bucket]["obs_ptr"]
                + sft_pools[bucket]["unobs_ptr"]
                + sft_pools[bucket]["scalar"]
            )
            rng.shuffle(extra_pool)
            for item in extra_pool:
                if len(picked) >= target_n:
                    break
                if item["code_sha256"] not in have:
                    have.add(item["code_sha256"])
                    picked.append(item)
        warmup_records.extend([_strip_rl_fields(r) for r in picked])

    # Ensure every mined hard case also appears in warmup_sft for corrective SFT anchoring.
    warmup_shas = {r["code_sha256"] for r in warmup_records}
    for mr in mined_records:
        if mr["code_sha256"] not in warmup_shas and len(warmup_records) < 12600:
            warmup_records.append(_strip_rl_fields(mr))
            warmup_shas.add(mr["code_sha256"])
    rng.shuffle(warmup_records)

    # Audit >= 1000 warmup records (including all fn_lookup hits available).
    audit_sample = [r for r in warmup_records if r["code_sha256"] in fn_lookup][:600]
    audit_sample.extend(warmup_records[:400])
    audit_res = _audit_sft_records(audit_sample, fn_lookup)
    if audit_res["failed"] > 0:
        raise RuntimeError(f"Warmup SFT audit failed: {audit_res}")

    # Build ~3,200 balanced RL prompts across all 5 buckets (~640 each).
    rl_records: list[dict[str, Any]] = []
    rl_mix = {"obs_vtbl": 180, "obs_ptr": 300, "unobs_ptr": 90, "scalar": 70}
    for bucket in BUCKETS:
        picked = _select_bucket_mix(
            rl_pools[bucket],
            rl_mix,
            rng=rng,
            priority_hashes=mined_hashes,
            mined_by_hash=mined_by_hash,
        )
        if len(picked) < 640:
            have = {r["code_sha256"] for r in picked}
            extra = (
                rl_pools[bucket]["obs_ptr"]
                + rl_pools[bucket]["unobs_ptr"]
                + rl_pools[bucket]["scalar"]
            )
            rng.shuffle(extra)
            for item in extra:
                if len(picked) >= 640:
                    break
                if item["code_sha256"] not in have:
                    have.add(item["code_sha256"])
                    picked.append(mined_by_hash.get(item["code_sha256"], item))
        rl_records.extend(picked)
    rng.shuffle(rl_records)

    rl_val_records = _build_rl_val(target_total=160, seed=args.seed)

    # Zero-leak assertion across all outputs.
    leaks = 0
    for rec in warmup_records + rl_records:
        if rec["code_sha256"] in excluded_hashes:
            leaks += 1
        if rec["repo"].lower() in EXCLUDED_TRAIN_REPOS:
            leaks += 1
    if leaks > 0:
        raise RuntimeError(f"Benchmark/val_calib leak detected: {leaks} records")

    warmup_path = out_dir / "warmup_sft.jsonl.gz"
    rl_prompts_path = out_dir / "rl_prompts.jsonl.gz"
    rl_val_path = out_dir / "rl_val.jsonl"
    stats_path = out_dir / "rl_dataset_stats.json"

    with gzip.open(warmup_path, "wt", encoding="utf-8") as f:
        for rec in warmup_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with gzip.open(rl_prompts_path, "wt", encoding="utf-8") as f:
        for rec in rl_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with open(rl_val_path, "w", encoding="utf-8") as f:
        for rec in rl_val_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats_payload = {
        "warmup_sft": {
            "count": len(warmup_records),
            "by_bucket": dict(Counter(r["bucket"] for r in warmup_records)),
            "by_category": dict(Counter(r["category"] for r in warmup_records)),
            "bytes": warmup_path.stat().st_size,
            "audit": audit_res,
        },
        "rl_prompts": {
            "count": len(rl_records),
            "by_bucket": dict(Counter(r["bucket"] for r in rl_records)),
            "by_category": dict(Counter(r["category"] for r in rl_records)),
            "mined_abstain_count": sum(1 for r in rl_records if r.get("mined_abstain")),
            "bytes": rl_prompts_path.stat().st_size,
        },
        "rl_val": {
            "count": len(rl_val_records),
            "by_target": dict(Counter(r["target"] for r in rl_val_records)),
            "by_category": dict(Counter(r["category"] for r in rl_val_records)),
            "bytes": rl_val_path.stat().st_size,
        },
        "mining": dict(mined_stats),
        "scan_summary": dict(scan_stats),
        "leaks_detected": leaks,
    }
    stats_path.write_text(json.dumps(stats_payload, indent=2), encoding="utf-8")
    print(json.dumps(stats_payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
