"""Synthesize and audit the multi-arch + Rust expansion SFT dataset.

Reads tools/corpus_build_expansion/corpus_manifest.json, runs compiler-verified
target synthesis with observability_filter=True, enforces zero code-hash and
symbol overlap against all held-out benchmarks + val_calib, balances ~10k per
bucket (arm64, arm32, x86_32, rust -> ~40k total) with <=25% per-repo/crate cap
per bucket, and verifies 500 sampled records against dynamic JSON schema +
validate_patch + _validate_patch_c_syntax.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import jsonschema

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_factory.build_expansion_corpus import (  # noqa: E402
    EXPANSION_BUILD_DIR,
    rust_crate_root,
)
from data_factory.synthesize_sft import (  # noqa: E402
    BENCHMARK_DIRS,
    C_LANG_REPOS,
    EXCLUDED_TRAIN_REPOS,
    FORBIDDEN_TRAIN_SUBSTRS,
    _ghidra_addr_to_rva,
    _load_benchmark_code_hashes,
    _prioritize_bucket,
    synthesize_function_target,
)
from eval.scorer import _validate_patch_c_syntax  # noqa: E402
from serving.schema import (  # noqa: E402
    FunctionInput,
    TypePatchOutput,
    build_dynamic_json_schema,
    format_function_prompt,
    validate_patch,
)

DEFAULT_EXPANSION_OUT = REPO_ROOT / "tools" / "sft_dataset_expansion"
VAL_CALIB_PATH = REPO_ROOT / "tools" / "sft_dataset_v3" / "val_calib.jsonl"
V3_PROMPTS_PATH = REPO_ROOT / "tools" / "sft_dataset_v3" / "prompts.json"

EXTRA_RUST_FORBIDDEN = (
    "pulldown_cmark",
    "pulldown-cmark",
    "miniz_oxide",
    "miniz-oxide",
    "adler2",
    "unicase",
    "memchr::",
)


def _load_val_calib_hashes() -> set[str]:
    hashes: set[str] = set()
    if not VAL_CALIB_PATH.is_file():
        return hashes
    with VAL_CALIB_PATH.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            h = rec.get("code_sha256")
            if h:
                hashes.add(str(h))
    return hashes


def _load_benchmark_symbols() -> set[str]:
    """Collect demangled domain symbols from held-out benchmark GT files."""
    syms: set[str] = set()
    skip = {"main", "_start", ""}
    for root_dir in BENCHMARK_DIRS:
        if not root_dir.is_dir():
            continue
        for gt_path in root_dir.glob("*_ground_truth.json"):
            data = json.loads(gt_path.read_text(encoding="utf-8"))
            for fn in data.get("functions") or []:
                for key in ("demangled_name", "name"):
                    s = str(fn.get(key) or "").strip()
                    if s and s not in skip and not s.startswith(
                        ("std::", "core::", "alloc::", "__")
                    ):
                        syms.add(s)
    return syms


def _balance_bucket_records(
    recs: list[dict[str, Any]],
    target_n: int,
    max_repo_ratio: float,
    seed: int,
) -> list[dict[str, Any]]:
    """Select up to target_n prioritized records with <= max_repo_ratio per repo/crate."""
    if not recs or target_n <= 0:
        return []
    rng = random.Random(seed)
    ordered = _prioritize_bucket(recs, rng)
    cap = max(1, int(round(target_n * max_repo_ratio)))

    selected: list[dict[str, Any]] = []
    overflow: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()

    for r in ordered:
        repo = str(r["repo"])
        if counts[repo] < cap:
            selected.append(r)
            counts[repo] += 1
            if len(selected) >= target_n:
                break
        else:
            overflow.append(r)

    if len(selected) < target_n and overflow:
        # Strict cap check: only stop short unless we explicitly avoid blowing >25% cap.
        pass

    rng.shuffle(selected)
    return selected


def build_expansion_dataset(
    manifest_path: Path = EXPANSION_BUILD_DIR / "corpus_manifest.json",
    out_dir: Path = DEFAULT_EXPANSION_OUT,
    target_per_bucket: int = 10000,
    max_repo_ratio: float = 0.25,
    max_total_chars: int = 10000,
    audit_samples: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    bench_hashes = _load_benchmark_code_hashes()
    val_hashes = _load_val_calib_hashes()
    bench_syms = _load_benchmark_symbols()
    seen_hashes: set[str] = set()

    pools_by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    fn_lookup: dict[tuple[str, str], FunctionInput] = {}
    drop_reasons: Counter[str] = Counter()
    obs_stats = {"total_fields": 0, "downgraded_ptrs": 0, "masked_clue_free": 0}

    for entry in manifest.get("targets") or []:
        bucket = str(entry["bucket"])
        orig_repo = str(entry["repo"])
        opt_level = str(entry.get("opt") or "O2")
        target_kind = str(entry["target"])
        if orig_repo.lower() in EXCLUDED_TRAIN_REPOS:
            raise RuntimeError(f"Disjointness violation: {orig_repo} in expansion manifest!")

        gt_payload = json.loads(Path(entry["gt_json"]).read_text(encoding="utf-8"))
        ext_payload = json.loads(Path(entry["ext_json"]).read_text(encoding="utf-8"))
        abi = str(gt_payload["abi"])
        bitness = int(gt_payload["bitness"])
        gt_structs = dict(gt_payload.get("structs") or {})
        gt_fns_by_rva = {
            str(gf["rva"]).lower(): gf
            for gf in (gt_payload.get("functions") or [])
            if gf.get("rva")
        }

        lang = (
            "rust"
            if bucket == "rust"
            else ("c" if orig_repo.lower() in C_LANG_REPOS else "cpp")
        )

        for item in ext_payload.get("functions") or []:
            fn = FunctionInput.model_validate(item)
            if not fn.name.startswith("FUN_"):
                drop_reasons["non_fun_name"] += 1
                continue

            code_norm = re.sub(r"\s+", " ", fn.code).strip()
            chash = hashlib.sha256(code_norm.encode("utf-8")).hexdigest()
            if chash in bench_hashes:
                drop_reasons["benchmark_hash_overlap"] += 1
                continue
            if chash in val_hashes:
                drop_reasons["val_calib_hash_overlap"] += 1
                continue
            if chash in seen_hashes:
                drop_reasons["duplicate_code_hash"] += 1
                continue

            rva = _ghidra_addr_to_rva(fn.addr, gt_payload).lower()
            gt_fn = gt_fns_by_rva.get(rva)
            if gt_fn is None:
                drop_reasons["unaligned_rva"] += 1
                continue

            dm = str(gt_fn.get("demangled_name") or "").strip()
            raw_sym = str(gt_fn.get("name") or "").strip()
            if (dm and dm in bench_syms) or (raw_sym and raw_sym in bench_syms):
                drop_reasons["benchmark_symbol_overlap"] += 1
                continue

            repo_key = (
                f"rust:{rust_crate_root(dm or raw_sym)}"
                if bucket == "rust"
                else orig_repo
            )

            target = synthesize_function_target(
                fn,
                gt_fn,
                gt_structs,
                abi=abi,
                bitness=bitness,
                observability_filter=True,
            )
            if target is None:
                drop_reasons["synthesis_or_gate_reject"] += 1
                continue

            prompt = format_function_prompt(fn)
            target_json = json.dumps(target, separators=(",", ":"))
            if len(prompt) + len(target_json) > max_total_chars:
                drop_reasons["over_char_budget"] += 1
                continue

            leak_blob = f"{repo_key} {dm} {raw_sym} {prompt} {target_json}".lower()
            if any(bad in leak_blob for bad in FORBIDDEN_TRAIN_SUBSTRS) or any(
                bad in leak_blob for bad in EXTRA_RUST_FORBIDDEN
            ):
                drop_reasons["forbidden_domain_leak"] += 1
                continue

            seen_hashes.add(chash)
            fn_lookup[(chash, fn.addr)] = fn

            has_vtbl = any(
                fld["kind"] == "vtbl" for st in target["structs"] for fld in st["fields"]
            )
            has_ptr = any(fld["kind"] == "ptr" for st in target["structs"] for fld in st["fields"])
            for st in target["structs"]:
                for fld in st["fields"]:
                    obs_stats["total_fields"] += 1
                    if fld["kind"] == "data" and fld["sz"] == (8 if bitness == 64 else 4):
                        obs_stats["downgraded_ptrs"] += 1
            if not target["names"]:
                obs_stats["masked_clue_free"] += 1

            pools_by_bucket[bucket].append(
                {
                    "bucket": bucket,
                    "repo": repo_key,
                    "source_target": orig_repo,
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
                    "has_ptr_or_vtbl": has_ptr or has_vtbl,
                    "prompt": prompt,
                    "target_json": target_json,
                }
            )

    balanced_all: list[dict[str, Any]] = []
    bucket_breakdown: dict[str, Any] = {}
    for b in ("arm64", "arm32", "x86_32", "rust"):
        pool = pools_by_bucket.get(b, [])
        chosen = _balance_bucket_records(
            pool, target_n=target_per_bucket, max_repo_ratio=max_repo_ratio, seed=seed
        )
        balanced_all.extend(chosen)
        repo_dist = dict(Counter(r["repo"] for r in chosen).most_common())
        max_share = (max(repo_dist.values()) / max(1, len(chosen))) if repo_dist else 0.0
        bucket_breakdown[b] = {
            "verified_pool": len(pool),
            "selected": len(chosen),
            "unique_repos_or_crates": len(repo_dist),
            "max_repo_share": round(max_share, 4),
            "top_repos": dict(list(repo_dist.items())[:12]),
            "has_vtbl": sum(1 for r in chosen if r["has_vtbl"]),
            "has_this": sum(1 for r in chosen if r["has_this"]),
            "has_ptr": sum(1 for r in chosen if r["has_ptr"]),
            "opt_counts": dict(Counter(r["opt"] for r in chosen)),
        }

    random.Random(seed).shuffle(balanced_all)

    train_path = out_dir / "train.jsonl"
    with train_path.open("w", encoding="utf-8") as fh:
        for r in balanced_all:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    if V3_PROMPTS_PATH.is_file():
        shutil.copyfile(V3_PROMPTS_PATH, out_dir / "prompts.json")

    # Post-write independent verification audit
    forbidden_hits = 0
    hash_leak_hits = 0
    written_rows: list[dict[str, Any]] = []
    with train_path.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            written_rows.append(row)
            if row["code_sha256"] in bench_hashes or row["code_sha256"] in val_hashes:
                hash_leak_hits += 1
            blob = f"{row['repo']} {row['prompt']} {row['target_json']}".lower()
            if any(b in blob for b in FORBIDDEN_TRAIN_SUBSTRS) or any(
                b in blob for b in EXTRA_RUST_FORBIDDEN
            ):
                forbidden_hits += 1

    sample_n = min(audit_samples, len(written_rows))
    sample_rows = random.Random(seed).sample(written_rows, sample_n) if sample_n else []
    gate_pass = 0
    gate_failures: list[str] = []
    for row in sample_rows:
        fn_obj = fn_lookup[(row["code_sha256"], row["addr"])]
        target_dict = json.loads(row["target_json"])
        try:
            schema = build_dynamic_json_schema(fn_obj)
            jsonschema.Draft202012Validator(schema).validate(target_dict)
            patch_obj = TypePatchOutput.model_validate(target_dict)
            errs = validate_patch(fn_obj, patch_obj) + _validate_patch_c_syntax(patch_obj)
            if errs:
                gate_failures.append(f"{row['bucket']}/{row['repo']}: {errs[0]}")
            else:
                gate_pass += 1
        except Exception as exc:
            gate_failures.append(f"{row['bucket']}/{row['repo']}: {type(exc).__name__}: {exc}")

    assert forbidden_hits == 0, f"Forbidden domain hits={forbidden_hits}"
    assert hash_leak_hits == 0, f"Hash overlap hits={hash_leak_hits}"
    assert gate_pass == sample_n, f"Gate audit failed: {gate_pass}/{sample_n}: {gate_failures[:5]}"

    stats = {
        "total_selected": len(written_rows),
        "target_per_bucket": target_per_bucket,
        "max_repo_ratio_cap": max_repo_ratio,
        "observability_filter": True,
        "buckets": bucket_breakdown,
        "drop_reasons": dict(drop_reasons),
        "observability_stats": obs_stats,
        "audit": {
            "forbidden_hits": forbidden_hits,
            "hash_leak_hits": hash_leak_hits,
            "gate_sampled": sample_n,
            "gate_passed": gate_pass,
        },
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Synthesize multi-arch + Rust expansion dataset.")
    ap.add_argument("--manifest", type=Path, default=EXPANSION_BUILD_DIR / "corpus_manifest.json")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_EXPANSION_OUT)
    ap.add_argument("--target-per-bucket", type=int, default=10000)
    ap.add_argument("--max-repo-ratio", type=float, default=0.25)
    ap.add_argument("--audit-samples", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    build_expansion_dataset(
        manifest_path=args.manifest,
        out_dir=args.out_dir,
        target_per_bucket=args.target_per_bucket,
        max_repo_ratio=args.max_repo_ratio,
        audit_samples=args.audit_samples,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
