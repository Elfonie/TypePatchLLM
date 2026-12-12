"""Build the 50/50 observability-filtered Phase 3 WSD cooldown dataset (~80k).

Combines:
  - 40,000 x64 replay functions from tools/corpus_build/corpus_manifest.json
    re-synthesized with observability_filter=True (70% C++ / 30% C, >=50% MSVC, <=25% repo cap)
  - 40,000 Multi-Arch + Rust functions from tools/sft_dataset_expansion/train.jsonl
    (already synthesized with observability_filter=True)

Enforces 0 duplicate hashes across halves, 0 overlap with heldout_o2_cpp_200,
all 11 splits of ghidra_full_suite, and val_calib.jsonl, and writes:
  - tools/sft_dataset_cooldown/{train.jsonl, val_calib.jsonl, prompts.json, dataset_stats.json}
  - runs/phase3_cooldown/train.jsonl.gz
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_factory.synthesize_expansion import (  # noqa: E402
    EXTRA_RUST_FORBIDDEN,
    _load_benchmark_symbols,
    _load_val_calib_hashes,
)
from data_factory.synthesize_sft import (  # noqa: E402
    C_LANG_REPOS,
    CORPUS_BUILD_DIR,
    EXCLUDED_TRAIN_REPOS,
    FORBIDDEN_TRAIN_SUBSTRS,
    _balance_train_records,
    _ghidra_addr_to_rva,
    _load_benchmark_code_hashes,
    synthesize_function_target,
)
from eval.scorer import _validate_patch_c_syntax  # noqa: E402
from serving.schema import FunctionInput, TypePatchOutput, format_function_prompt  # noqa: E402

EXPANSION_TRAIN_PATH = REPO_ROOT / "tools" / "sft_dataset_expansion" / "train.jsonl"
V3_VAL_PATH = REPO_ROOT / "tools" / "sft_dataset_v3" / "val_calib.jsonl"
V3_PROMPTS_PATH = REPO_ROOT / "tools" / "sft_dataset_v3" / "prompts.json"
DEFAULT_COOLDOWN_OUT = REPO_ROOT / "tools" / "sft_dataset_cooldown"
DEFAULT_GZ_OUT = REPO_ROOT / "runs" / "phase3_cooldown" / "train.jsonl.gz"


def _synthesize_filtered_manifest_records(
    entries: list[dict[str, Any]],
    *,
    split_role: str,
    exclude_hashes: set[str],
    max_total_chars: int = 10000,
    check_forbidden: bool = False,
    bench_syms: set[str] | None = None,
    bucket_name: str = "x64_replay",
) -> tuple[list[dict[str, Any]], Counter[str]]:
    pool: list[dict[str, Any]] = []
    drop_reasons: Counter[str] = Counter()
    seen_hashes: set[str] = set()

    for entry in entries:
        role = str(entry.get("split_role") or "")
        if role != split_role:
            continue
        repo = str(entry["repo"])
        if split_role == "train" and repo.lower() in EXCLUDED_TRAIN_REPOS:
            raise RuntimeError(f"Disjointness violation: {repo} in x64 train manifest!")
        opt_level = str(entry.get("opt") or "O2")
        target_kind = str(entry["target"])
        lang = str(entry.get("lang") or ("c" if repo.lower() in C_LANG_REPOS else "cpp"))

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

        for item in ext_payload.get("functions") or []:
            fn = FunctionInput.model_validate(item)
            if not fn.name.startswith("FUN_"):
                drop_reasons["non_fun_name"] += 1
                continue
            code_norm = re.sub(r"\s+", " ", fn.code).strip()
            chash = hashlib.sha256(code_norm.encode("utf-8")).hexdigest()
            if chash in exclude_hashes or chash in seen_hashes:
                drop_reasons["excluded_or_duplicate_hash"] += 1
                continue

            rva = _ghidra_addr_to_rva(fn.addr, gt_payload).lower()
            gt_fn = gt_fns_by_rva.get(rva)
            if gt_fn is None:
                drop_reasons["unaligned_rva"] += 1
                continue

            dm = str(gt_fn.get("demangled_name") or "").strip()
            raw_sym = str(gt_fn.get("name") or "").strip()
            if bench_syms and ((dm and dm in bench_syms) or (raw_sym and raw_sym in bench_syms)):
                drop_reasons["benchmark_symbol_overlap"] += 1
                continue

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

            if check_forbidden:
                leak_blob = f"{repo} {dm} {raw_sym} {prompt} {target_json}".lower()
                if any(b in leak_blob for b in FORBIDDEN_TRAIN_SUBSTRS) or any(
                    b in leak_blob for b in EXTRA_RUST_FORBIDDEN
                ):
                    drop_reasons["forbidden_domain_leak"] += 1
                    continue

            seen_hashes.add(chash)
            has_vtbl = any(
                fld["kind"] == "vtbl" for st in target["structs"] for fld in st["fields"]
            )
            has_ptr = any(
                fld["kind"] == "ptr" for st in target["structs"] for fld in st["fields"]
            )
            pool.append(
                {
                    "bucket": bucket_name,
                    "repo": repo,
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
    return pool, drop_reasons


def build_filtered_val_calib(
    x64_manifest: Path = CORPUS_BUILD_DIR / "corpus_manifest.json",
    out_path: Path = DEFAULT_COOLDOWN_OUT / "val_calib.jsonl",
    train_jsonl_path: Path | None = DEFAULT_COOLDOWN_OUT / "train.jsonl",
    max_total_chars: int = 10000,
) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bench_hashes = _load_benchmark_code_hashes()
    manifest = json.loads(x64_manifest.read_text(encoding="utf-8"))
    val_records, drop_reasons = _synthesize_filtered_manifest_records(
        manifest.get("entries") or [],
        split_role="val_calib",
        exclude_hashes=bench_hashes,
        max_total_chars=max_total_chars,
        check_forbidden=False,
        bench_syms=None,
        bucket_name="val_calib",
    )
    train_overlap = 0
    if train_jsonl_path is not None and train_jsonl_path.is_file():
        train_hashes = {
            str(json.loads(line)["code_sha256"])
            for line in train_jsonl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        train_overlap = sum(1 for r in val_records if str(r["code_sha256"]) in train_hashes)
        assert train_overlap == 0, f"val_calib/train hash overlap={train_overlap}"

    with out_path.open("w", encoding="utf-8") as fh:
        for row in val_records:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    n = len(val_records)
    avg_names = (
        sum(len(json.loads(r["target_json"]).get("names", [])) for r in val_records) / max(1, n)
    )
    avg_fields = (
        sum(
            sum(len(s.get("fields", [])) for s in json.loads(r["target_json"]).get("structs", []))
            for r in val_records
        )
        / max(1, n)
    )
    stats = {
        "val_calib_records": n,
        "observability_filter": True,
        "avg_names": round(avg_names, 3),
        "avg_fields": round(avg_fields, 3),
        "train_hash_overlap": train_overlap,
        "drop_reasons": dict(drop_reasons),
    }
    print(json.dumps(stats, indent=2), flush=True)
    return stats


def build_cooldown_dataset(
    x64_manifest: Path = CORPUS_BUILD_DIR / "corpus_manifest.json",
    expansion_jsonl: Path = EXPANSION_TRAIN_PATH,
    out_dir: Path = DEFAULT_COOLDOWN_OUT,
    gz_out: Path | None = DEFAULT_GZ_OUT,
    x64_target: int = 40000,
    max_total_chars: int = 10000,
    target_cpp_ratio: float = 0.70,
    min_msvc_ratio: float = 0.50,
    max_repo_ratio: float = 0.25,
    audit_samples: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    val_out = out_dir / "val_calib.jsonl"
    build_filtered_val_calib(
        x64_manifest=x64_manifest,
        out_path=val_out,
        train_jsonl_path=None,
        max_total_chars=max_total_chars,
    )
    val_hashes = {
        str(json.loads(line)["code_sha256"])
        for line in val_out.read_text(encoding="utf-8").splitlines()
        if line.strip()
    } | _load_val_calib_hashes()
    bench_hashes = _load_benchmark_code_hashes()
    bench_syms = _load_benchmark_symbols()

    # 1. Load expansion half (already observability-filtered).
    exp_records: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    with expansion_jsonl.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            ch = str(row["code_sha256"])
            if ch in bench_hashes or ch in val_hashes or ch in seen_hashes:
                continue
            seen_hashes.add(ch)
            exp_records.append(row)

    # 2. Build x64 replay pool with observability_filter=True (disjoint from exp/bench/val).
    manifest = json.loads(x64_manifest.read_text(encoding="utf-8"))
    x64_pool, drop_reasons = _synthesize_filtered_manifest_records(
        manifest.get("entries") or [],
        split_role="train",
        exclude_hashes=bench_hashes | val_hashes | seen_hashes,
        max_total_chars=max_total_chars,
        check_forbidden=True,
        bench_syms=bench_syms,
        bucket_name="x64_replay",
    )

    x64_selected = _balance_train_records(
        x64_pool,
        max_train=x64_target,
        target_cpp_ratio=target_cpp_ratio,
        min_msvc_ratio=min_msvc_ratio,
        seed=seed,
        max_repo_ratio=max_repo_ratio,
    )

    combined = list(x64_selected) + list(exp_records)
    random.Random(seed).shuffle(combined)

    train_path = out_dir / "train.jsonl"
    with train_path.open("w", encoding="utf-8") as fh:
        for row in combined:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    shutil.copyfile(V3_PROMPTS_PATH, out_dir / "prompts.json")

    if gz_out is not None:
        gz_out.parent.mkdir(parents=True, exist_ok=True)
        with train_path.open("rb") as src_f, gzip.open(gz_out, "wb", compresslevel=6) as dst_f:
            shutil.copyfileobj(src_f, dst_f)

    # Independent audit over final train.jsonl
    forbidden_hits = 0
    hash_leak_hits = 0
    seen_written: set[str] = set()
    dup_written = 0
    rows_written: list[dict[str, Any]] = []
    with train_path.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            rows_written.append(row)
            ch = str(row["code_sha256"])
            if ch in seen_written:
                dup_written += 1
            seen_written.add(ch)
            if ch in bench_hashes or ch in val_hashes:
                hash_leak_hits += 1
            blob = f"{row['repo']} {row['prompt']} {row['target_json']}".lower()
            if any(b in blob for b in FORBIDDEN_TRAIN_SUBSTRS) or any(
                b in blob for b in EXTRA_RUST_FORBIDDEN
            ):
                forbidden_hits += 1

    sample_n = min(audit_samples, len(rows_written))
    gate_pass = 0
    for row in random.Random(seed).sample(rows_written, sample_n):
        patch_obj = TypePatchOutput.model_validate(json.loads(row["target_json"]))
        if not _validate_patch_c_syntax(patch_obj):
            gate_pass += 1

    assert forbidden_hits == 0, f"Forbidden domain hits={forbidden_hits}"
    assert hash_leak_hits == 0, f"Benchmark/val hash leaks={hash_leak_hits}"
    assert dup_written == 0, f"Duplicate code hashes={dup_written}"
    assert gate_pass == sample_n, f"C syntax gate passed {gate_pass}/{sample_n}"

    stats = {
        "total_records": len(rows_written),
        "x64_replay_pool": len(x64_pool),
        "x64_replay_selected": len(x64_selected),
        "expansion_selected": len(exp_records),
        "observability_filter": True,
        "bucket_counts": dict(Counter(str(r.get("bucket") or "unknown") for r in rows_written)),
        "lang_counts": dict(Counter(str(r.get("lang") or "unknown") for r in rows_written)),
        "abi_counts": dict(Counter(str(r.get("abi") or "unknown") for r in rows_written)),
        "bitness_counts": dict(Counter(int(r.get("bitness") or 64) for r in rows_written)),
        "x64_drop_reasons": dict(drop_reasons),
        "audit": {
            "forbidden_hits": forbidden_hits,
            "hash_leak_hits": hash_leak_hits,
            "duplicate_hashes": dup_written,
            "gate_sampled": sample_n,
            "gate_passed": gate_pass,
        },
        "gz_bytes": gz_out.stat().st_size if gz_out and gz_out.is_file() else 0,
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Build 50/50 observability-filtered cooldown dataset.")
    ap.add_argument("--x64-target", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--val-only",
        action="store_true",
        help="Only regenerate observability-filtered val_calib.jsonl.",
    )
    args = ap.parse_args()
    if args.val_only:
        build_filtered_val_calib()
    else:
        build_cooldown_dataset(x64_target=args.x64_target, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
