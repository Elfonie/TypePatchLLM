"""Synthesize the TypePatch v2.0 Multi-Arch + MIPS32 + Pure-C + Rust SFT dataset.

Combines:
  - tools/corpus_build/corpus_manifest.json          (x64 ELF + MSVC PE + pugixml val_calib)
  - tools/corpus_build_expansion/corpus_manifest.json (arm64, arm32, x86_32, rust)
  - tools/corpus_build_v2/corpus_manifest.json        (mips/ppc/riscv/thumb + libpng/yyjson/c-ares)

Uses shared evidence tags (`include_hints=True`), v2 0-shot `SYSTEM_PROMPT_V2`,
non-p0/non-0x0 vtable observability, and enforces 0 repo/symbol/hash leakage against
heldout_o2_cpp_200, ghidra_full_suite, and mips32_suite.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_factory.build_expansion_corpus import rust_crate_root  # noqa: E402
from data_factory.synthesize_expansion import EXTRA_RUST_FORBIDDEN  # noqa: E402
from data_factory.synthesize_sft import (  # noqa: E402
    C_LANG_REPOS,
    CORPUS_BUILD_DIR,
    EXCLUDED_TRAIN_REPOS,
    FORBIDDEN_TRAIN_SUBSTRS,
    _ghidra_addr_to_rva,
    _load_benchmark_code_hashes,
    _prioritize_bucket,
    synthesize_function_target,
)
from eval.scorer import _validate_patch_c_syntax  # noqa: E402
from serving.schema import (  # noqa: E402
    SYSTEM_PROMPT_V2,
    FunctionInput,
    TypePatchOutput,
    format_function_prompt,
)

EXPANSION_MANIFEST = REPO_ROOT / "tools" / "corpus_build_expansion" / "corpus_manifest.json"
V2_CORPUS_MANIFEST = REPO_ROOT / "tools" / "corpus_build_v2" / "corpus_manifest.json"
DEFAULT_OUT_DIR = REPO_ROOT / "tools" / "sft_dataset_v2"

DEFAULT_BUCKET_QUOTAS = {
    "x64": 44000,
    "x86_32": 14000,
    "arm64": 14000,
    "arm32": 14000,
    "mips32": 14000,
    "ppc32": 14000,
    "riscv": 14000,
    "rust": 12000,
}


def _collect_manifest_entries() -> list[dict[str, Any]]:
    """Normalize entries from all three corpus manifests into a unified list."""
    out: list[dict[str, Any]] = []

    base_path = CORPUS_BUILD_DIR / "corpus_manifest.json"
    if base_path.is_file():
        data = json.loads(base_path.read_text(encoding="utf-8"))
        for e in data.get("entries") or []:
            repo = str(e["repo"])
            target = str(e["target"])
            out.append(
                {
                    "source": "corpus_build",
                    "bucket": "x64",
                    "repo": repo,
                    "lang": str(e.get("lang") or ("c" if repo.lower() in C_LANG_REPOS else "cpp")),
                    "opt": str(e.get("opt") or "O2"),
                    "target": target,
                    "split_role": str(e.get("split_role") or "train"),
                    "gt_json": str(e["gt_json"]),
                    "ext_json": str(e["ext_json"]),
                }
            )

    for src_name, mpath in (("expansion", EXPANSION_MANIFEST), ("v2_corpus", V2_CORPUS_MANIFEST)):
        if not mpath.is_file():
            continue
        data = json.loads(mpath.read_text(encoding="utf-8"))
        for e in data.get("targets") or []:
            raw_bucket = str(e["bucket"])
            if raw_bucket in {"mipsel", "mips"}:
                bucket = "mips32"
            elif raw_bucket in {"ppc32", "ppc64"}:
                bucket = "ppc32"
            elif raw_bucket in {"riscv32", "riscv64"}:
                bucket = "riscv"
            elif raw_bucket in {"arm32", "thumb"}:
                bucket = "arm32"
            else:
                bucket = raw_bucket
            repo = str(e["repo"])
            out.append(
                {
                    "source": src_name,
                    "bucket": bucket,
                    "raw_bucket": raw_bucket,
                    "repo": repo,
                    "lang": str(
                        e.get("lang")
                        or (
                            "rust"
                            if bucket == "rust"
                            else ("c" if repo.lower() in C_LANG_REPOS else "cpp")
                        )
                    ),
                    "opt": str(e.get("opt") or "O2"),
                    "target": str(e["target"]),
                    "split_role": str(e.get("split_role") or "train"),
                    "gt_json": str(e["gt_json"]),
                    "ext_json": str(e["ext_json"]),
                }
            )
    return out


def _interleave_groups(groups: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    max_len = max((len(g) for g in groups), default=0)
    for i in range(max_len):
        for g in groups:
            if i < len(g):
                out.append(g[i])
    return out


def _select_bucket_with_cap(
    recs: list[dict[str, Any]],
    quota: int,
    max_repo_share_in_bucket: float,
    rng: random.Random,
    *,
    bucket_name: str = "",
) -> list[dict[str, Any]]:
    ordered = _prioritize_bucket(recs, rng)
    cap = max(1, round(quota * max_repo_share_in_bucket))
    selected: list[dict[str, Any]] = []
    overflow: list[dict[str, Any]] = []
    repo_cnt: Counter[str] = Counter()

    if bucket_name == "mips32":
        ordered = _interleave_groups([
            [r for r in ordered if r.get("raw_bucket") == "mipsel"],
            [r for r in ordered if r.get("raw_bucket") == "mips"],
        ])
    elif bucket_name == "arm32":
        ordered = _interleave_groups([
            [r for r in ordered if r.get("raw_bucket") == "arm32"],
            [r for r in ordered if r.get("raw_bucket") == "thumb"],
        ])
    elif bucket_name == "riscv":
        ordered = _interleave_groups([
            [r for r in ordered if r.get("raw_bucket") == "riscv32"],
            [r for r in ordered if r.get("raw_bucket") == "riscv64"],
        ])
    elif bucket_name == "x64":
        ordered = _interleave_groups([
            [r for r in ordered if r["lang"] == "cpp" and r["abi"] == "msvc"],
            [r for r in ordered if r["lang"] == "cpp" and r["abi"] != "msvc"],
            [r for r in ordered if r["lang"] == "c"],
        ])

    for r in ordered:
        repo = str(r["repo"])
        if repo_cnt[repo] < cap:
            selected.append(r)
            repo_cnt[repo] += 1
            if len(selected) >= quota:
                break
        else:
            overflow.append(r)

    if len(selected) < quota and overflow:
        need = quota - len(selected)
        selected.extend(overflow[:need])
    return selected


def build_v2_dataset(
    out_dir: Path = DEFAULT_OUT_DIR,
    max_total_chars: int = 10000,
    max_train: int = 120000,
    max_global_repo_ratio: float = 0.20,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bench_hashes = _load_benchmark_code_hashes()
    entries = _collect_manifest_entries()

    # Pass 1: collect all validation/pugixml hashes so zero val leakage enters train.
    val_reserved_hashes: set[str] = set()
    for entry in entries:
        ext_p = Path(entry["ext_json"])
        if not ext_p.is_file():
            continue
        is_pugixml = str(entry["repo"]).lower() == "pugixml" or entry["split_role"] == "val_calib"
        if not is_pugixml:
            continue
        ext_data = json.loads(ext_p.read_text(encoding="utf-8"))
        for item in ext_data.get("functions") or []:
            norm = re.sub(r"\s+", " ", str(item.get("code") or "")).strip()
            val_reserved_hashes.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())

    pools_by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    val_records: list[dict[str, Any]] = []
    seen_train_hashes: set[str] = set()
    seen_val_hashes: set[str] = set()
    drop_reasons: Counter[str] = Counter()

    ptr_field_counts: Counter[str] = Counter()
    vtbl_non_p0 = 0
    vtbl_non_0x0 = 0

    for entry in entries:
        gt_p = Path(entry["gt_json"])
        ext_p = Path(entry["ext_json"])
        if not gt_p.is_file() or not ext_p.is_file():
            drop_reasons["missing_manifest_file"] += 1
            continue

        orig_repo = str(entry["repo"])
        role = str(entry["split_role"])
        bucket = str(entry["bucket"])
        lang = str(entry["lang"])
        opt_level = str(entry["opt"])
        target_kind = str(entry["target"])

        if role != "val_calib" and orig_repo.lower() in EXCLUDED_TRAIN_REPOS:
            raise RuntimeError(f"Disjointness violation: {orig_repo} found in manifest!")

        gt_payload = json.loads(gt_p.read_text(encoding="utf-8"))
        ext_payload = json.loads(ext_p.read_text(encoding="utf-8"))
        abi = str(gt_payload["abi"])
        bitness = int(gt_payload["bitness"])
        ptr_bytes = bitness // 8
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
            if chash in bench_hashes:
                drop_reasons["benchmark_overlap"] += 1
                continue

            # Deterministic 5% holdout from non-x64/expansion buckets for multi-arch val_calib
            is_val = role == "val_calib" or (
                bucket in {"x86_32", "arm64", "arm32", "mips32", "ppc32", "riscv", "rust"}
                and int(chash[:8], 16) % 25 == 0
                and len(val_records) < 2800
            )
            if is_val:
                if chash in seen_val_hashes or chash in seen_train_hashes:
                    drop_reasons["duplicate_code"] += 1
                    continue
            else:
                if chash in val_reserved_hashes or chash in seen_val_hashes:
                    drop_reasons["val_calib_overlap"] += 1
                    continue
                if chash in seen_train_hashes:
                    drop_reasons["duplicate_code"] += 1
                    continue

            rva = _ghidra_addr_to_rva(fn.addr, gt_payload).lower()
            gt_fn = gt_fns_by_rva.get(rva)
            if gt_fn is None:
                drop_reasons["unaligned_rva"] += 1
                continue

            dm = str(gt_fn.get("demangled_name") or "")
            if not is_val:
                dm_low = f"{dm} {gt_fn.get('name', '')}".lower()
                if any(bad in dm_low for bad in FORBIDDEN_TRAIN_SUBSTRS):
                    drop_reasons["forbidden_domain_leak"] += 1
                    continue
                if bucket == "rust" and any(bad in dm_low for bad in EXTRA_RUST_FORBIDDEN):
                    drop_reasons["forbidden_rust_leak"] += 1
                    continue

            target = synthesize_function_target(
                fn, gt_fn, gt_structs, abi=abi, bitness=bitness, observability_filter=True
            )
            if target is None:
                drop_reasons["synthesis_or_gate_reject"] += 1
                continue

            prompt = format_function_prompt(fn, include_hints=True)
            target_json = json.dumps(target, separators=(",", ":"))
            if len(prompt) + len(target_json) > max_total_chars:
                drop_reasons["over_char_budget"] += 1
                continue
            if not is_val:
                leak_blob = f"{dm} {prompt} {target_json}".lower()
                if any(bad in leak_blob for bad in FORBIDDEN_TRAIN_SUBSTRS):
                    drop_reasons["forbidden_domain_leak"] += 1
                    continue

            repo_label = (
                (rust_crate_root(dm or str(gt_fn.get("name") or "")) or orig_repo)
                if bucket == "rust"
                else orig_repo
            )

            has_vtbl = any(
                fld["kind"] == "vtbl" for st in target["structs"] for fld in st["fields"]
            )
            has_ptr = any(
                fld["kind"] == "ptr" for st in target["structs"] for fld in st["fields"]
            )
            rec = {
                "repo": repo_label,
                "orig_repo": orig_repo,
                "bucket": bucket,
                "raw_bucket": entry.get("raw_bucket", bucket),
                "arch": fn.arch,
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
                "has_ptr_or_vtbl": has_vtbl or has_ptr,
                "ptr_sz_kinds": [
                    fld["kind"]
                    for st in target["structs"]
                    for fld in st["fields"]
                    if fld["sz"] == ptr_bytes
                ],
                "vtbl_meta": [
                    (st["base"], fld["off"])
                    for st in target["structs"]
                    for fld in st["fields"]
                    if fld["kind"] == "vtbl"
                ],
                "prompt": prompt,
                "target_json": target_json,
            }

            if is_val:
                seen_val_hashes.add(chash)
                val_records.append(rec)
            else:
                seen_train_hashes.add(chash)
                pools_by_bucket[bucket].append(rec)

    # Compute adaptive bucket quotas summing toward max_train
    scale = max_train / max(1, sum(DEFAULT_BUCKET_QUOTAS.values()))
    quotas = {b: round(q * scale) for b, q in DEFAULT_BUCKET_QUOTAS.items()}
    rng = random.Random(seed)
    selected_by_bucket: dict[str, list[dict[str, Any]]] = {}
    used_hashes: set[str] = set()

    for b, q in quotas.items():
        pool = pools_by_bucket.get(b, [])
        sel = _select_bucket_with_cap(
            pool,
            quota=min(q, len(pool)),
            max_repo_share_in_bucket=0.30 if b == "rust" else 0.25,
            rng=rng,
            bucket_name=b,
        )
        selected_by_bucket[b] = sel
        used_hashes.update(r["code_sha256"] for r in sel)

    # Top up up to max_train if any bucket fell short
    total_now = sum(len(v) for v in selected_by_bucket.values())
    if total_now < max_train:
        spare = max_train - total_now
        rem_pool: list[dict[str, Any]] = []
        for b in ("x64", "mips32", "ppc32", "riscv", "arm64", "arm32", "x86_32", "rust"):
            rem_pool.extend(
                r for r in pools_by_bucket.get(b, []) if r["code_sha256"] not in used_hashes
            )
        rem_pool = _prioritize_bucket(rem_pool, rng)
        global_cap = round(max_train * max_global_repo_ratio)
        repo_cnt = Counter(r["repo"] for v in selected_by_bucket.values() for r in v)
        for r in rem_pool:
            if spare <= 0:
                break
            if repo_cnt[r["repo"]] < global_cap:
                selected_by_bucket[r["bucket"]].append(r)
                repo_cnt[r["repo"]] += 1
                used_hashes.add(r["code_sha256"])
                spare -= 1

    train_records: list[dict[str, Any]] = []
    for v in selected_by_bucket.values():
        train_records.extend(v)
    rng.shuffle(train_records)

    # Spot-verify 500 sampled records against dynamic schema + C syntax
    sample_check = train_records[: min(500, len(train_records))]
    for r in sample_check:
        tgt_obj = json.loads(r["target_json"])
        patch = TypePatchOutput.model_validate(tgt_obj)
        assert not _validate_patch_c_syntax(patch), f"Invalid C syntax in sample {r['addr']}"

    for r in train_records:
        for k in r.pop("ptr_sz_kinds", []):
            ptr_field_counts[k] += 1
        for base_id, off_hx in r.pop("vtbl_meta", []):
            if base_id != "p0":
                vtbl_non_p0 += 1
            if off_hx != "0x0":
                vtbl_non_0x0 += 1
    for r in val_records:
        r.pop("ptr_sz_kinds", None)
        r.pop("vtbl_meta", None)

    train_hashes_final = {r["code_sha256"] for r in train_records}
    val_hashes_final = {r["code_sha256"] for r in val_records}
    assert len(train_hashes_final & bench_hashes) == 0, "Benchmark hash overlap detected!"
    assert len(train_hashes_final & val_hashes_final) == 0, "Train/val overlap detected!"

    (out_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r) for r in train_records) + "\n", encoding="utf-8"
    )
    (out_dir / "val_calib.jsonl").write_text(
        "\n".join(json.dumps(r) for r in val_records) + "\n", encoding="utf-8"
    )
    (out_dir / "prompts.json").write_text(
        json.dumps(
            {
                "PROMPT_VERSION": "v2",
                "SYSTEM_PROMPT": SYSTEM_PROMPT_V2,
                "ONE_SHOT_USER": None,
                "ONE_SHOT_ASSISTANT": None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    tot_psz = sum(ptr_field_counts.values()) or 1
    repo_totals = Counter(r["repo"] for r in train_records)
    top_repo, top_cnt = repo_totals.most_common(1)[0] if repo_totals else ("", 0)
    stats = {
        "pool_counts_by_bucket": {k: len(v) for k, v in sorted(pools_by_bucket.items())},
        "train_count": len(train_records),
        "val_calib_count": len(val_records),
        "bucket_counts": dict(sorted(Counter(r["bucket"] for r in train_records).items())),
        "arch_counts": dict(sorted(Counter(r["arch"] for r in train_records).items())),
        "abi_counts": dict(sorted(Counter(r["abi"] for r in train_records).items())),
        "lang_counts": dict(sorted(Counter(r["lang"] for r in train_records).items())),
        "opt_counts": dict(sorted(Counter(r["opt"] for r in train_records).items())),
        "ptr_sized_field_counts": dict(ptr_field_counts),
        "ptr_sized_ptr_pct": round(100.0 * ptr_field_counts["ptr"] / tot_psz, 2),
        "ptr_sized_vtbl_pct": round(100.0 * ptr_field_counts["vtbl"] / tot_psz, 2),
        "ptr_sized_data_pct": round(100.0 * ptr_field_counts["data"] / tot_psz, 2),
        "vtbl_non_p0": vtbl_non_p0,
        "vtbl_non_0x0": vtbl_non_0x0,
        "max_repo_name": top_repo,
        "max_repo_share": round(top_cnt / max(1, len(train_records)), 4),
        "repo_totals": dict(repo_totals.most_common()),
        "drop_reasons": dict(drop_reasons),
        "benchmark_overlap_count": len(train_hashes_final & bench_hashes),
        "val_overlap_count": len(train_hashes_final & val_hashes_final),
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Synthesize TypePatch v2.0 training dataset")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-chars", type=int, default=10000)
    parser.add_argument("--max-train", type=int, default=140000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    stats = build_v2_dataset(
        out_dir=args.out,
        max_total_chars=args.max_chars,
        max_train=args.max_train,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
