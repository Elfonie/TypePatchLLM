"""Build the held-out Embedded Firmware Benchmark (`benchmarks/embedded_suite/`).

Covers PowerPC 32-bit Big-Endian (`ppc32`), RISC-V (`riscv32`, `riscv64`),
and ARM Thumb-2 `-Os` (`thumb-linux-musleabihf`) splits from `tools/bench_src/`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from data_factory.build_benchmark import REPO_ROOT, run_ghidra_extract, run_oracle
from data_factory.build_full_suite import (
    MIN_CODE_LINES,
    SUITE_BUILD_DIR,
    curate_suite_split,
    ensure_repos,
    load_sft_code_hashes,
)
from data_factory.build_mips32_suite import _build_split

DEFAULT_OUT_DIR = REPO_ROOT / "benchmarks" / "embedded_suite"


def build_embedded_suite(out_dir: Path = DEFAULT_OUT_DIR, reuse: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    repos = ensure_repos()
    sft_hashes = load_sft_code_hashes()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "binaries").mkdir(parents=True, exist_ok=True)

    # (repo, arch_tag, triple, opt_flag, expected_arch, expected_abi, prefixes, allow_gt_ptr)
    configs: list[tuple[str, str, str, str, str, str, tuple[str, ...], bool]] = [
        (
            "lua",
            "ppc32",
            "powerpc-linux-musleabi",
            "-O2",
            "ppc32",
            "sysv",
            ("lua", "aux", "add", "push", "find", "new", "set", "get", "check"),
            True,
        ),
        (
            "tinyxml2",
            "ppc32",
            "powerpc-linux-musleabi",
            "-O2",
            "ppc32",
            "sysv",
            ("XML", "tinyxml2::", "MemPool"),
            False,
        ),
        (
            "mbedtls",
            "ppc32",
            "powerpc-linux-musleabi",
            "-Os",
            "ppc32",
            "sysv",
            ("mbedtls_",),
            True,
        ),
        (
            "lua",
            "riscv32",
            "riscv32-linux-musl",
            "-Os",
            "riscv32",
            "sysv",
            ("lua", "aux", "add", "push", "find", "new", "set", "get", "check"),
            True,
        ),
        (
            "tinyxml2",
            "riscv32",
            "riscv32-linux-musl",
            "-O2",
            "riscv32",
            "sysv",
            ("XML", "tinyxml2::", "MemPool"),
            False,
        ),
        (
            "lua",
            "riscv64",
            "riscv64-linux-gnu",
            "-O2",
            "riscv64",
            "sysv",
            ("lua", "aux", "add", "push", "find", "new", "set", "get", "check"),
            True,
        ),
        (
            "mbedtls",
            "riscv64",
            "riscv64-linux-gnu",
            "-Os",
            "riscv64",
            "sysv",
            ("mbedtls_",),
            True,
        ),
        (
            "mbedtls",
            "thumb",
            "thumb-linux-musleabihf",
            "-Os",
            "arm32",
            "eabi",
            ("mbedtls_",),
            True,
        ),
    ]

    def _process_one(
        cfg: tuple[str, str, str, str, str, str, tuple[str, ...], bool],
    ) -> dict[str, Any]:
        repo, arch_tag, triple, opt_flag, exp_arch, exp_abi, prefixes, allow_gt_ptr = cfg
        opt_tag = opt_flag.lstrip("-").lower()
        name = f"{repo}_{arch_tag}_elf_{opt_tag}"
        sdir = SUITE_BUILD_DIR / name
        dbg_elf = sdir / f"{name}_dbg"
        str_elf = sdir / f"{name}_stripped"

        if not (reuse and dbg_elf.is_file() and str_elf.is_file()):
            dbg_elf, str_elf, ver = _build_split(repo, arch_tag, triple, opt_flag=opt_flag)
            compiler_str = f"{ver} ({opt_flag} {arch_tag})"
        else:
            compiler_str = f"zig-0.17.1 ({opt_flag} {arch_tag})"

        gt_full_path = sdir / f"{name}_gt_full.json"
        ext_full_path = sdir / f"{name}_extracted_full.json"
        if reuse and gt_full_path.is_file():
            gt_full = json.loads(gt_full_path.read_text(encoding="utf-8"))
        else:
            gt_full = run_oracle(dbg_elf, gt_full_path)

        if reuse and ext_full_path.is_file():
            ext_full = json.loads(ext_full_path.read_text(encoding="utf-8"))
        else:
            ext_full = run_ghidra_extract(str_elf, ext_full_path, max_functions=3000)

        if ext_full.get("arch") != exp_arch or ext_full.get("abi") != exp_abi:
            raise RuntimeError(
                f"Expected {exp_arch}/{exp_abi} from {name}, got "
                f"{ext_full.get('arch')}/{ext_full.get('abi')}"
            )

        cur_ext, cur_gt, rva_map, stats = curate_suite_split(
            split_name=name,
            extracted_payload=ext_full,
            gt_payload=gt_full,
            target_with_acc=20,
            target_zero_acc=3,
            symbol_prefixes=prefixes,
            sft_hashes=sft_hashes,
            allow_all_user_with_gt_structs=allow_gt_ptr,
        )

        ext_rel = f"{name}_extracted.json"
        gt_rel = f"{name}_gt.json"
        bin_rel = f"binaries/{name}"
        (out_dir / ext_rel).write_text(json.dumps(cur_ext, indent=2), encoding="utf-8")
        (out_dir / gt_rel).write_text(json.dumps(cur_gt, indent=2), encoding="utf-8")
        shutil.copy2(str_elf, out_dir / bin_rel)
        return {
            "split": {
                "name": name,
                "repo": repo,
                "arch_bucket": arch_tag,
                "opt": opt_flag,
                "compiler": compiler_str,
                "extracted": ext_rel,
                "ground_truth": gt_rel,
                "binary": bin_rel,
                "stats": stats,
                "rva_map": rva_map,
            },
            "name": name,
            "stats": stats,
        }

    manifest_splits: list[dict[str, Any]] = []
    build_errors: dict[str, str] = {}
    total_fns = 0

    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = {
            pool.submit(_process_one, cfg): f"{cfg[0]}_{cfg[1]}_elf_{cfg[3].lstrip('-').lower()}"
            for cfg in configs
        }
        for fut, split_name in futs.items():
            try:
                res = fut.result()
                stats = res["stats"]
                total_fns += stats["selected_total"]
                manifest_splits.append(res["split"])
                print(
                    f"[EMB] {split_name:24s}: aligned={stats['aligned_target_total']:4d} | "
                    f"selected={stats['selected_total']:2d} "
                    f"({stats['selected_with_access']} acc / {stats['selected_zero_access']} zero)"
                    f" | structs={stats['referenced_gt_structs']} "
                    f"inb={stats['matched_access_in_bounds_rate']:.1%}",
                    flush=True,
                )
            except Exception as exc:
                build_errors[split_name] = str(exc)[-500:]
                print(f"[EMB] WARN skipping {split_name}: {exc}", flush=True)

    manifest_splits.sort(key=lambda s: s["name"])
    manifest = {
        "name": "embedded_suite",
        "description": "Held-out repo-disjoint PPC32 BE, RISC-V (32/64), and Thumb-2 -Os suite.",
        "total_functions": total_fns,
        "min_code_lines": MIN_CODE_LINES,
        "build_errors": build_errors,
        "provenance": repos,
        "splits": manifest_splits,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Build held-out PPC32/RISC-V/Thumb-2 suite")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    manifest = build_embedded_suite(args.out, reuse=args.reuse)
    print(
        json.dumps(
            {
                "name": manifest["name"],
                "total_functions": manifest["total_functions"],
                "splits": len(manifest["splits"]),
                "build_errors": manifest["build_errors"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
