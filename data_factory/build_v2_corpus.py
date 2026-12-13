"""Build and extract the TypePatch v2.0 expansion corpus (MIPS32 + pure-C pointer repos).

Targets under tools/corpus_build_v2/:
  1. mipsel / mips (O2): Existing EXPANSION_DIRECT_REPOS cross-compiled to MIPS32 ELF.
  2. Pure-C pointer-heavy repos (yyjson, libpng, c-ares) across x64, x86_32, arm64,
     mipsel, and mips at -O2.

Outputs tools/corpus_build_v2/corpus_manifest.json (`targets` list).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_factory.build_benchmark import run_oracle  # noqa: E402
from data_factory.build_expansion_corpus import (  # noqa: E402
    EXPANSION_DIRECT_REPOS,
    EXPANSION_ELF_OPT_FLAGS,
    _build_zig_direct_elf,
    _zig_compile_one,
    compute_target_metrics,
)
from data_factory.build_full_suite import (  # noqa: E402
    ZIG_EXE,
    _zig_env,
    strip_elf_debug_and_symtab,
)
from data_factory.build_sft_corpus import (  # noqa: E402
    CORPUS_SRC_DIR,
    RepoSpec,
    _run_ghidra_seeded,
    _write_seed_rvas,
    get_repo_specs,
)

V2_BUILD_DIR = REPO_ROOT / "tools" / "corpus_build_v2"
HEADERS_DIR = V2_BUILD_DIR / "_headers"

PURE_C_V2_SPECS: list[RepoSpec] = [
    RepoSpec(
        name="yyjson",
        split_role="train",
        lang="c",
        git_url="https://github.com/ibireme/yyjson.git",
        git_branch=None,
        include_dirs=["src"],
        source_globs=["src/yyjson.c"],
        exclude_patterns=[],
        defines=[],
        extra_linux_libs=["-lm"],
        symbol_allow_prefixes=("yyjson", "unsafe_yyjson"),
    ),
    RepoSpec(
        name="libpng",
        split_role="train",
        lang="c",
        git_url="https://github.com/pnggroup/libpng.git",
        git_branch=None,
        include_dirs=["."],
        source_globs=["*.c"],
        exclude_patterns=["example.c", "pngtest.c", "pngsimd.c"],
        defines=[
            "PNG_ARM_NEON_OPT=0",
            "PNG_MIPS_MSA_OPT=0",
            "PNG_POWERPC_VSX_OPT=0",
            "PNG_INTEL_SSE_OPT=0",
        ],
        extra_linux_libs=["-lm"],
        symbol_allow_prefixes=("png_",),
    ),
    RepoSpec(
        name="c-ares",
        split_role="train",
        lang="c",
        git_url="https://github.com/c-ares/c-ares.git",
        git_branch=None,
        include_dirs=["include", "src/lib", "src/lib/include"],
        source_globs=["src/lib/*.c", "src/lib/*/*.c"],
        exclude_patterns=[
            "ares_event_win32",
            "ares_event_kqueue",
            "ares_android",
            "windows_port",
            "ares_iphlpapi",
            "config-dos",
            "config-win32",
            "ares__iface_ips_win32",
        ],
        defines=["HAVE_CONFIG_H=1"],
        extra_linux_libs=["-lm", "-lpthread"],
        symbol_allow_prefixes=("ares_",),
    ),
]


def _build_pure_c_v2_elf(
    spec: RepoSpec,
    out_dir: Path,
    triple: str,
    opt: str = "O2",
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    obj_dir = out_dir / "obj_elf"
    obj_dir.mkdir(parents=True, exist_ok=True)
    unstripped = out_dir / f"{spec.name}_elf"
    stripped = out_dir / f"{spec.name}_elf_stripped"
    if unstripped.is_file() and stripped.is_file():
        return unstripped, stripped

    opt_flag = EXPANSION_ELF_OPT_FLAGS[opt]

    src_dir = CORPUS_SRC_DIR / spec.name
    seen: set[Path] = set()
    sources: list[Path] = []
    for pat in spec.source_globs:
        for p in sorted(src_dir.glob(pat)):
            if any(ex in str(p).replace("\\", "/") for ex in spec.exclude_patterns):
                continue
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                sources.append(rp)

    extra_incs: list[str] = []
    if spec.name == "libpng":
        zlib_dir = CORPUS_SRC_DIR / "zlib"
        extra_incs.extend(["-I", str(HEADERS_DIR / "libpng"), "-I", str(zlib_dir)])
        for zf in sorted(zlib_dir.glob("*.c")):
            low_n = zf.name.lower()
            if any(bad in low_n for bad in ("example", "minigzip", "test")) or low_n.startswith(
                "gz"
            ):
                continue
            rp = zf.resolve()
            if rp not in seen:
                seen.add(rp)
                sources.append(rp)
    elif spec.name == "c-ares":
        extra_incs.extend(["-I", str(HEADERS_DIR / "c-ares")])

    if not sources:
        raise RuntimeError(f"No sources found for {spec.name}")

    driver = out_dir / "driver.c"
    driver.write_text("int main(void) { return 0; }\n", encoding="utf-8")

    inc_flags: list[str] = []
    for d in spec.include_dirs:
        inc_flags.extend(["-I", str(src_dir / d)])
    inc_flags.extend(extra_incs)
    def_flags = [f"-D{d}" for d in spec.defines]
    env = _zig_env()

    compile_jobs: list[tuple[list[str], Path]] = []
    objs: list[Path] = []
    for idx, src in enumerate(sources):
        obj_p = obj_dir / f"{idx:04d}_{src.stem}.o"
        objs.append(obj_p)
        if obj_p.is_file() and obj_p.stat().st_size > 0:
            continue
        cmd = [
            str(ZIG_EXE),
            "cc",
            "-target",
            triple,
            opt_flag,
            "-gdwarf-4",
            "-c",
            "-w",
            *inc_flags,
            *def_flags,
            str(src),
            "-o",
            str(obj_p),
        ]
        compile_jobs.append((cmd, obj_p))

    errors: list[str] = []
    if compile_jobs:
        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(_zig_compile_one, cmd, env) for cmd, _ in compile_jobs]
            for fut in as_completed(futs):
                err = fut.result()
                if err:
                    errors.append(err)
    if errors:
        raise RuntimeError(f"Compile errors ({len(errors)}): {errors[0]}")

    lib_a = out_dir / f"lib{spec.name}.a"
    lib_a.unlink(missing_ok=True)
    for start in range(0, len(objs), 50):
        chunk = [str(p) for p in objs[start : start + 50]]
        res_ar = subprocess.run(
            [str(ZIG_EXE), "ar", "rcs", str(lib_a), *chunk],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=180,
        )
        if res_ar.returncode != 0:
            raise RuntimeError(f"zig ar failed: {(res_ar.stderr or res_ar.stdout)[-500:]}")

    res_lnk = subprocess.run(
        [
            str(ZIG_EXE),
            "cc",
            "-target",
            triple,
            opt_flag,
            "-gdwarf-4",
            "-Wl,--no-gc-sections",
            str(driver),
            "-Wl,--whole-archive",
            str(lib_a),
            "-Wl,--no-whole-archive",
            "-lm",
            "-lpthread",
            "-o",
            str(unstripped),
        ],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if res_lnk.returncode != 0 or not unstripped.is_file():
        raise RuntimeError(
            f"Zig link failed ({triple}): {(res_lnk.stderr or res_lnk.stdout)[-800:]}"
        )

    strip_elf_debug_and_symtab(unstripped, stripped)
    return unstripped, stripped


def _extract_target(
    spec: RepoSpec, bucket: str, triple: str, opt: str, *, pure_c_v2: bool
) -> dict[str, Any]:
    out_dir = V2_BUILD_DIR / bucket / opt / spec.name
    gt_json = out_dir / f"{spec.name}_{bucket}_gt.json"
    seed_json = out_dir / f"{spec.name}_{bucket}_seed.json"
    ext_json = out_dir / f"{spec.name}_{bucket}_ext.json"

    if pure_c_v2:
        unstripped, stripped = _build_pure_c_v2_elf(spec, out_dir, triple, opt=opt)
    else:
        unstripped, stripped = _build_zig_direct_elf(
            spec, CORPUS_SRC_DIR / spec.name, out_dir, opt, triple
        )

    gt = (
        json.loads(gt_json.read_text(encoding="utf-8"))
        if gt_json.is_file()
        else run_oracle(unstripped, gt_json)
    )
    n_seed = _write_seed_rvas(spec, gt, seed_json, max_rvas=15000)
    tag = hashlib.md5(f"{bucket}/{opt}/{spec.name}".encode()).hexdigest()[:6]
    ext = _run_ghidra_seeded(
        stripped,
        seed_json,
        ext_json,
        worker_tag=f"v2_{bucket}_{opt}_{spec.name}_{tag}",
        max_functions=16000,
    )
    metrics = compute_target_metrics(gt, ext)
    return {
        "bucket": bucket,
        "repo": spec.name,
        "opt": opt,
        "lang": spec.lang,
        "target": f"elf_{bucket}",
        "gt_json": str(gt_json),
        "ext_json": str(ext_json),
        "seeded_rvas": n_seed,
        **metrics,
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Build TypePatch v2.0 MIPS32/PPC32/RISC-V/Thumb-2 + pure-C corpus"
    )
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--target-aligned-per-bucket", type=int, default=12000)
    args = ap.parse_args()

    V2_BUILD_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = V2_BUILD_DIR / "corpus_manifest.json"
    existing_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    if manifest_path.is_file():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        for r in old.get("targets") or []:
            existing_by_key[(r["bucket"], r["repo"], r.get("opt", "O2"))] = r

    results_by_key: dict[tuple[str, str, str], dict[str, Any]] = dict(existing_by_key)
    failures: list[dict[str, str]] = []
    specs_by_name = {s.name: s for s in get_repo_specs()}

    def _run_batch(label: str, tasks: list[tuple[tuple[str, str, str], Any]]) -> None:
        if not tasks:
            return
        print(f"[build_v2_corpus] Batch {label}: {len(tasks)} targets", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(fn): key for key, fn in tasks}
            for fut in as_completed(futs):
                key = futs[fut]
                try:
                    rec = fut.result()
                    results_by_key[key] = rec
                    print(
                        f"  [ok] {rec['bucket']}/{rec['opt']}/{rec['repo']}: "
                        f"aligned={rec['aligned_functions']} ({rec['alignment_rate']*100:.1f}%)",
                        flush=True,
                    )
                except Exception as exc:
                    msg = f"{type(exc).__name__}: {exc}"
                    failures.append({"key": "/".join(key), "error": msg[:800]})
                    print(f"  [FAIL] {'/'.join(key)}: {msg[:260]}", flush=True)

                payload = {
                    "targets": sorted(
                        results_by_key.values(),
                        key=lambda x: (x["bucket"], x.get("opt", "O2"), x["repo"]),
                    ),
                    "failures": failures,
                }
                manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Stage 1: New pure-C repos across all architectures (O2/Os)
    pure_c_jobs: list[tuple[str, str, str]] = [
        ("x64", "x86_64-linux-gnu", "O2"),
        ("x86_32", "x86-linux-gnu", "O2"),
        ("arm64", "aarch64-linux-gnu", "O2"),
        ("thumb", "thumb-linux-musleabihf", "Os"),
        ("mipsel", "mipsel-linux-musleabi", "O2"),
        ("mips", "mips-linux-musleabi", "O2"),
        ("ppc32", "powerpc-linux-musleabi", "O2"),
        ("riscv32", "riscv32-linux-musl", "Os"),
        ("riscv64", "riscv64-linux-gnu", "O2"),
    ]
    pure_tasks: list[tuple[tuple[str, str, str], Any]] = []
    for spec in PURE_C_V2_SPECS:
        for bucket, triple, opt in pure_c_jobs:
            k = (bucket, spec.name, opt)
            if k in results_by_key and Path(results_by_key[k]["ext_json"]).is_file():
                continue
            pure_tasks.append(
                (
                    k,
                    lambda s=spec, b=bucket, t=triple, o=opt: _extract_target(
                        s, b, t, o, pure_c_v2=True
                    ),
                )
            )
    _run_batch("pure_c_v2", pure_tasks)

    # Stage 2: Embedded + retro buckets from EXPANSION_DIRECT_REPOS
    embedded_buckets: list[tuple[str, str, list[str]]] = [
        ("thumb", "thumb-linux-musleabihf", ["Os"]),
        ("mipsel", "mipsel-linux-musleabi", ["O2", "Os"]),
        ("mips", "mips-linux-musleabi", ["O2", "Os"]),
        ("ppc32", "powerpc-linux-musleabi", ["O2", "Os"]),
        ("riscv32", "riscv32-linux-musl", ["O2", "Os"]),
        ("riscv64", "riscv64-linux-gnu", ["O2", "Os"]),
    ]
    c_heavy_os = {"sqlite3", "zstd", "zlib", "cjson"}
    for bucket, triple, opt_list in embedded_buckets:
        for opt in opt_list:
            aligned_now = sum(
                r.get("aligned_functions", 0)
                for (rb, _, _), r in results_by_key.items()
                if rb == bucket
            )
            if opt != opt_list[0] and aligned_now >= args.target_aligned_per_bucket:
                print(
                    f"[build_v2_corpus] skipping {bucket}/{opt} "
                    f"(aligned={aligned_now} >= {args.target_aligned_per_bucket})",
                    flush=True,
                )
                continue
            repo_names = (
                [r for r in EXPANSION_DIRECT_REPOS if r in c_heavy_os]
                if opt == "Os" and bucket != "thumb"
                else list(EXPANSION_DIRECT_REPOS)
            )
            btasks: list[tuple[tuple[str, str, str], Any]] = []
            for repo_name in repo_names:
                k = (bucket, repo_name, opt)
                if k in results_by_key and Path(results_by_key[k]["ext_json"]).is_file():
                    continue
                spec = specs_by_name[repo_name]
                btasks.append(
                    (
                        k,
                        lambda s=spec, b=bucket, t=triple, o=opt: _extract_target(
                            s, b, t, o, pure_c_v2=False
                        ),
                    )
                )
            _run_batch(f"{bucket}/{opt}", btasks)

    if not manifest_path.is_file():
        manifest_path.write_text(
            json.dumps({"targets": list(results_by_key.values()), "failures": failures}, indent=2),
            encoding="utf-8",
        )
    print(
        f"[build_v2_corpus] Done: {len(results_by_key)} targets, {len(failures)} failures",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
