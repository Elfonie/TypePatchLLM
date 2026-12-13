"""Build the held-out, repo-disjoint MIPS32 Benchmark (`benchmarks/mips32_suite/`).

Cross-compiles `lua`, `tinyxml2`, and `mbedtls` (from `tools/bench_src/`) for both
little-endian (`mipsel-linux-musleabi`) and big-endian (`mips-linux-musleabi`) MIPS32
at `-O2 -gdwarf-4`, extracts DWARF ground truth via `debug-oracle`, strips non-ALLOC
sections (LE & BE), decompiles with headless Ghidra 12.2, and curates ~120-160 aligned
functions with verified zero overlap against training sets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from data_factory.build_benchmark import BENCH_SRC_DIR, REPO_ROOT, run_ghidra_extract, run_oracle
from data_factory.build_full_suite import (
    MIN_CODE_LINES,
    SUITE_BUILD_DIR,
    ZIG_EXE,
    _lua_c_files,
    _mbedtls_c_files,
    _run,
    _zig_env,
    curate_suite_split,
    ensure_repos,
    load_sft_code_hashes,
    strip_elf_debug_and_symtab,
)

DEFAULT_OUT_DIR = REPO_ROOT / "benchmarks" / "mips32_suite"


def _compile_mips_split(
    split_name: str,
    target_triple: str,
    sources: list[Path],
    include_dirs: list[Path],
    driver_src: Path,
    *,
    lang_mode: str = "c",
    opt_flag: str = "-O2",
    extra_flags: list[str] | None = None,
) -> tuple[Path, Path, str]:
    """Cross-compile C/C++ sources with Zig and emit dbg + stripped ELFs."""
    if not ZIG_EXE.is_file():
        raise FileNotFoundError(f"Portable Zig compiler not found at {ZIG_EXE}")

    env = _zig_env()
    sdir = SUITE_BUILD_DIR / split_name
    obj_dir = sdir / "objs"
    shutil.rmtree(obj_dir, ignore_errors=True)
    obj_dir.mkdir(parents=True, exist_ok=True)

    inc_flags = [f"-I{inc}" for inc in include_dirs]
    subcmd = "cc" if lang_mode == "c" else "c++"
    lang_flags = [] if lang_mode == "c" else ["-fno-exceptions", "-fno-rtti"]
    base_flags = [
        str(ZIG_EXE),
        subcmd,
        "-target",
        target_triple,
        opt_flag,
        "-gdwarf-4",
        *lang_flags,
        "-c",
        "-w",
        *inc_flags,
        *(extra_flags or []),
    ]

    def _compile_one(src: Path) -> Path:
        rel_hash = hashlib.md5(str(src).encode("utf-8")).hexdigest()[:8]
        obj = obj_dir / f"{src.stem}_{rel_hash}.o"
        cmd = [*base_flags, str(src), "-o", str(obj)]
        res = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, text=True, capture_output=True)
        if res.returncode != 0 or not obj.is_file():
            raise RuntimeError(
                f"Zig compile failed ({target_triple}) for {src}: {res.stderr[-600:]}"
            )
        return obj

    with ThreadPoolExecutor(max_workers=8) as pool:
        objs = list(pool.map(_compile_one, sources))

    driver_obj = obj_dir / f"{driver_src.stem}_drv.o"
    _run([*base_flags, str(driver_src), "-o", str(driver_obj)], env=env)

    lib_a = sdir / f"lib{split_name}.a"
    lib_a.unlink(missing_ok=True)
    for start in range(0, len(objs), 50):
        chunk = [str(o) for o in objs[start : start + 50]]
        _run([str(ZIG_EXE), "ar", "rcs", str(lib_a), *chunk], env=env)

    dbg_elf = sdir / f"{split_name}_dbg"
    str_elf = sdir / f"{split_name}_stripped"
    _run(
        [
            str(ZIG_EXE),
            subcmd,
            "-target",
            target_triple,
            opt_flag,
            "-gdwarf-4",
            str(driver_obj),
            "-Wl,--whole-archive",
            str(lib_a),
            "-Wl,--no-whole-archive",
            "-lm",
            "-o",
            str(dbg_elf),
        ],
        env=env,
    )
    strip_elf_debug_and_symtab(dbg_elf, str_elf)
    ver_out = subprocess.check_output(
        [str(ZIG_EXE), subcmd, "--version"], env=env, stdin=subprocess.DEVNULL, text=True
    )
    ver = f"zig-{ver_out.strip().splitlines()[0]}"
    return dbg_elf, str_elf, ver


def _build_split(
    repo: str, endian_tag: str, triple: str, opt_flag: str = "-O2"
) -> tuple[Path, Path, str]:
    opt_tag = opt_flag.lstrip("-").lower()
    split_name = f"{repo}_{endian_tag}_elf_{opt_tag}"
    sdir = SUITE_BUILD_DIR / split_name
    sdir.mkdir(parents=True, exist_ok=True)
    if repo == "lua":
        lua_dir = BENCH_SRC_DIR / "lua"
        drv = sdir / "lua_driver.c"
        drv.write_text(
            '#include "lua.h"\n#include "lualib.h"\n#include "lauxlib.h"\n'
            "int main(void) { lua_State *L = luaL_newstate(); "
            "if (L) { luaL_openlibs(L); lua_close(L); } return 0; }\n",
            encoding="utf-8",
        )
        return _compile_mips_split(
            split_name,
            triple,
            _lua_c_files(lua_dir),
            [lua_dir],
            drv,
            lang_mode="c",
            opt_flag=opt_flag,
            extra_flags=["-DLUA_USE_LINUX"],
        )
    if repo == "tinyxml2":
        tiny_dir = BENCH_SRC_DIR / "tinyxml2"
        drv = sdir / "tiny_driver.cpp"
        drv.write_text(
            '#include <stdlib.h>\n#include <stddef.h>\n#include "tinyxml2.h"\n'
            'extern "C" void __cxa_pure_virtual() { __builtin_trap(); }\n'
            "int main() {\n"
            "  tinyxml2::XMLDocument doc;\n"
            '  doc.Parse("<root><item id=\\"1\\">hi</item></root>");\n'
            '  auto *el = doc.FirstChildElement("root");\n'
            '  return el ? el->IntAttribute("missing", 0) : 1;\n'
            "}\n",
            encoding="utf-8",
        )
        return _compile_mips_split(
            split_name,
            triple,
            [tiny_dir / "tinyxml2.cpp"],
            [tiny_dir],
            drv,
            lang_mode="cpp",
            opt_flag=opt_flag,
        )
    if repo == "mbedtls":
        mbed_dir = BENCH_SRC_DIR / "mbedtls"
        drv = sdir / "mbedtls_driver.c"
        drv.write_text(
            '#include "mbedtls/ssl.h"\n#include "mbedtls/aes.h"\n'
            "int main(void) { mbedtls_ssl_context s; mbedtls_ssl_init(&s); "
            "mbedtls_aes_context a; mbedtls_aes_init(&a); mbedtls_ssl_free(&s); return 0; }\n",
            encoding="utf-8",
        )
        return _compile_mips_split(
            split_name,
            triple,
            _mbedtls_c_files(mbed_dir),
            [mbed_dir / "include", mbed_dir / "library"],
            drv,
            lang_mode="c",
            opt_flag=opt_flag,
        )
    raise ValueError(f"Unsupported repo: {repo}")


def build_mips32_suite(out_dir: Path = DEFAULT_OUT_DIR, reuse: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    repos = ensure_repos()
    sft_hashes = load_sft_code_hashes()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "binaries").mkdir(parents=True, exist_ok=True)

    configs: list[tuple[str, str, str, tuple[str, ...], bool]] = [
        (
            "lua",
            "mipsel",
            "mipsel-linux-musleabi",
            ("lua", "aux", "add", "push", "find", "new", "set", "get", "check"),
            True,
        ),
        (
            "lua",
            "mips",
            "mips-linux-musleabi",
            ("lua", "aux", "add", "push", "find", "new", "set", "get", "check"),
            True,
        ),
        ("tinyxml2", "mipsel", "mipsel-linux-musleabi", ("XML", "tinyxml2::", "MemPool"), False),
        ("tinyxml2", "mips", "mips-linux-musleabi", ("XML", "tinyxml2::", "MemPool"), False),
        ("mbedtls", "mipsel", "mipsel-linux-musleabi", ("mbedtls_",), True),
        ("mbedtls", "mips", "mips-linux-musleabi", ("mbedtls_",), True),
    ]

    def _process_one(cfg: tuple[str, str, str, tuple[str, ...], bool]) -> dict[str, Any]:
        repo, endian_tag, triple, prefixes, allow_gt_ptr = cfg
        name = f"{repo}_{endian_tag}_elf_o2"
        sdir = SUITE_BUILD_DIR / name
        dbg_elf = sdir / f"{name}_dbg"
        str_elf = sdir / f"{name}_stripped"

        if not (reuse and dbg_elf.is_file() and str_elf.is_file()):
            dbg_elf, str_elf, ver = _build_split(repo, endian_tag, triple)
            compiler_str = f"{ver} (-O2 {endian_tag})"
        else:
            compiler_str = f"zig-0.17.1 (-O2 {endian_tag})"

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

        if ext_full.get("arch") != "mips32" or ext_full.get("abi") != "o32":
            raise RuntimeError(
                f"Expected mips32/o32 from {name}, got {ext_full.get('arch')}/{ext_full.get('abi')}"
            )

        cur_ext, cur_gt, rva_map, stats = curate_suite_split(
            split_name=name,
            extracted_payload=ext_full,
            gt_payload=gt_full,
            target_with_acc=22,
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
                "endian": endian_tag,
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
        futs = {pool.submit(_process_one, cfg): f"{cfg[0]}_{cfg[1]}_elf_o2" for cfg in configs}
        for fut, split_name in futs.items():
            try:
                res = fut.result()
                stats = res["stats"]
                total_fns += stats["selected_total"]
                manifest_splits.append(res["split"])
                print(
                    f"[MIPS32] {split_name:24s}: aligned={stats['aligned_target_total']:4d} | "
                    f"selected={stats['selected_total']:2d} "
                    f"({stats['selected_with_access']} acc / {stats['selected_zero_access']} zero)"
                    f" | structs={stats['referenced_gt_structs']}",
                    flush=True,
                )
            except Exception as exc:
                build_errors[split_name] = str(exc)[-500:]
                print(f"[MIPS32] WARN skipping {split_name}: {exc}", flush=True)

    manifest_splits.sort(key=lambda s: s["name"])

    manifest = {
        "name": "mips32_suite",
        "description": "Held-out repo-disjoint MIPS32 (mipsel + mips BE, o32 -O2) benchmark.",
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
    parser = argparse.ArgumentParser(description="Build held-out MIPS32 benchmark suite")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    manifest = build_mips32_suite(args.out, reuse=args.reuse)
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
