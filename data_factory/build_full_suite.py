"""Build the frozen, repo-disjoint Multi-Suite Benchmark (`benchmarks/ghidra_full_suite/`).

Covers:
1. Systems C (`lua`, `mbedtls`) on GCC `-O2` ELF
2. Clang `-O2` and `-Os` on `Box2D` (via portable `tools/zig/zig.exe` Clang backend)
3. 32-bit x86 MSVC PE/PDB (`tinyxml2`, `lua` via `vcvars32.bat` `cl /O2 /Zi /arch:IA32`)
4. ARM64 (`aarch64`) ELF/DWARF (`Box2D` via portable `tools/zig/zig.exe` cross-compiler)

Strictly excludes all 15 training repos + `pugixml`, drops `<10`-line stubs, verifies
zero code-hash overlap against `tools/sft_dataset_v3/{train,val_calib}.jsonl`, and
keeps stripped binaries in `benchmarks/ghidra_full_suite/binaries/` for Ghidra round-trip eval.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from data_factory.build_benchmark import (
    BENCH_BUILD_DIR,
    BENCH_SRC_DIR,
    REPO_ROOT,
    _ghidra_addr_to_rva,
    _run,
    _run_wsl,
    _to_wsl_path,
    run_ghidra_extract,
    run_oracle,
    strip_pe_debug_directory,
)
from eval.scorer import match_bases_to_gt
from serving.schema import FunctionInput

DEFAULT_OUT_DIR = REPO_ROOT / "benchmarks" / "ghidra_full_suite"
SUITE_BUILD_DIR = BENCH_BUILD_DIR / "full_suite"
ZIG_EXE = REPO_ROOT / "tools" / "zig" / "zig.exe"
ZIG_CACHE_DIR = REPO_ROOT / "tools" / "zig_cache"

FORBIDDEN_LEAK_SUBSTRS = (
    "pugixml",
    "pugi::",
    "assimp",
    "aiMesh",
    "aiNode",
    "aiScene",
    "btCollision",
    "btRigidBody",
    "draco::",
    "sqlite3",
    "flatbuffers",
    "ImGui",
    "YAML::",
    "ZSTD_",
    "leveldb::",
    "Json::",
    "rcPolyMesh",
    "dtNavMesh",
    "fmt::",
    "cJSON",
    "z_stream",
)

MIN_CODE_LINES = 10


def _zig_env() -> dict[str, str]:
    env = dict(os.environ)
    gcache = ZIG_CACHE_DIR / "global"
    lcache = ZIG_CACHE_DIR / "local"
    gcache.mkdir(parents=True, exist_ok=True)
    lcache.mkdir(parents=True, exist_ok=True)
    env["ZIG_GLOBAL_CACHE_DIR"] = str(gcache)
    env["ZIG_LOCAL_CACHE_DIR"] = str(lcache)
    return env


def strip_elf_debug_and_symtab(src_path: Path, dst_path: Path) -> None:
    """Strip non-ALLOC sections (.debug_*, .symtab, .strtab, .comment) from ELF32 or ELF64.

    Preserves all SHF_ALLOC sections and virtual addresses 1:1 across ARM32, ARM64, and x64 ELFs.
    """
    raw = bytearray(src_path.read_bytes())
    if raw[:4] != b"\x7fELF" or raw[4] not in (1, 2) or raw[5] not in (1, 2):
        raise ValueError(f"Expected 32-bit or 64-bit ELF: {src_path}")

    endian = "<" if raw[5] == 1 else ">"
    is_elf64 = raw[4] == 2
    if is_elf64:
        e_phoff, e_shoff = struct.unpack_from(f"{endian}QQ", raw, 32)
        e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(
            f"{endian}HHHHH", raw, 54
        )
        sh_fmt = f"{endian}IIQQQQIIQQ"
        shoff_hdr_off, shnum_hdr_off = 40, 58
        ehdr_end, align = 64, 8
    else:
        e_phoff, e_shoff = struct.unpack_from(f"{endian}II", raw, 28)
        e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(
            f"{endian}HHHHH", raw, 42
        )
        sh_fmt = f"{endian}IIIIIIIIII"
        shoff_hdr_off, shnum_hdr_off = 32, 46
        ehdr_end, align = 52, 4

    if e_shoff == 0 or e_shnum == 0 or e_shstrndx >= e_shnum:
        dst_path.write_bytes(bytes(raw))
        return

    shdrs = [
        list(struct.unpack_from(sh_fmt, raw, e_shoff + i * e_shentsize))
        for i in range(e_shnum)
    ]

    SHF_ALLOC = 0x2
    SHT_NULL = 0
    SHT_STRTAB = 3
    SHT_RELA = 4
    SHT_REL = 9

    keep_indices = [0]
    for i in range(1, e_shnum):
        sh_flags = shdrs[i][2]
        if i == e_shstrndx or (sh_flags & SHF_ALLOC) != 0:
            keep_indices.append(i)

    old_to_new = {old_idx: new_idx for new_idx, old_idx in enumerate(keep_indices)}

    # Keep bytes up to the highest file offset of kept SHF_ALLOC file-backed sections.
    max_alloc_end = ehdr_end
    if e_phoff and e_phnum:
        max_alloc_end = max(max_alloc_end, e_phoff + e_phnum * e_phentsize)
    for idx in keep_indices:
        if idx == 0 or idx == e_shstrndx:
            continue
        sh_type, sh_off, sh_size = shdrs[idx][1], shdrs[idx][4], shdrs[idx][5]
        if sh_type != 8:  # SHT_NOBITS
            max_alloc_end = max(max_alloc_end, sh_off + sh_size)

    out = bytearray(raw[:max_alloc_end])

    # Append retained .shstrtab cleanly after max_alloc_end.
    new_shstrndx = old_to_new[e_shstrndx]
    shstr_off_old, shstr_sz_old = shdrs[e_shstrndx][4], shdrs[e_shstrndx][5]
    new_shstr_off = len(out)
    out.extend(raw[shstr_off_old : shstr_off_old + shstr_sz_old])
    while len(out) % align != 0:
        out.append(0)

    new_shoff = len(out)
    for old_i in keep_indices:
        row = list(shdrs[old_i])
        if old_i == 0:
            out.extend(struct.pack(sh_fmt, *row))
            continue
        if old_i == e_shstrndx:
            row[1] = SHT_STRTAB
            row[4] = new_shstr_off
            row[5] = shstr_sz_old
            row[6] = 0
            row[7] = 0
        else:
            row[6] = old_to_new.get(row[6], 0) if row[6] else 0
            if row[1] in (SHT_REL, SHT_RELA) and row[7]:
                row[7] = old_to_new.get(row[7], 0)
        if row[1] == SHT_NULL and old_i != 0:
            row[4] = 0
            row[5] = 0
        out.extend(struct.pack(sh_fmt, *row))

    shoff_fmt = f"{endian}Q" if is_elf64 else f"{endian}I"
    struct.pack_into(shoff_fmt, out, shoff_hdr_off, new_shoff)
    struct.pack_into(
        f"{endian}HHH", out, shnum_hdr_off, e_shentsize, len(keep_indices), new_shstrndx
    )
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_bytes(bytes(out))


strip_elf64_debug_and_symtab = strip_elf_debug_and_symtab


def ensure_repos() -> dict[str, dict[str, str]]:
    """Verify held-out benchmark clones exist in tools/bench_src and collect SHAs."""
    repos: dict[str, dict[str, str]] = {}
    urls = {
        "box2d": ("https://github.com/erincatto/box2d.git", "v2.4.1"),
        "tinyxml2": ("https://github.com/leethomason/tinyxml2.git", "HEAD"),
        "lua": ("https://github.com/lua/lua.git", "v5.4.7"),
        "mbedtls": ("https://github.com/Mbed-TLS/mbedtls.git", "v2.28.9"),
    }
    BENCH_SRC_DIR.mkdir(parents=True, exist_ok=True)
    for name, (url, ref) in urls.items():
        rdir = BENCH_SRC_DIR / name
        if not (rdir / ".git").is_dir():
            cmd = ["git", "clone", "--depth", "1"]
            if ref != "HEAD":
                cmd.extend(["--branch", ref])
            cmd.extend([url, str(rdir)])
            _run(cmd)
        sha = subprocess.check_output(
            ["git", "-C", str(rdir), "rev-parse", "--short", "HEAD"], text=True
        ).strip()
        repos[name] = {"repo": url.removesuffix(".git"), "ref": ref, "commit": sha}
    return repos


def _lua_c_files(lua_dir: Path) -> list[Path]:
    exclude = {"lua.c", "luac.c", "onelua.c", "ltests.c"}
    return sorted(p for p in lua_dir.glob("*.c") if p.name not in exclude)


def _mbedtls_c_files(mbed_dir: Path) -> list[Path]:
    return sorted((mbed_dir / "library").glob("*.c"))


def _box2d_cpp_files(box2d_dir: Path) -> list[Path]:
    return sorted((box2d_dir / "src").rglob("*.cpp"))


def _compile_zig_archive_split(
    split_name: str,
    target_triple: str,
    opt_flag: str,
    sources: list[Path],
    include_dirs: list[Path],
    driver_src: Path,
    lang_mode: str = "cpp",
    extra_flags: list[str] | None = None,
) -> tuple[Path, Path, str]:
    """Compile C/C++ sources with portable Zig Clang backend and emit debug + stripped ELFs."""
    if not ZIG_EXE.is_file():
        raise FileNotFoundError(f"Portable Zig compiler not found at {ZIG_EXE}")

    env = _zig_env()
    sdir = SUITE_BUILD_DIR / split_name
    obj_dir = sdir / "objs"
    shutil.rmtree(obj_dir, ignore_errors=True)
    obj_dir.mkdir(parents=True, exist_ok=True)

    inc_flags = [f"-I{inc}" for inc in include_dirs]
    compiler_subcmd = "cc" if lang_mode == "c" else "c++"
    lang_flags = [] if lang_mode == "c" else ["-fno-exceptions", "-fno-rtti"]
    base_flags = [
        str(ZIG_EXE),
        compiler_subcmd,
        "-target",
        target_triple,
        opt_flag,
        "-gdwarf-4",
        *lang_flags,
        "-c",
        *inc_flags,
        *(extra_flags or []),
    ]

    def _compile_one(src: Path) -> Path:
        rel_hash = hashlib.md5(str(src).encode("utf-8")).hexdigest()[:8]
        obj = obj_dir / f"{src.stem}_{rel_hash}.o"
        cmd = [*base_flags, str(src), "-o", str(obj)]
        res = subprocess.run(cmd, env=env, text=True, capture_output=True)
        if res.returncode != 0 or not obj.is_file():
            raise RuntimeError(f"Zig compile failed for {src}: {res.stderr}")
        return obj

    with ThreadPoolExecutor(max_workers=8) as pool:
        objs = list(pool.map(_compile_one, sources))

    driver_obj = obj_dir / f"{driver_src.stem}_drv.o"
    _run([*base_flags, str(driver_src), "-o", str(driver_obj)], env=env)

    lib_a = sdir / f"lib{split_name}.a"
    lib_a.unlink(missing_ok=True)
    _run([str(ZIG_EXE), "ar", "rcs", str(lib_a), *[str(o) for o in objs]], env=env)

    dbg_elf = sdir / f"{split_name}_dbg"
    str_elf = sdir / f"{split_name}_stripped"
    _run(
        [
            str(ZIG_EXE),
            "cc",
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
        [str(ZIG_EXE), compiler_subcmd, "--version"], env=env, text=True
    )
    ver = f"zig-{ver_out.strip().splitlines()[0]}"
    return dbg_elf, str_elf, ver


def build_lua_gcc_x64_o2() -> tuple[Path, Path, str]:
    split_name = "lua_gcc_x64_o2"
    lua_dir = BENCH_SRC_DIR / "lua"
    sdir = SUITE_BUILD_DIR / split_name
    sdir.mkdir(parents=True, exist_ok=True)
    drv = sdir / "lua_driver.c"
    drv.write_text(
        '#include "lua.h"\n#include "lualib.h"\n#include "lauxlib.h"\n'
        "int main(void) { lua_State *L = luaL_newstate(); "
        "if (L) { luaL_openlibs(L); lua_close(L); } return 0; }\n",
        encoding="utf-8",
    )

    c_files = _lua_c_files(lua_dir)
    wsl_src = _to_wsl_path(lua_dir)
    wsl_sdir = _to_wsl_path(sdir)
    wsl_drv = _to_wsl_path(drv)
    dbg = sdir / f"{split_name}_dbg"
    strp = sdir / f"{split_name}_stripped"
    wsl_dbg = _to_wsl_path(dbg)
    wsl_str = _to_wsl_path(strp)

    c_names = "\n".join(f'  "{_to_wsl_path(p)}"' for p in c_files)
    sh_path = sdir / "build.sh"
    sh_content = (
        "#!/usr/bin/env bash\n"
        "set -e\n"
        f'mkdir -p "{wsl_sdir}/objs"\n'
        f'rm -f "{wsl_sdir}/objs/"*.o "{wsl_sdir}/liblua.a"\n'
        "SRCS=(\n"
        f"{c_names}\n"
        ")\n"
        'for f in "${SRCS[@]}"; do\n'
        '  b=$(basename "$f" .c)\n'
        f'  gcc -O2 -gdwarf-4 -DLUA_USE_LINUX -I"{wsl_src}" -c "$f" -o "{wsl_sdir}/objs/${{b}}.o"\n'
        "done\n"
        f'ar rcs "{wsl_sdir}/liblua.a" "{wsl_sdir}/objs/"*.o\n'
        f'gcc -O2 -gdwarf-4 -I"{wsl_src}" "{wsl_drv}" '
        f'-Wl,--whole-archive "{wsl_sdir}/liblua.a" -Wl,--no-whole-archive '
        f'-lm -ldl -o "{wsl_dbg}"\n'
        f'strip --strip-all "{wsl_dbg}" -o "{wsl_str}"\n'
        "gcc --version | head -n 1\n"
    )
    sh_path.write_text(sh_content, encoding="utf-8", newline="\n")
    ver = _run_wsl(f'bash "{wsl_sdir}/build.sh"').strip().splitlines()[0]
    return dbg, strp, ver


def build_mbedtls_gcc_x64_o2() -> tuple[Path, Path, str]:
    split_name = "mbedtls_gcc_x64_o2"
    mbed_dir = BENCH_SRC_DIR / "mbedtls"
    sdir = SUITE_BUILD_DIR / split_name
    sdir.mkdir(parents=True, exist_ok=True)
    drv = sdir / "mbedtls_driver.c"
    drv.write_text(
        '#include "mbedtls/ssl.h"\n#include "mbedtls/aes.h"\n'
        "int main(void) { mbedtls_ssl_context s; mbedtls_ssl_init(&s); "
        "mbedtls_aes_context a; mbedtls_aes_init(&a); mbedtls_ssl_free(&s); return 0; }\n",
        encoding="utf-8",
    )

    c_files = _mbedtls_c_files(mbed_dir)
    wsl_inc = _to_wsl_path(mbed_dir / "include")
    wsl_lib_inc = _to_wsl_path(mbed_dir / "library")
    wsl_sdir = _to_wsl_path(sdir)
    wsl_drv = _to_wsl_path(drv)
    dbg = sdir / f"{split_name}_dbg"
    strp = sdir / f"{split_name}_stripped"
    wsl_dbg = _to_wsl_path(dbg)
    wsl_str = _to_wsl_path(strp)

    c_names = "\n".join(f'  "{_to_wsl_path(p)}"' for p in c_files)
    sh_path = sdir / "build.sh"
    sh_content = (
        "#!/usr/bin/env bash\n"
        "set -e\n"
        f'mkdir -p "{wsl_sdir}/objs"\n'
        f'rm -f "{wsl_sdir}/objs/"*.o "{wsl_sdir}/libmbed.a"\n'
        "SRCS=(\n"
        f"{c_names}\n"
        ")\n"
        'for f in "${SRCS[@]}"; do\n'
        '  b=$(basename "$f" .c)\n'
        f'  gcc -O2 -gdwarf-4 -I"{wsl_inc}" -I"{wsl_lib_inc}" -c "$f" '
        f'-o "{wsl_sdir}/objs/${{b}}.o"\n'
        "done\n"
        f'ar rcs "{wsl_sdir}/libmbed.a" "{wsl_sdir}/objs/"*.o\n'
        f'gcc -O2 -gdwarf-4 -I"{wsl_inc}" "{wsl_drv}" '
        f'-Wl,--whole-archive "{wsl_sdir}/libmbed.a" -Wl,--no-whole-archive -lm -o "{wsl_dbg}"\n'
        f'strip --strip-all "{wsl_dbg}" -o "{wsl_str}"\n'
        "gcc --version | head -n 1\n"
    )
    sh_path.write_text(sh_content, encoding="utf-8", newline="\n")
    ver = _run_wsl(f'bash "{wsl_sdir}/build.sh"').strip().splitlines()[0]
    return dbg, strp, ver


def build_box2d_zig(split_name: str, target_triple: str, opt_flag: str) -> tuple[Path, Path, str]:
    box2d_dir = BENCH_SRC_DIR / "box2d"
    sdir = SUITE_BUILD_DIR / split_name
    sdir.mkdir(parents=True, exist_ok=True)
    drv = sdir / "box2d_driver.cpp"
    drv.write_text(
        '#include <stdlib.h>\n#include <stddef.h>\n#include "box2d/box2d.h"\n'
        'extern "C" void __cxa_pure_virtual() { __builtin_trap(); }\n'
        "void operator delete(void* p) noexcept { free(p); }\n"
        "void operator delete(void* p, size_t) noexcept { free(p); }\n"
        "int main() { b2Vec2 g(0.0f, -9.8f); b2World w(g); return w.GetBodyCount(); }\n",
        encoding="utf-8",
    )
    return _compile_zig_archive_split(
        split_name=split_name,
        target_triple=target_triple,
        opt_flag=opt_flag,
        sources=_box2d_cpp_files(box2d_dir),
        include_dirs=[box2d_dir / "include", box2d_dir / "src"],
        driver_src=drv,
        lang_mode="cpp",
    )


def build_lua_zig(split_name: str, target_triple: str, opt_flag: str) -> tuple[Path, Path, str]:
    lua_dir = BENCH_SRC_DIR / "lua"
    sdir = SUITE_BUILD_DIR / split_name
    sdir.mkdir(parents=True, exist_ok=True)
    drv = sdir / "lua_driver.c"
    drv.write_text(
        '#include "lua.h"\n#include "lualib.h"\n#include "lauxlib.h"\n'
        "int main(void) { lua_State *L = luaL_newstate(); "
        "if (L) { luaL_openlibs(L); lua_close(L); } return 0; }\n",
        encoding="utf-8",
    )
    return _compile_zig_archive_split(
        split_name=split_name,
        target_triple=target_triple,
        opt_flag=opt_flag,
        sources=_lua_c_files(lua_dir),
        include_dirs=[lua_dir],
        driver_src=drv,
        lang_mode="c",
        extra_flags=["-DLUA_USE_LINUX"],
    )


def build_rust_bench_splits() -> tuple[dict[str, tuple[Path, Path, Path]], str]:
    crate_dir = BENCH_SRC_DIR / "rust_bench"
    if not (crate_dir / "Cargo.toml").is_file():
        raise FileNotFoundError(f"Rust benchmark crate missing: {crate_dir}")
    _run(["cargo", "build", "--release", "--bins"], cwd=crate_dir)
    ver = subprocess.check_output(["rustc", "--version"], text=True).strip()
    rel_dir = crate_dir / "target" / "release"

    out: dict[str, tuple[Path, Path, Path]] = {}
    for bin_name, split_name in (
        ("bench_pulldown", "rust_pulldown_cmark_x64_msvc_o2"),
        ("bench_miniz", "rust_miniz_oxide_x64_msvc_o2"),
    ):
        sdir = SUITE_BUILD_DIR / split_name
        sdir.mkdir(parents=True, exist_ok=True)
        dbg_exe = rel_dir / f"{bin_name}.exe"
        pdb_path = rel_dir / f"{bin_name}.pdb"
        str_exe = sdir / f"{split_name}_stripped.exe"
        strip_pe_debug_directory(dbg_exe, str_exe)
        out[split_name] = (dbg_exe, pdb_path, str_exe)
    return out, ver


def _find_vcvars32() -> Path:
    cand = Path(
        r"C:\Program Files (x86)\Microsoft Visual Studio\18"
        r"\BuildTools\VC\Auxiliary\Build\vcvars32.bat"
    )
    if cand.is_file():
        return cand
    raise FileNotFoundError(f"vcvars32.bat not found at {cand}")


def build_msvc_x86_split(
    split_name: str,
    sources: list[Path],
    include_dirs: list[Path],
    driver_src: Path,
    cpp_eh: bool = True,
) -> tuple[Path, Path, Path, str]:
    sdir = SUITE_BUILD_DIR / split_name
    obj_dir = sdir / "objs"
    shutil.rmtree(obj_dir, ignore_errors=True)
    obj_dir.mkdir(parents=True, exist_ok=True)

    vcvars = _find_vcvars32()
    dbg_exe = sdir / f"{split_name}_dbg.exe"
    pdb_path = sdir / f"{split_name}_dbg.pdb"
    str_exe = sdir / f"{split_name}_stripped.exe"

    inc_flags = " ".join(f'/I "{inc}"' for inc in include_dirs)
    eh_flag = "/EHsc " if cpp_eh else ""
    src_args = " ".join(f'"{s}"' for s in [*sources, driver_src])

    bat_path = sdir / f"build_{split_name}.bat"
    bat_path.write_text(
        "@echo off\n"
        f'call "{vcvars}"\n'
        "if %errorlevel% neq 0 exit /b %errorlevel%\n"
        f'cl /nologo /O2 /Zi /arch:IA32 /MD {eh_flag}{inc_flags} {src_args} '
        f'/Fo:"{obj_dir}\\\\" /Fd:"{pdb_path}" /Fe:"{dbg_exe}" '
        f'/link /OPT:NOREF /DEBUG:FULL /PDB:"{pdb_path}"\n'
        "if %errorlevel% neq 0 exit /b %errorlevel%\n"
        "cl 2>&1\n",
        encoding="utf-8",
    )
    print(f"[build_full_suite] [MSVC x86] {bat_path}", flush=True)
    res = subprocess.run(["cmd", "/c", str(bat_path)], text=True, capture_output=True)
    if res.returncode != 0 or not dbg_exe.is_file() or not pdb_path.is_file():
        raise RuntimeError(
            f"MSVC x86 build failed for {split_name}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )

    strip_pe_debug_directory(dbg_exe, str_exe)
    msvc_ver = next(
        (
            ln.strip()
            for ln in (res.stdout + "\n" + res.stderr).splitlines()
            if "Compiler Version" in ln
        ),
        "MSVC x86 cl.exe",
    )
    return dbg_exe, pdb_path, str_exe, msvc_ver


def build_tinyxml2_x86_msvc_o2() -> tuple[Path, Path, Path, str]:
    tiny_dir = BENCH_SRC_DIR / "tinyxml2"
    sdir = SUITE_BUILD_DIR / "tinyxml2_msvc_x86_o2"
    sdir.mkdir(parents=True, exist_ok=True)
    drv = sdir / "tiny_driver.cpp"
    drv.write_text(
        '#include "tinyxml2.h"\n'
        "int main() { tinyxml2::XMLDocument d; return d.ErrorID(); }\n",
        encoding="utf-8",
    )
    return build_msvc_x86_split(
        split_name="tinyxml2_msvc_x86_o2",
        sources=[tiny_dir / "tinyxml2.cpp"],
        include_dirs=[tiny_dir],
        driver_src=drv,
        cpp_eh=True,
    )


def build_lua_x86_msvc_o2() -> tuple[Path, Path, Path, str]:
    lua_dir = BENCH_SRC_DIR / "lua"
    sdir = SUITE_BUILD_DIR / "lua_msvc_x86_o2"
    sdir.mkdir(parents=True, exist_ok=True)
    drv = sdir / "lua_driver.c"
    drv.write_text(
        '#include "lua.h"\n#include "lualib.h"\n#include "lauxlib.h"\n'
        "int main(void) { lua_State *L = luaL_newstate(); "
        "if (L) { luaL_openlibs(L); lua_close(L); } return 0; }\n",
        encoding="utf-8",
    )
    return build_msvc_x86_split(
        split_name="lua_msvc_x86_o2",
        sources=_lua_c_files(lua_dir),
        include_dirs=[lua_dir],
        driver_src=drv,
        cpp_eh=False,
    )


def _norm_code_hash(code: str) -> str:
    collapsed = re.sub(r"\s+", " ", code.strip())
    return hashlib.sha256(collapsed.encode("utf-8")).hexdigest()


def load_sft_code_hashes() -> set[str]:
    hashes: set[str] = set()
    sft_dir = REPO_ROOT / "tools" / "sft_dataset_v3"
    for fname in ("train.jsonl", "val_calib.jsonl"):
        p = sft_dir / fname
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("code_sha256"):
                    hashes.add(str(rec["code_sha256"]))
                code = str(rec.get("code") or "")
                if not code and rec.get("prompt"):
                    txt = str(rec["prompt"])
                    if "<|code|>" in txt and "<|access|>" in txt:
                        code = txt.split("<|code|>", 1)[1].split("<|access|>", 1)[0]
                if not code:
                    for m in rec.get("messages") or []:
                        if m.get("role") == "user":
                            txt = str(m.get("content") or "")
                            if "<|code|>" in txt and "<|access|>" in txt:
                                code = txt.split("<|code|>", 1)[1].split("<|access|>", 1)[0]
                                break
                if code.strip():
                    hashes.add(_norm_code_hash(code))
    return hashes


def _is_target_symbol(
    gt_fn: dict[str, Any],
    gt_structs: dict[str, Any],
    symbol_prefixes: tuple[str, ...],
    allow_all_user_with_gt_structs: bool = False,
) -> bool:
    dm = str(gt_fn.get("demangled_name") or "")
    raw = str(gt_fn.get("name") or "")
    if raw == "main" or raw.startswith("__") or dm.startswith("_"):
        return False
    if symbol_prefixes and any(
        dm.startswith(p) or raw.startswith(p) or f"::{p}" in dm for p in symbol_prefixes
    ):
        return True
    if allow_all_user_with_gt_structs:
        for gp in gt_fn.get("params") or []:
            pts = gp.get("points_to_struct")
            if pts and pts in gt_structs:
                return True
    return False


def _nonempty_line_count(code: str) -> int:
    return sum(1 for ln in code.splitlines() if ln.strip())


def curate_suite_split(
    split_name: str,
    extracted_payload: dict[str, Any],
    gt_payload: dict[str, Any],
    target_with_acc: int,
    target_zero_acc: int,
    symbol_prefixes: tuple[str, ...],
    sft_hashes: set[str],
    allow_all_user_with_gt_structs: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str], dict[str, Any]]:
    gt_structs = dict(gt_payload.get("structs") or {})
    gt_fns_by_rva = {str(gf["rva"]).lower(): gf for gf in (gt_payload.get("functions") or [])}
    sanitized_items: list[dict[str, Any]] = []
    for raw_item in extracted_payload.get("functions") or []:
        item = dict(raw_item)
        item["accesses"] = [
            acc
            for acc in (raw_item.get("accesses") or [])
            if 0 <= int(acc.get("offset", -1)) <= 0x100000
        ]
        sanitized_items.append(item)
    raw_funcs = [FunctionInput.model_validate(item) for item in sanitized_items]
    raw_by_addr = {str(item["addr"]): item for item in sanitized_items}

    aligned_with_acc: list[tuple[int, dict[str, Any], FunctionInput, dict[str, Any], str]] = []
    aligned_zero_acc: list[tuple[dict[str, Any], FunctionInput, dict[str, Any], str]] = []
    leaked_names = 0
    leaked_target_names = 0
    dropped_short = 0
    dropped_hash_overlap = 0
    total_aligned_target = 0
    in_bounds_accs = 0
    total_matched_accs = 0

    for fn in raw_funcs:
        is_ghidra_auto = fn.name.startswith(("FUN_", "caseD_", "switchD_", "Unwind@"))
        if not is_ghidra_auto:
            leaked_names += 1
        if not fn.name.startswith("FUN_"):
            # Check if a real target symbol accidentally kept a non-auto name.
            if not is_ghidra_auto and not fn.name.startswith(("_", "`", "guard_")):
                rva_chk = _ghidra_addr_to_rva(fn.addr, gt_payload).lower()
                gt_chk = gt_fns_by_rva.get(rva_chk)
                if gt_chk and _is_target_symbol(
                    gt_chk, gt_structs, symbol_prefixes, allow_all_user_with_gt_structs
                ):
                    leaked_target_names += 1
            continue
        rva = _ghidra_addr_to_rva(fn.addr, gt_payload).lower()
        gt_fn = gt_fns_by_rva.get(rva)
        if gt_fn is None:
            continue
        if not _is_target_symbol(
            gt_fn, gt_structs, symbol_prefixes, allow_all_user_with_gt_structs
        ):
            continue

        # Anti-leakage check against forbidden training repo identifiers.
        dm_text = f"{gt_fn.get('demangled_name', '')} {gt_fn.get('name', '')}"
        if any(bad in dm_text for bad in FORBIDDEN_LEAK_SUBSTRS):
            raise RuntimeError(
                f"Forbidden training-repo symbol leaked into {split_name}: {dm_text}"
            )

        total_aligned_target += 1
        if _nonempty_line_count(fn.code) < MIN_CODE_LINES:
            dropped_short += 1
            continue
        if _norm_code_hash(fn.code) in sft_hashes:
            dropped_hash_overlap += 1
            continue

        raw_item = raw_by_addr[fn.addr]
        if fn.accesses:
            matches = match_bases_to_gt(fn, gt_fn, gt_structs)
            if not matches:
                continue
            matched_acc_cnt = 0
            in_b_cnt = 0
            has_ptr_or_vtbl = False
            for base_id, (_, st) in matches.items():
                st_sz = int(st.get("size") or 0)
                flat_kinds = {
                    (int(f["offset"]), int(f["sz"])): str(f["kind"])
                    for f in (st.get("flat_fields") or [])
                }
                for acc in fn.accesses:
                    if acc.base != base_id:
                        continue
                    matched_acc_cnt += 1
                    if 0 <= acc.offset < st_sz:
                        in_b_cnt += 1
                    if flat_kinds.get((acc.offset, acc.size)) in {"ptr", "vtbl"}:
                        has_ptr_or_vtbl = True
            total_matched_accs += matched_acc_cnt
            in_bounds_accs += in_b_cnt
            if in_b_cnt == 0:
                continue
            richness = (
                (100 if has_ptr_or_vtbl else 0)
                + 20 * len(matches)
                + 5 * in_b_cnt
                + (10 if fn.graph.strings or fn.graph.callees else 0)
                + min(20, _nonempty_line_count(fn.code) // 3)
            )
            aligned_with_acc.append((richness, raw_item, fn, gt_fn, rva))
        elif len(fn.params) > 0:
            aligned_zero_acc.append((raw_item, fn, gt_fn, rva))

    aligned_with_acc.sort(key=lambda t: (-t[0], t[4]))
    aligned_zero_acc.sort(key=lambda t: t[3])

    chosen_with = aligned_with_acc[:target_with_acc]
    rem_zero = max(0, (target_with_acc + target_zero_acc) - len(chosen_with))
    chosen_zero = aligned_zero_acc[: min(target_zero_acc, rem_zero)]
    if len(chosen_with) + len(chosen_zero) < (target_with_acc + target_zero_acc):
        extra_with = aligned_with_acc[
            len(chosen_with) : (target_with_acc + target_zero_acc) - len(chosen_zero)
        ]
        chosen_with.extend(extra_with)

    selected_items = [t[1] for t in chosen_with] + [t[0] for t in chosen_zero]
    selected_gt_fns = [t[3] for t in chosen_with] + [t[2] for t in chosen_zero]
    rva_map = {fn.addr: rva for (_, _, fn, _, rva) in chosen_with}
    for _, fn, _, rva in chosen_zero:
        rva_map[fn.addr] = rva

    order = sorted(range(len(selected_items)), key=lambda i: int(selected_items[i]["addr"], 16))
    selected_items = [selected_items[i] for i in order]
    selected_gt_fns = [selected_gt_fns[i] for i in order]

    needed_structs: set[str] = set()
    queue: list[str] = []
    for gf in selected_gt_fns:
        for gp in gf.get("params") or []:
            pts = gp.get("points_to_struct")
            if pts and pts in gt_structs and pts not in needed_structs:
                needed_structs.add(pts)
                queue.append(pts)
    while queue:
        cur = queue.pop()
        st = gt_structs.get(cur)
        if not st:
            continue
        for fld in (st.get("fields") or []) + (st.get("flat_fields") or []):
            pts = fld.get("ptr_to")
            if pts and pts in gt_structs and pts not in needed_structs:
                needed_structs.add(pts)
                queue.append(pts)
    trimmed_structs = {k: gt_structs[k] for k in sorted(needed_structs)}

    in_bounds_rate = (in_bounds_accs / total_matched_accs) if total_matched_accs else 0.0
    stats = {
        "split": split_name,
        "ghidra_extracted_total": len(raw_funcs),
        "leaked_non_fun_names": leaked_target_names,
        "non_fun_crt_or_synth": leaked_names,
        "aligned_target_total": total_aligned_target,
        "dropped_short_lt10": dropped_short,
        "dropped_hash_overlap": dropped_hash_overlap,
        "candidates_with_access": len(aligned_with_acc),
        "candidates_zero_access": len(aligned_zero_acc),
        "selected_with_access": len(chosen_with),
        "selected_zero_access": len(chosen_zero),
        "selected_total": len(selected_items),
        "referenced_gt_structs": len(trimmed_structs),
        "matched_access_in_bounds_rate": round(in_bounds_rate, 4),
    }
    print(f"[build_full_suite] {split_name} stats: {json.dumps(stats)}", flush=True)
    if leaked_target_names > 0:
        raise RuntimeError(f"Leaked {leaked_target_names} target symbol names in {split_name}")
    if any(not str(it["name"]).startswith("FUN_") for it in selected_items):
        raise RuntimeError(f"Selected non-FUN_ name in {split_name}")
    if len(selected_items) == 0:
        raise RuntimeError(f"No functions curated for {split_name}")
    if in_bounds_rate < 0.85:
        raise RuntimeError(
            f"Sanity gate failed for {split_name}: in_bounds_rate={in_bounds_rate:.3f} < 0.85"
        )

    curated_extracted = {
        "arch": extracted_payload["arch"],
        "abi": extracted_payload["abi"],
        "bitness": extracted_payload["bitness"],
        "functions": selected_items,
    }
    curated_gt = {
        "binary_path": gt_payload["binary_path"],
        "format": gt_payload["format"],
        "arch": gt_payload["arch"],
        "abi": gt_payload["abi"],
        "bitness": gt_payload["bitness"],
        "image_base": gt_payload["image_base"],
        "is_pie": gt_payload["is_pie"],
        "structs": trimmed_structs,
        "functions": selected_gt_fns,
    }
    return curated_extracted, curated_gt, rva_map, stats


def build_full_suite(out_dir: Path = DEFAULT_OUT_DIR, reuse: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_out_dir = out_dir / "binaries"
    bin_out_dir.mkdir(parents=True, exist_ok=True)
    SUITE_BUILD_DIR.mkdir(parents=True, exist_ok=True)

    repos = ensure_repos()
    sft_hashes = load_sft_code_hashes()
    print(
        f"[build_full_suite] Loaded {len(sft_hashes)} SFT v3 code hashes for anti-leakage check.",
        flush=True,
    )

    specs: list[dict[str, Any]] = []

    if reuse and (SUITE_BUILD_DIR / "lua_gcc_x64_o2" / "lua_gcc_x64_o2_stripped").is_file():
        b_lua_dbg = SUITE_BUILD_DIR / "lua_gcc_x64_o2" / "lua_gcc_x64_o2_dbg"
        b_lua_str = SUITE_BUILD_DIR / "lua_gcc_x64_o2" / "lua_gcc_x64_o2_stripped"
        gcc_ver = "gcc (Ubuntu 11.4.0)"
    else:
        b_lua_dbg, b_lua_str, gcc_ver = build_lua_gcc_x64_o2()
    specs.append(
        {
            "name": "lua_gcc_x64_o2",
            "repo": "lua",
            "compiler": gcc_ver,
            "dbg": b_lua_dbg,
            "pdb": None,
            "stripped": b_lua_str,
            "ext": "",
            "target_with": 42,
            "target_zero": 8,
            "prefixes": ("lua", "aux", "add", "push", "find", "new", "set", "get", "check"),
            "allow_gt_ptr": True,
        }
    )

    if reuse and (SUITE_BUILD_DIR / "mbedtls_gcc_x64_o2" / "mbedtls_gcc_x64_o2_stripped").is_file():
        b_mbed_dbg = SUITE_BUILD_DIR / "mbedtls_gcc_x64_o2" / "mbedtls_gcc_x64_o2_dbg"
        b_mbed_str = SUITE_BUILD_DIR / "mbedtls_gcc_x64_o2" / "mbedtls_gcc_x64_o2_stripped"
    else:
        b_mbed_dbg, b_mbed_str, _ = build_mbedtls_gcc_x64_o2()
    specs.append(
        {
            "name": "mbedtls_gcc_x64_o2",
            "repo": "mbedtls",
            "compiler": gcc_ver,
            "dbg": b_mbed_dbg,
            "pdb": None,
            "stripped": b_mbed_str,
            "ext": "",
            "target_with": 42,
            "target_zero": 8,
            "prefixes": ("mbedtls_",),
            "allow_gt_ptr": True,
        }
    )

    if reuse and (SUITE_BUILD_DIR / "box2d_clang_x64_o2" / "box2d_clang_x64_o2_stripped").is_file():
        b_c_o2_dbg = SUITE_BUILD_DIR / "box2d_clang_x64_o2" / "box2d_clang_x64_o2_dbg"
        b_c_o2_str = SUITE_BUILD_DIR / "box2d_clang_x64_o2" / "box2d_clang_x64_o2_stripped"
        zig_ver = "zig-0.17.1 Clang"
    else:
        b_c_o2_dbg, b_c_o2_str, zig_ver = build_box2d_zig(
            "box2d_clang_x64_o2", "x86_64-linux-gnu", "-O2"
        )
    specs.append(
        {
            "name": "box2d_clang_x64_o2",
            "repo": "box2d",
            "compiler": f"{zig_ver} (-O2 x64)",
            "dbg": b_c_o2_dbg,
            "pdb": None,
            "stripped": b_c_o2_str,
            "ext": "",
            "target_with": 34,
            "target_zero": 6,
            "prefixes": ("b2",),
            "allow_gt_ptr": False,
        }
    )

    if reuse and (SUITE_BUILD_DIR / "box2d_clang_x64_os" / "box2d_clang_x64_os_stripped").is_file():
        b_c_os_dbg = SUITE_BUILD_DIR / "box2d_clang_x64_os" / "box2d_clang_x64_os_dbg"
        b_c_os_str = SUITE_BUILD_DIR / "box2d_clang_x64_os" / "box2d_clang_x64_os_stripped"
    else:
        b_c_os_dbg, b_c_os_str, _ = build_box2d_zig("box2d_clang_x64_os", "x86_64-linux-gnu", "-Os")
    specs.append(
        {
            "name": "box2d_clang_x64_os",
            "repo": "box2d",
            "compiler": f"{zig_ver} (-Os x64)",
            "dbg": b_c_os_dbg,
            "pdb": None,
            "stripped": b_c_os_str,
            "ext": "",
            "target_with": 34,
            "target_zero": 6,
            "prefixes": ("b2",),
            "allow_gt_ptr": False,
        }
    )

    tx_dir = SUITE_BUILD_DIR / "tinyxml2_msvc_x86_o2"
    if reuse and (tx_dir / "tinyxml2_msvc_x86_o2_stripped.exe").is_file():
        tx_x86_dbg = tx_dir / "tinyxml2_msvc_x86_o2_dbg.exe"
        tx_x86_pdb = tx_dir / "tinyxml2_msvc_x86_o2_dbg.pdb"
        tx_x86_str = tx_dir / "tinyxml2_msvc_x86_o2_stripped.exe"
        msvc_x86_ver = "MSVC cl.exe 19.51 (x86)"
    else:
        tx_x86_dbg, tx_x86_pdb, tx_x86_str, msvc_x86_ver = build_tinyxml2_x86_msvc_o2()
    specs.append(
        {
            "name": "tinyxml2_msvc_x86_o2",
            "repo": "tinyxml2",
            "compiler": f"{msvc_x86_ver} (/O2 /arch:IA32 x86)",
            "dbg": tx_x86_dbg,
            "pdb": tx_x86_pdb,
            "stripped": tx_x86_str,
            "ext": ".exe",
            "target_with": 34,
            "target_zero": 6,
            "prefixes": ("tinyxml2::",),
            "allow_gt_ptr": False,
        }
    )

    if reuse and (SUITE_BUILD_DIR / "lua_msvc_x86_o2" / "lua_msvc_x86_o2_stripped.exe").is_file():
        lua_x86_dbg = SUITE_BUILD_DIR / "lua_msvc_x86_o2" / "lua_msvc_x86_o2_dbg.exe"
        lua_x86_pdb = SUITE_BUILD_DIR / "lua_msvc_x86_o2" / "lua_msvc_x86_o2_dbg.pdb"
        lua_x86_str = SUITE_BUILD_DIR / "lua_msvc_x86_o2" / "lua_msvc_x86_o2_stripped.exe"
    else:
        lua_x86_dbg, lua_x86_pdb, lua_x86_str, _ = build_lua_x86_msvc_o2()
    specs.append(
        {
            "name": "lua_msvc_x86_o2",
            "repo": "lua",
            "compiler": f"{msvc_x86_ver} (/O2 /arch:IA32 x86)",
            "dbg": lua_x86_dbg,
            "pdb": lua_x86_pdb,
            "stripped": lua_x86_str,
            "ext": ".exe",
            "target_with": 34,
            "target_zero": 6,
            "prefixes": ("lua", "aux", "add", "push", "find", "new", "set", "get", "check"),
            "allow_gt_ptr": True,
        }
    )

    if reuse and (SUITE_BUILD_DIR / "box2d_arm64_elf_o2" / "box2d_arm64_elf_o2_stripped").is_file():
        b_arm_dbg = SUITE_BUILD_DIR / "box2d_arm64_elf_o2" / "box2d_arm64_elf_o2_dbg"
        b_arm_str = SUITE_BUILD_DIR / "box2d_arm64_elf_o2" / "box2d_arm64_elf_o2_stripped"
    else:
        b_arm_dbg, b_arm_str, _ = build_box2d_zig("box2d_arm64_elf_o2", "aarch64-linux-gnu", "-O2")
    specs.append(
        {
            "name": "box2d_arm64_elf_o2",
            "repo": "box2d",
            "compiler": f"{zig_ver} (-O2 aarch64)",
            "dbg": b_arm_dbg,
            "pdb": None,
            "stripped": b_arm_str,
            "ext": "",
            "target_with": 34,
            "target_zero": 6,
            "prefixes": ("b2",),
            "allow_gt_ptr": False,
        }
    )

    if reuse and (SUITE_BUILD_DIR / "box2d_arm32_elf_o2" / "box2d_arm32_elf_o2_stripped").is_file():
        b_a32_dbg = SUITE_BUILD_DIR / "box2d_arm32_elf_o2" / "box2d_arm32_elf_o2_dbg"
        b_a32_str = SUITE_BUILD_DIR / "box2d_arm32_elf_o2" / "box2d_arm32_elf_o2_stripped"
    else:
        b_a32_dbg, b_a32_str, _ = build_box2d_zig(
            "box2d_arm32_elf_o2", "arm-linux-gnueabihf", "-O2"
        )
    specs.append(
        {
            "name": "box2d_arm32_elf_o2",
            "repo": "box2d",
            "compiler": f"{zig_ver} (-O2 arm32)",
            "dbg": b_a32_dbg,
            "pdb": None,
            "stripped": b_a32_str,
            "ext": "",
            "target_with": 34,
            "target_zero": 6,
            "prefixes": ("b2",),
            "allow_gt_ptr": False,
        }
    )

    if reuse and (SUITE_BUILD_DIR / "lua_arm32_elf_o2" / "lua_arm32_elf_o2_stripped").is_file():
        l_a32_dbg = SUITE_BUILD_DIR / "lua_arm32_elf_o2" / "lua_arm32_elf_o2_dbg"
        l_a32_str = SUITE_BUILD_DIR / "lua_arm32_elf_o2" / "lua_arm32_elf_o2_stripped"
    else:
        l_a32_dbg, l_a32_str, _ = build_lua_zig("lua_arm32_elf_o2", "arm-linux-gnueabihf", "-O2")
    specs.append(
        {
            "name": "lua_arm32_elf_o2",
            "repo": "lua",
            "compiler": f"{zig_ver} (-O2 arm32)",
            "dbg": l_a32_dbg,
            "pdb": None,
            "stripped": l_a32_str,
            "ext": "",
            "target_with": 34,
            "target_zero": 6,
            "prefixes": ("lua", "aux", "add", "push", "find", "new", "set", "get", "check"),
            "allow_gt_ptr": True,
        }
    )

    rust_bins, rustc_ver = build_rust_bench_splits()
    for split_name, crate_name, pfx in (
        ("rust_pulldown_cmark_x64_msvc_o2", "pulldown-cmark", ("pulldown_cmark", "bench_pulldown")),
        ("rust_miniz_oxide_x64_msvc_o2", "miniz_oxide", ("miniz_oxide", "bench_miniz")),
    ):
        r_dbg, r_pdb, r_str = rust_bins[split_name]
        specs.append(
            {
                "name": split_name,
                "repo": crate_name,
                "compiler": f"{rustc_ver} (-O2 x64_msvc)",
                "dbg": r_dbg,
                "pdb": r_pdb,
                "stripped": r_str,
                "ext": ".exe",
                "target_with": 34,
                "target_zero": 6,
                "prefixes": pfx,
                "allow_gt_ptr": False,
            }
        )

    manifest_splits: list[dict[str, Any]] = []
    total_fns = 0
    readme_lines = [
        "# TypePatch Multi-Suite Held-Out Benchmark (`ghidra_full_suite`)",
        "",
        "Strictly repo-disjoint from all 15 Phase 3 training repositories + `pugixml`, "
        "dropping `<10`-line stubs and preserving stripped binaries for "
        "headless Ghidra 12.2 round-trip evaluation.",
        "",
        "| Split | Repo | Compiler / Arch / ABI | Functions (With-Acc / Zero-Acc) "
        "| GT Structs | In-Bounds Rate |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]

    for sp in specs:
        name = sp["name"]
        sdir = SUITE_BUILD_DIR / name
        gt_full_path = sdir / f"{name}_gt_full.json"
        ext_full_path = sdir / f"{name}_extracted_full.json"
        if reuse and gt_full_path.is_file():
            gt_full = json.loads(gt_full_path.read_text(encoding="utf-8"))
        else:
            gt_full = run_oracle(sp["dbg"], gt_full_path, pdb_path=sp["pdb"])
        if reuse and ext_full_path.is_file():
            ext_full = json.loads(ext_full_path.read_text(encoding="utf-8"))
        else:
            ext_full = run_ghidra_extract(sp["stripped"], ext_full_path, max_functions=3000)
        cur_ext, cur_gt, rva_map, stats = curate_suite_split(
            split_name=name,
            extracted_payload=ext_full,
            gt_payload=gt_full,
            target_with_acc=sp["target_with"],
            target_zero_acc=sp["target_zero"],
            symbol_prefixes=sp["prefixes"],
            sft_hashes=sft_hashes,
            allow_all_user_with_gt_structs=sp["allow_gt_ptr"],
        )

        ext_rel = f"{name}_extracted.json"
        gt_rel = f"{name}_gt.json"
        bin_rel = f"binaries/{name}{sp['ext']}"
        (out_dir / ext_rel).write_text(json.dumps(cur_ext, indent=2), encoding="utf-8")
        (out_dir / gt_rel).write_text(json.dumps(cur_gt, indent=2), encoding="utf-8")
        shutil.copy2(sp["stripped"], out_dir / bin_rel)

        total_fns += stats["selected_total"]
        manifest_splits.append(
            {
                "name": name,
                "repo": sp["repo"],
                "compiler": sp["compiler"],
                "extracted": ext_rel,
                "ground_truth": gt_rel,
                "binary": bin_rel,
                "stats": stats,
                "rva_map": rva_map,
            }
        )
        readme_lines.append(
            f"| `{name}` | {sp['repo']} | {sp['compiler']} "
            f"(`{cur_ext['arch']}` / `{cur_ext['abi']}` / {cur_ext['bitness']}-bit) | "
            f"{stats['selected_total']} ({stats['selected_with_access']} / "
            f"{stats['selected_zero_access']}) | "
            f"{stats['referenced_gt_structs']} | {stats['matched_access_in_bounds_rate']:.1%} |"
        )

    leaked_total = sum(s["stats"]["leaked_non_fun_names"] for s in manifest_splits)
    manifest = {
        "name": "ghidra_full_suite",
        "description": (
            "Frozen repo-disjoint multi-suite benchmark spanning Systems C (lua, mbedtls), "
            "Clang -O2/-Os (Box2D), 32-bit x86 MSVC PE (tinyxml2, lua), and ARM64 ELF (Box2D)."
        ),
        "total_functions": total_fns,
        "anti_leakage": {
            "sft_v3_hashes_checked": len(sft_hashes),
            "hash_overlaps": sum(s["stats"]["dropped_hash_overlap"] for s in manifest_splits),
            "leaked_non_fun_names": leaked_total,
            "min_code_lines": MIN_CODE_LINES,
        },
        "provenance": repos,
        "splits": manifest_splits,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    readme_lines.extend(
        [
            "",
            f"- **Total Curated Functions:** {total_fns}",
            f"- **Anti-Leakage Audit:** `0` non-`FUN_` symbol leaks, `0` forbidden "
            f"training-repo symbols, checked against `{len(sft_hashes)}` SFT v3 function hashes.",
            f"- **Build Wall Time:** {time.perf_counter() - t0:.1f}s (`0` Colab CUs).",
        ]
    )
    (out_dir / "README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Build multi-suite Ghidra benchmark")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--reuse", action="store_true", help="Reuse cached builds/JSONs when present"
    )
    args = parser.parse_args()
    manifest = build_full_suite(args.out, reuse=args.reuse)
    print(
        json.dumps(
            {
                "name": manifest["name"],
                "total_functions": manifest["total_functions"],
                "splits": len(manifest["splits"]),
                "out": str(args.out),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
