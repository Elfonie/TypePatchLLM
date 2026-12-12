"""Build and extract the multi-architecture + Rust Phase 3 expansion corpus.

Buckets (0 Colab CUs, local toolchains only):
  - arm64 : Linux AArch64 ELF (tools/zig/zig.exe, aapcs64 / 64-bit)
  - arm32 : Linux ARM32 EABI ELF (tools/zig/zig.exe, eabi / __aapcs / 32-bit)
  - x86_32: Windows IA-32 PE+PDB (MSVC vcvars32.bat /arch:IA32)
  - rust  : Windows x64 MSVC Rust PE+PDB (tools/corpus_src/rust_train_ws)

Outputs under tools/corpus_build_expansion/:
  - <bucket>/<opt>/<target>_gt.json, <target>_seed.json, <target>_ext.json
  - corpus_manifest.json
  - alignment_report.json
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_factory.build_benchmark import REPO_ROOT as _BENCH_ROOT  # noqa: E402
from data_factory.build_benchmark import run_oracle, strip_pe_debug_directory  # noqa: E402
from data_factory.build_full_suite import (  # noqa: E402
    ZIG_EXE,
    _find_vcvars32,
    _zig_env,
    strip_elf_debug_and_symtab,
)
from data_factory.build_sft_corpus import (  # noqa: E402
    CORPUS_SRC_DIR,
    FORBIDDEN_SEED_SUBSTRINGS,
    OPT_ELF_FLAG,
    OPT_MSVC_FLAG,
    VENV_CMAKE_BIN,
    VS_CMAKE_BIN,
    VS_NINJA_BIN,
    RepoSpec,
    _collect_built_libs,
    _collect_sources,
    _run_ghidra_seeded,
    _write_seed_rvas,
    get_repo_specs,
)
from data_factory.synthesize_sft import _ghidra_addr_to_rva  # noqa: E402

EXPANSION_BUILD_DIR = _BENCH_ROOT / "tools" / "corpus_build_expansion"
RUST_WS_DIR = CORPUS_SRC_DIR / "rust_train_ws"
EXPANSION_ELF_OPT_FLAGS = {**OPT_ELF_FLAG, "Os": "-Os", "Oz": "-Oz"}

# Repos selected for multi-arch C/C++ expansion (strictly disjoint from all held-out benchmarks).
EXPANSION_DIRECT_REPOS = (
    "bullet3",
    "recast",
    "imgui",
    "yaml-cpp",
    "jsoncpp",
    "flatbuffers",
    "fmt",
    "cpp_templates_driver",
    "sqlite3",
    "zstd",
    "zlib",
    "cjson",
)
EXPANSION_CMAKE_REPOS = ("draco", "leveldb")

RUST_EXCLUDED_ROOTS = (
    "std",
    "core",
    "alloc",
    "memchr",
    "panic_",
    "rustc_",
    "windows",
    "compiler_builtins",
    "hashbrown",
    "pulldown",
    "miniz_oxide",
    "adler2",
    "unicase",
)
RUST_WRAPPER_RE = re.compile(r"^(?:enum2\$<|impl\$<|ref\$<|ref_mut\$<|ptr_const\$<|ptr_mut\$<)+")


def rust_crate_root(demangled_or_name: str) -> str:
    """Extract top-level crate identifier from a demangled Rust symbol."""
    s = str(demangled_or_name or "").strip().lstrip("<")
    s = RUST_WRAPPER_RE.sub("", s).lstrip("<&* ")
    root = s.split("::", 1)[0].strip() if "::" in s else s.split("<", 1)[0].strip()
    return root.lstrip("_") if root.startswith("__") else root


def _is_kept_rust_fn(gf: dict[str, Any]) -> bool:
    dm = str(gf.get("demangled_name") or "")
    raw = str(gf.get("name") or "")
    low_both = f"{dm} {raw}".lower()
    if any(bad in low_both for bad in FORBIDDEN_SEED_SUBSTRINGS):
        return False
    if any(
        bad in low_both
        for bad in ("pulldown_cmark", "miniz_oxide", "adler2", "unicase", "memchr::")
    ):
        return False
    root = rust_crate_root(dm or raw)
    if not root:
        return False
    root_low = root.lower()
    if any(root_low.startswith(p) for p in RUST_EXCLUDED_ROOTS):
        return False
    return not ("::" not in dm and not raw.startswith(("driver_", "rust_patterns")))


def _write_rust_seed_rvas(
    gt_payload: dict[str, Any], seed_path: Path, max_rvas: int = 15000
) -> int:
    rvas: list[str] = []
    for gf in gt_payload.get("functions") or []:
        if _is_kept_rust_fn(gf):
            rvas.append(str(gf["rva"]))
    if len(rvas) > max_rvas:
        rvas = rvas[:max_rvas]
    seed_path.parent.mkdir(parents=True, exist_ok=True)
    seed_path.write_text(json.dumps({"rvas": rvas}, indent=2), encoding="utf-8")
    return len(rvas)


def _norm_rva(val: Any) -> int | None:
    if val is None:
        return None
    if isinstance(val, int):
        return val
    s = str(val).strip()
    if not s:
        return None
    try:
        return (
            int(s, 16)
            if s.lower().startswith("0x") or any(c in "abcdefABCDEF" for c in s)
            else int(s)
        )
    except ValueError:
        try:
            return int(s, 16)
        except ValueError:
            return None


def compute_target_metrics(gt: dict[str, Any], ext: dict[str, Any]) -> dict[str, Any]:
    """Compute oracle alignment, struct offset in-bounds rate, and symbol cleanliness."""
    gt_rvas = {
        r for r in (_norm_rva(f.get("rva")) for f in (gt.get("functions") or [])) if r is not None
    }
    ext_fns = ext.get("functions") or []
    ext_rvas: set[int] = set()
    for fn in ext_fns:
        raw_addr = fn.get("addr") or fn.get("entry") or fn.get("rva")
        if raw_addr is None:
            continue
        rva_hex = _ghidra_addr_to_rva(str(raw_addr), gt)
        norm = _norm_rva(rva_hex)
        if norm is not None:
            ext_rvas.add(norm)
    aligned = len(gt_rvas & ext_rvas)
    leaked = sum(1 for fn in ext_fns if not str(fn.get("name", "")).startswith("FUN_"))

    raw_structs = gt.get("structs") or {}
    if isinstance(raw_structs, dict):
        gt_structs = {str(k): v for k, v in raw_structs.items() if isinstance(v, dict)}
    else:
        gt_structs = {
            str(s.get("name")): s for s in raw_structs if isinstance(s, dict) and s.get("name")
        }
    in_bounds = 0
    total_fields = 0
    for s in gt_structs.values():
        size = int(s.get("size") or 0)
        for fld in s.get("fields") or []:
            total_fields += 1
            off = int(fld.get("offset") or fld.get("off_int") or 0)
            if off >= 0 and (size <= 0 or off < size):
                in_bounds += 1

    return {
        "gt_functions": len(gt_rvas),
        "ghidra_extracted": len(ext_fns),
        "aligned_functions": aligned,
        "alignment_rate": round(aligned / max(1, len(ext_fns)), 4),
        "in_bounds_rate": round(in_bounds / max(1, total_fields), 4) if total_fields else 1.0,
        "non_fun_names": leaked,
    }


def _zig_compile_one(cmd: list[str], env: dict[str, str], timeout: int = 300) -> str | None:
    res = subprocess.run(
        cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout
    )
    if res.returncode != 0:
        return f"cmd={' '.join(cmd[:6])} rc={res.returncode}: {(res.stderr or res.stdout)[-500:]}"
    return None


def _build_zig_direct_elf(
    spec: RepoSpec,
    src_dir: Path,
    out_dir: Path,
    opt: str,
    triple: str,
) -> tuple[Path, Path]:
    """Cross-compile a direct RepoSpec using Zig CC/C++ to ARM64 or ARM32 ELF."""
    out_dir.mkdir(parents=True, exist_ok=True)
    obj_dir = out_dir / "obj_elf"
    obj_dir.mkdir(parents=True, exist_ok=True)
    unstripped = out_dir / f"{spec.name}_elf"
    stripped = out_dir / f"{spec.name}_elf_stripped"
    if unstripped.is_file() and stripped.is_file():
        return unstripped, stripped

    sources = _collect_sources(spec, src_dir, target_os="linux")
    if not sources:
        raise RuntimeError(f"No Linux sources matched for {spec.name}")

    has_cpp = any(s.suffix in {".cpp", ".cc", ".cxx"} for s in sources)
    driver = out_dir / ("driver.cpp" if has_cpp else "driver.c")
    driver.write_text("int main(void) { return 0; }\n", encoding="utf-8")

    opt_flag = EXPANSION_ELF_OPT_FLAGS[opt]
    inc_flags: list[str] = []
    for d in spec.include_dirs:
        inc_flags.extend(["-I", str(src_dir / d)])
    def_flags = [f"-D{d}" for d in spec.defines]
    if spec.name == "zstd":
        def_flags.append("-DZSTD_DISABLE_ASM=1")

    env = _zig_env()
    compile_jobs: list[tuple[list[str], Path]] = []
    objs: list[Path] = []
    for idx, src in enumerate(sources):
        is_cpp = src.suffix in {".cpp", ".cc", ".cxx"}
        obj_p = obj_dir / f"{idx:04d}_{src.stem}.o"
        objs.append(obj_p)
        if obj_p.is_file() and obj_p.stat().st_size > 0:
            continue
        cmd = [
            str(ZIG_EXE),
            "c++" if is_cpp else "cc",
            "-target",
            triple,
            opt_flag,
            "-gdwarf-4",
            "-c",
        ]
        if is_cpp:
            cmd.append(f"-std=c++{spec.cpp_std}")
        cmd.extend([*inc_flags, *def_flags, "-w", str(src), "-o", str(obj_p)])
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
        raise RuntimeError(f"Zig compile errors ({len(errors)}/{len(compile_jobs)}):\n{errors[0]}")

    lib_a = out_dir / f"lib{spec.name}.a"
    if lib_a.is_file():
        lib_a.unlink()
    batch_size = 50
    for start in range(0, len(objs), batch_size):
        chunk = [str(p) for p in objs[start : start + batch_size]]
        res_ar = subprocess.run(
            [str(ZIG_EXE), "ar", "rcs", str(lib_a), *chunk],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=180,
        )
        if res_ar.returncode != 0:
            raise RuntimeError(f"zig ar failed: {(res_ar.stderr or res_ar.stdout)[-800:]}")

    linker = "c++" if has_cpp else "cc"
    extra_libs = []
    for lib in spec.extra_linux_libs:
        if lib in {"-lm", "-lpthread", "-ldl"}:
            extra_libs.append(lib)
    if "-lm" not in extra_libs:
        extra_libs.append("-lm")
    link_cmd = [
        str(ZIG_EXE),
        linker,
        "-target",
        triple,
        opt_flag,
        "-gdwarf-4",
        "-Wl,--no-gc-sections",
        str(driver),
        "-Wl,--whole-archive",
        str(lib_a),
        "-Wl,--no-whole-archive",
        *extra_libs,
        "-o",
        str(unstripped),
    ]
    res_lnk = subprocess.run(
        link_cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600
    )
    if res_lnk.returncode != 0 or not unstripped.is_file():
        raise RuntimeError(
            f"Zig link failed for {spec.name}/{triple}/{opt}:\n"
            f"{(res_lnk.stderr or res_lnk.stdout)[-1500:]}"
        )

    strip_elf_debug_and_symtab(unstripped, stripped)
    return unstripped, stripped


def _batch_by_unique_stem(files: list[Path], max_batch: int = 25) -> list[list[Path]]:
    """Group source files into cl.exe batches where each batch has unique file stems."""
    batches: list[list[Path]] = []
    cur: list[Path] = []
    seen_stems: set[str] = set()
    for p in files:
        stem = p.stem.lower()
        if stem in seen_stems or len(cur) >= max_batch:
            if cur:
                batches.append(cur)
            cur = [p]
            seen_stems = {stem}
        else:
            cur.append(p)
            seen_stems.add(stem)
    if cur:
        batches.append(cur)
    return batches


def _build_msvc_x86_direct_pe(
    spec: RepoSpec,
    src_dir: Path,
    out_dir: Path,
    opt: str,
    vcvars32: Path,
) -> tuple[Path, Path, Path]:
    """Compile a direct RepoSpec for 32-bit x86 MSVC PE+PDB."""
    out_dir.mkdir(parents=True, exist_ok=True)
    obj_dir = out_dir / "obj_x86"
    stripped_dir = out_dir / "stripped_pe"
    obj_dir.mkdir(parents=True, exist_ok=True)
    stripped_dir.mkdir(parents=True, exist_ok=True)

    unstripped = out_dir / f"{spec.name}_x86.exe"
    pdb_path = out_dir / f"{spec.name}_x86.pdb"
    stripped = stripped_dir / f"{spec.name}_x86_stripped.exe"
    if unstripped.is_file() and pdb_path.is_file() and stripped.is_file():
        return unstripped, pdb_path, stripped

    sources = _collect_sources(spec, src_dir, target_os="win")
    if not sources:
        raise RuntimeError(f"No Windows sources matched for {spec.name}")

    has_cpp = any(s.suffix != ".c" for s in sources)
    driver = out_dir / ("driver.cpp" if has_cpp else "driver.c")
    driver.write_text("int main(void) { return 0; }\n", encoding="utf-8")

    opt_flag = OPT_MSVC_FLAG[opt]
    inc_flags = " ".join(f'/I "{src_dir / d}"' for d in spec.include_dirs)
    def_flags = " ".join(f"/D{d}" for d in spec.defines) + " /D_CRT_SECURE_NO_WARNINGS /DNDEBUG"

    bat_lines = [
        "@echo off",
        f'call "{vcvars32}"',
        "if %errorlevel% neq 0 exit /b %errorlevel%",
    ]
    objs: list[Path] = []
    c_files = [s for s in sources if s.suffix == ".c"]
    cpp_files = [s for s in sources if s.suffix != ".c"]

    batch_idx = 0
    for lang_flag, flist in [("/TC", c_files), (f"/TP /EHsc /std:c++{spec.cpp_std}", cpp_files)]:
        for grp in _batch_by_unique_stem(flist, max_batch=20):
            bdir = obj_dir / f"b{batch_idx:03d}"
            bdir.mkdir(parents=True, exist_ok=True)
            batch_idx += 1
            for s in grp:
                objs.append(bdir / f"{s.stem}.obj")
            src_args = " ".join(f'"{s}"' for s in grp)
            bat_lines.append(
                f"cl /nologo {opt_flag} /Z7 /arch:IA32 /MD /utf-8 /w {lang_flag} "
                f'{inc_flags} {def_flags} /Fo"{bdir}\\\\" /c {src_args}'
            )
            bat_lines.append("if %errorlevel% neq 0 exit /b %errorlevel%")

    drv_obj = obj_dir / "driver_entry.obj"
    objs.append(drv_obj)
    bat_lines.append(
        f'cl /nologo {opt_flag} /Z7 /arch:IA32 /MD /utf-8 /Fo:"{drv_obj}" /c "{driver}"'
    )
    bat_lines.append("if %errorlevel% neq 0 exit /b %errorlevel%")

    rsp_path = out_dir / "objs_x86.rsp"
    rsp_path.write_text("\n".join(f'"{p}"' for p in objs) + "\n", encoding="utf-8")
    win_libs = " ".join(spec.extra_win_libs)
    bat_lines.append(
        f"link /nologo /MACHINE:X86 /OPT:NOREF /OPT:NOICF /DEBUG:FULL "
        f'/PDB:"{pdb_path}" /OUT:"{unstripped}" @"{rsp_path}" {win_libs}'
    )
    bat_lines.append("if %errorlevel% neq 0 exit /b %errorlevel%")

    bat_path = out_dir / "build_x86.bat"
    bat_path.write_text("\n".join(bat_lines) + "\n", encoding="utf-8")
    res = subprocess.run(
        ["cmd", "/c", str(bat_path)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=900,
    )
    if res.returncode != 0 or not unstripped.is_file() or not pdb_path.is_file():
        raise RuntimeError(
            f"MSVC x86 build failed for {spec.name}/{opt}:\n"
            f"STDOUT:\n{res.stdout[-1500:]}\nSTDERR:\n{res.stderr[-1500:]}"
        )

    strip_pe_debug_directory(unstripped, stripped)
    return unstripped, pdb_path, stripped


def _build_msvc_x86_cmake_pe(
    spec: RepoSpec,
    src_dir: Path,
    out_dir: Path,
    opt: str,
    vcvars32: Path,
) -> tuple[Path, Path, Path]:
    """Build a CMake RepoSpec for 32-bit x86 MSVC PE+PDB."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmake_build = out_dir / "cmake_x86"
    stripped_dir = out_dir / "stripped_pe"
    stripped_dir.mkdir(parents=True, exist_ok=True)
    driver = out_dir / "driver.cpp"
    driver.write_text("int main(void) { return 0; }\n", encoding="utf-8")

    unstripped = out_dir / f"{spec.name}_x86.exe"
    pdb_path = out_dir / f"{spec.name}_x86.pdb"
    stripped = stripped_dir / f"{spec.name}_x86_stripped.exe"
    if unstripped.is_file() and pdb_path.is_file() and stripped.is_file():
        return unstripped, pdb_path, stripped

    opt_flag = OPT_MSVC_FLAG[opt]
    extra_cmake = " ".join(spec.cmake_args)
    targets = " ".join(spec.cmake_targets_linux or spec.cmake_targets)
    cmake_exe = str(VENV_CMAKE_BIN if VENV_CMAKE_BIN.is_file() else VS_CMAKE_BIN)
    ninja_exe = str(VS_NINJA_BIN)

    bat_cfg = out_dir / "build_cmake_x86_cfg.bat"
    bat_cfg.write_text(
        "\n".join(
            [
                "@echo off",
                f'call "{vcvars32}"',
                "if %errorlevel% neq 0 exit /b %errorlevel%",
                f'set "PATH={VS_NINJA_BIN.parent};%PATH%"',
                (
                    f'"{cmake_exe}" -S "{src_dir}" -B "{cmake_build}" -G Ninja '
                    f'-DCMAKE_MAKE_PROGRAM="{ninja_exe}" -DCMAKE_BUILD_TYPE=Release '
                    f'-DCMAKE_C_FLAGS="{opt_flag} /Z7 /arch:IA32 /MD /utf-8 /DNDEBUG /w" '
                    f'-DCMAKE_CXX_FLAGS="{opt_flag} /Z7 /arch:IA32 /MD /EHsc /utf-8 /DNDEBUG /w" '
                    f'-DCMAKE_C_FLAGS_RELEASE="" -DCMAKE_CXX_FLAGS_RELEASE="" {extra_cmake}'
                ),
                "if %errorlevel% neq 0 exit /b %errorlevel%",
                f'"{cmake_exe}" --build "{cmake_build}" --target {targets} -j8',
                "if %errorlevel% neq 0 exit /b %errorlevel%",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    res_cfg = subprocess.run(
        ["cmd", "/c", str(bat_cfg)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=900,
    )
    if res_cfg.returncode != 0:
        raise RuntimeError(
            f"CMake x86 failed for {spec.name}/{opt}:\n"
            f"STDOUT:\n{res_cfg.stdout[-1500:]}\nSTDERR:\n{res_cfg.stderr[-1500:]}"
        )

    primary_libs = _collect_built_libs(
        cmake_build, [g for g in spec.cmake_lib_globs if g.endswith(".lib")]
    )
    dep_libs = [
        d
        for d in _collect_built_libs(
            cmake_build, [g for g in spec.cmake_dep_lib_globs if g.endswith(".lib")]
        )
        if d not in primary_libs
    ]
    if not primary_libs:
        raise RuntimeError(f"No .lib built for {spec.name}/{opt}")

    drv_obj = out_dir / "cmake_x86_driver.obj"
    whole_args = " ".join(f'/WHOLEARCHIVE:"{p}"' for p in primary_libs)
    dep_args = " ".join(f'"{p}"' for p in dep_libs)
    win_libs = " ".join(spec.extra_win_libs)

    bat_lnk = out_dir / "build_cmake_x86_lnk.bat"
    bat_lnk.write_text(
        "\n".join(
            [
                "@echo off",
                f'call "{vcvars32}"',
                "if %errorlevel% neq 0 exit /b %errorlevel%",
                (
                    f"cl /nologo {opt_flag} /Z7 /arch:IA32 /MD /EHsc /utf-8 "
                    f'/Fo:"{drv_obj}" /c "{driver}"'
                ),
                "if %errorlevel% neq 0 exit /b %errorlevel%",
                (
                    f"link /nologo /MACHINE:X86 /OPT:NOREF /OPT:NOICF /DEBUG:FULL "
                    f'/PDB:"{pdb_path}" /OUT:"{unstripped}" "{drv_obj}" '
                    f"{whole_args} {dep_args} {win_libs}"
                ),
                "if %errorlevel% neq 0 exit /b %errorlevel%",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    res_lnk = subprocess.run(
        ["cmd", "/c", str(bat_lnk)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=600,
    )
    if res_lnk.returncode != 0 or not unstripped.is_file():
        raise RuntimeError(
            f"CMake x86 link failed for {spec.name}/{opt}:\n"
            f"STDOUT:\n{res_lnk.stdout[-1500:]}\nSTDERR:\n{res_lnk.stderr[-1500:]}"
        )

    strip_pe_debug_directory(unstripped, stripped)
    return unstripped, pdb_path, stripped


def _extract_zig_target(spec: RepoSpec, bucket: str, triple: str, opt: str) -> dict[str, Any]:
    out_dir = EXPANSION_BUILD_DIR / bucket / opt / spec.name
    src_dir = CORPUS_SRC_DIR / spec.name
    gt_json = out_dir / f"{spec.name}_{bucket}_gt.json"
    seed_json = out_dir / f"{spec.name}_{bucket}_seed.json"
    ext_json = out_dir / f"{spec.name}_{bucket}_ext.json"

    unstripped, stripped = _build_zig_direct_elf(spec, src_dir, out_dir, opt, triple)
    gt = (
        json.loads(gt_json.read_text(encoding="utf-8"))
        if gt_json.is_file()
        else run_oracle(unstripped, gt_json)
    )
    n_seed = _write_seed_rvas(spec, gt, seed_json, max_rvas=15000)
    ext = _run_ghidra_seeded(
        stripped,
        seed_json,
        ext_json,
        worker_tag=f"exp_{bucket}_{opt}_{spec.name}",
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


def _extract_x86_target(spec: RepoSpec, opt: str, vcvars32: Path) -> dict[str, Any]:
    out_dir = EXPANSION_BUILD_DIR / "x86_32" / opt / spec.name
    src_dir = CORPUS_SRC_DIR / spec.name
    gt_json = out_dir / f"{spec.name}_x86_gt.json"
    seed_json = out_dir / f"{spec.name}_x86_seed.json"
    ext_json = out_dir / f"{spec.name}_x86_ext.json"

    if spec.build_mode == "cmake":
        unstripped, pdb_path, stripped = _build_msvc_x86_cmake_pe(
            spec, src_dir, out_dir, opt, vcvars32
        )
    else:
        unstripped, pdb_path, stripped = _build_msvc_x86_direct_pe(
            spec, src_dir, out_dir, opt, vcvars32
        )
    gt = (
        json.loads(gt_json.read_text(encoding="utf-8"))
        if gt_json.is_file()
        else run_oracle(unstripped, gt_json, pdb_path=pdb_path)
    )
    n_seed = _write_seed_rvas(spec, gt, seed_json, max_rvas=15000)
    ext = _run_ghidra_seeded(
        stripped,
        seed_json,
        ext_json,
        worker_tag=f"exp_x86_{opt}_{spec.name}",
        max_functions=16000,
    )
    metrics = compute_target_metrics(gt, ext)
    return {
        "bucket": "x86_32",
        "repo": spec.name,
        "opt": opt,
        "lang": spec.lang,
        "target": "pe_x86",
        "gt_json": str(gt_json),
        "ext_json": str(ext_json),
        "seeded_rvas": n_seed,
        **metrics,
    }


def _extract_rust_target(bin_name: str, opt: str, exe_path: Path, pdb_path: Path) -> dict[str, Any]:
    out_dir = EXPANSION_BUILD_DIR / "rust" / opt / bin_name
    stripped_dir = out_dir / "stripped_pe"
    stripped_dir.mkdir(parents=True, exist_ok=True)
    stripped = stripped_dir / f"{bin_name}_stripped.exe"
    gt_json = out_dir / f"{bin_name}_rust_gt.json"
    seed_json = out_dir / f"{bin_name}_rust_seed.json"
    ext_json = out_dir / f"{bin_name}_rust_ext.json"

    if not stripped.is_file():
        strip_pe_debug_directory(exe_path, stripped)
    gt = (
        json.loads(gt_json.read_text(encoding="utf-8"))
        if gt_json.is_file()
        else run_oracle(exe_path, gt_json, pdb_path=pdb_path)
    )
    n_seed = _write_rust_seed_rvas(gt, seed_json, max_rvas=15000)
    ext = _run_ghidra_seeded(
        stripped,
        seed_json,
        ext_json,
        worker_tag=f"exp_rust_{opt}_{bin_name}",
        max_functions=16000,
    )
    metrics = compute_target_metrics(gt, ext)
    return {
        "bucket": "rust",
        "repo": bin_name,
        "opt": opt,
        "lang": "rust",
        "target": "pe_rust_x64",
        "gt_json": str(gt_json),
        "ext_json": str(ext_json),
        "seeded_rvas": n_seed,
        **metrics,
    }


def _discover_rust_binaries(opts: list[str]) -> list[tuple[str, str, Path, Path]]:
    opt_profile = {"O2": "release", "O1": "release-o1", "O3": "release-o3"}
    found: list[tuple[str, str, Path, Path]] = []
    for opt in opts:
        tdir = RUST_WS_DIR / "target" / opt_profile[opt]
        if not tdir.is_dir():
            continue
        for exe in sorted(tdir.glob("driver_*.exe")):
            pdb = tdir / f"{exe.stem}.pdb"
            if pdb.is_file():
                found.append((exe.stem, opt, exe, pdb))
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description="Build & extract multi-arch + Rust expansion corpus.")
    ap.add_argument("--buckets", default="arm64,arm32,x86_32,rust")
    ap.add_argument("--opts", default="O1,O2,O3", help="Comma-separated opt levels per bucket")
    ap.add_argument("--rust-opts", default="O1,O2,O3", help="Comma-separated opt levels for Rust")
    ap.add_argument("--target-aligned-per-bucket", type=int, default=12500)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--include-x86-cmake", action="store_true")
    args = ap.parse_args()

    EXPANSION_BUILD_DIR.mkdir(parents=True, exist_ok=True)
    selected_buckets = [b.strip() for b in args.buckets.split(",") if b.strip()]
    arch_opts = [o.strip() for o in args.opts.split(",") if o.strip()]
    rust_opts = [o.strip() for o in args.rust_opts.split(",") if o.strip()]
    specs_by_name = {s.name: s for s in get_repo_specs()}
    vcvars32 = _find_vcvars32()

    manifest_path = EXPANSION_BUILD_DIR / "corpus_manifest.json"
    existing_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    if manifest_path.is_file():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        for r in old.get("targets") or []:
            existing_by_key[(r["bucket"], r["repo"], r["opt"])] = r

    results_by_key: dict[tuple[str, str, str], dict[str, Any]] = dict(existing_by_key)
    failures: list[dict[str, str]] = []

    def _run_bucket_tasks(bucket: str, tasks: list[tuple[tuple[str, str, str], Any]]) -> None:
        aligned_now = sum(
            r.get("aligned_functions", 0) for k, r in results_by_key.items() if k[0] == bucket
        )
        print(
            f"[build_expansion] bucket={bucket} queued={len(tasks)} existing_aligned={aligned_now}",
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            fut_map = {pool.submit(fn): key for key, fn in tasks}
            for fut in as_completed(fut_map):
                key = fut_map[fut]
                try:
                    rec = fut.result()
                    results_by_key[key] = rec
                    print(
                        f"  [ok] {rec['bucket']}/{rec['opt']}/{rec['repo']}: "
                        f"gt={rec['gt_functions']} ext={rec['ghidra_extracted']} "
                        f"aligned={rec['aligned_functions']} ({rec['alignment_rate'] * 100:.1f}%) "
                        f"inb={rec['in_bounds_rate'] * 100:.1f}% leaked={rec['non_fun_names']}",
                        flush=True,
                    )
                except Exception as exc:
                    msg = f"{type(exc).__name__}: {exc}"
                    failures.append({"key": "/".join(key), "error": msg[:1200]})
                    print(f"  [FAIL] {'/'.join(key)}: {msg[:400]}", flush=True)

    # 1. ARM64 & ARM32 via Zig + Ghidra (run O1+O2 first, then O3 if aligned < target)
    for bucket, triple in [("arm64", "aarch64-linux-gnu"), ("arm32", "arm-linux-gnueabihf")]:
        if bucket not in selected_buckets:
            continue
        primary_opts = [o for o in arch_opts if o in {"O1", "O2"}] or arch_opts
        for phase_opts in [primary_opts, [o for o in arch_opts if o not in primary_opts]]:
            if not phase_opts:
                continue
            cur_aligned = sum(
                r.get("aligned_functions", 0) for k, r in results_by_key.items() if k[0] == bucket
            )
            if phase_opts != primary_opts and cur_aligned >= args.target_aligned_per_bucket:
                print(
                    f"[build_expansion] skipping {bucket}/{phase_opts} "
                    f"(aligned={cur_aligned} >= {args.target_aligned_per_bucket})",
                    flush=True,
                )
                continue
            tasks = []
            for opt in phase_opts:
                for repo_name in EXPANSION_DIRECT_REPOS:
                    spec = specs_by_name[repo_name]
                    k = (bucket, repo_name, opt)
                    tasks.append(
                        (
                            k,
                            lambda s=spec, b=bucket, t=triple, o=opt: _extract_zig_target(
                                s, b, t, o
                            ),
                        )
                    )
            _run_bucket_tasks(bucket, tasks)

    # 2. x86_32 via MSVC vcvars32.bat + Ghidra
    if "x86_32" in selected_buckets:
        primary_opts = [o for o in arch_opts if o in {"O1", "O2"}] or arch_opts
        for phase_opts in [primary_opts, [o for o in arch_opts if o not in primary_opts]]:
            if not phase_opts:
                continue
            cur_aligned = sum(
                r.get("aligned_functions", 0) for k, r in results_by_key.items() if k[0] == "x86_32"
            )
            if phase_opts != primary_opts and cur_aligned >= args.target_aligned_per_bucket:
                print(
                    f"[build_expansion] skipping x86_32/{phase_opts} "
                    f"(aligned={cur_aligned} >= {args.target_aligned_per_bucket})",
                    flush=True,
                )
                continue
            repo_list = list(EXPANSION_DIRECT_REPOS)
            if args.include_x86_cmake or (
                phase_opts != primary_opts and cur_aligned < args.target_aligned_per_bucket
            ):
                repo_list.extend(EXPANSION_CMAKE_REPOS)
            tasks = []
            for opt in phase_opts:
                for repo_name in repo_list:
                    spec = specs_by_name[repo_name]
                    k = ("x86_32", repo_name, opt)
                    tasks.append(
                        (k, lambda s=spec, o=opt, vc=vcvars32: _extract_x86_target(s, o, vc))
                    )
            _run_bucket_tasks("x86_32", tasks)

    # 3. Rust via cargo binaries (O1, O2, O3) + debug-oracle + Ghidra
    if "rust" in selected_buckets:
        rust_bins = _discover_rust_binaries(rust_opts)
        tasks = [
            (
                ("rust", bname, opt),
                lambda bn=bname, o=opt, ex=ex, pd=pd: _extract_rust_target(bn, o, ex, pd),
            )
            for bname, opt, ex, pd in rust_bins
        ]
        _run_bucket_tasks("rust", tasks)

    ordered_targets = sorted(
        results_by_key.values(), key=lambda r: (r["bucket"], r["opt"], r["repo"])
    )
    by_bucket: dict[str, dict[str, Any]] = {}
    for b in sorted({r["bucket"] for r in ordered_targets}):
        rows = [r for r in ordered_targets if r["bucket"] == b]
        tot_gt = sum(r["gt_functions"] for r in rows)
        tot_ext = sum(r["ghidra_extracted"] for r in rows)
        tot_aln = sum(r["aligned_functions"] for r in rows)
        tot_leaked = sum(r["non_fun_names"] for r in rows)
        by_bucket[b] = {
            "targets": len(rows),
            "gt_functions": tot_gt,
            "ghidra_extracted": tot_ext,
            "aligned_functions": tot_aln,
            "alignment_rate": round(tot_aln / max(1, tot_ext), 4),
            "avg_in_bounds_rate": round(
                sum(r["in_bounds_rate"] for r in rows) / max(1, len(rows)), 4
            ),
            "non_fun_names": tot_leaked,
        }

    manifest = {
        "targets": ordered_targets,
        "by_bucket": by_bucket,
        "failures": failures,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (EXPANSION_BUILD_DIR / "alignment_report.json").write_text(
        json.dumps(
            {"by_bucket": by_bucket, "targets": ordered_targets, "failures": failures}, indent=2
        ),
        encoding="utf-8",
    )
    print("\n=== EXPANSION CORPUS SUMMARY ===", flush=True)
    print(json.dumps(by_bucket, indent=2), flush=True)
    if failures:
        print(f"Warnings/Failures ({len(failures)}): {failures[:5]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
