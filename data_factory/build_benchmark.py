"""Build reproducible ~200-function held-out -O2 C++ benchmark (Box2D ELF + tinyxml2 PE)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
from pathlib import Path
from typing import Any

from eval.scorer import match_bases_to_gt
from serving.cli import _default_scripts_dir, _find_analyze_headless, _ghidra_env
from serving.schema import FunctionInput

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
BENCH_SRC_DIR = TOOLS_DIR / "bench_src"
BENCH_BUILD_DIR = TOOLS_DIR / "bench_build"
ORACLE_BIN = (
    REPO_ROOT
    / "data_factory"
    / "debug_oracle_rs"
    / "target"
    / "release"
    / ("debug-oracle.exe" if os.name == "nt" else "debug-oracle")
)
DEFAULT_OUT_DIR = REPO_ROOT / "benchmarks" / "heldout_o2_cpp_200"


def _to_wsl_path(win_path: Path) -> str:
    p = str(win_path.resolve())
    if len(p) >= 2 and p[1] == ":":
        drive = p[0].lower()
        rest = p[2:].replace("\\", "/")
        return f"/mnt/{drive}{rest}"
    return p.replace("\\", "/")


def _run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print(f"[build_benchmark] $ {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit={res.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{res.stdout[-2500:]}\nSTDERR:\n{res.stderr[-2500:]}"
        )


def _run_wsl(bash_cmd: str) -> str:
    print(f"[build_benchmark] [WSL] $ {bash_cmd}", flush=True)
    res = subprocess.run(
        ["wsl", "-d", "Ubuntu-22.04", "--", "bash", "-lc", bash_cmd],
        text=True,
        capture_output=True,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"WSL command failed (exit={res.returncode}): {bash_cmd}\n"
            f"STDOUT:\n{res.stdout[-2500:]}\nSTDERR:\n{res.stderr[-2500:]}"
        )
    return res.stdout


def strip_pe_debug_directory(src_exe: Path, dst_exe: Path) -> None:
    """Copy PE executable and wipe IMAGE_DIRECTORY_ENTRY_DEBUG + RSDS PDB path bytes."""
    data = bytearray(src_exe.read_bytes())
    if len(data) < 0x40 or data[:2] != b"MZ":
        raise ValueError(f"Not a valid PE file: {src_exe}")
    e_lfanew = struct.unpack_from("<I", data, 0x3C)[0]
    if data[e_lfanew : e_lfanew + 4] != b"PE\x00\x00":
        raise ValueError(f"Invalid PE header in {src_exe}")

    coff_off = e_lfanew + 4
    num_sections = struct.unpack_from("<H", data, coff_off + 2)[0]
    opt_hdr_sz = struct.unpack_from("<H", data, coff_off + 16)[0]
    opt_off = coff_off + 20
    magic = struct.unpack_from("<H", data, opt_off)[0]
    if magic == 0x20B:  # PE32+
        dd_off = opt_off + 112
        num_rvas = struct.unpack_from("<I", data, opt_off + 108)[0]
    elif magic == 0x10B:  # PE32
        dd_off = opt_off + 96
        num_rvas = struct.unpack_from("<I", data, opt_off + 92)[0]
    else:
        raise ValueError(f"Unsupported PE optional header magic: 0x{magic:x}")

    sec_table_off = opt_off + opt_hdr_sz
    sections: list[tuple[int, int, int, int]] = []
    for i in range(num_sections):
        soff = sec_table_off + i * 40
        vsize, vaddr, raw_sz, raw_ptr = struct.unpack_from("<IIII", data, soff + 8)
        sections.append((vaddr, max(vsize, raw_sz), raw_ptr, raw_sz))

    def rva_to_raw(rva: int) -> int | None:
        for vaddr, span, raw_ptr, raw_sz in sections:
            if vaddr <= rva < vaddr + span:
                off_in_sec = rva - vaddr
                if off_in_sec < raw_sz:
                    return raw_ptr + off_in_sec
        return None

    if num_rvas > 6:
        dbg_dd_off = dd_off + 6 * 8
        dbg_rva, dbg_sz = struct.unpack_from("<II", data, dbg_dd_off)
        if dbg_rva != 0 and dbg_sz != 0:
            dbg_raw = rva_to_raw(dbg_rva)
            if dbg_raw is not None:
                num_entries = dbg_sz // 28
                for i in range(num_entries):
                    ent_off = dbg_raw + i * 28
                    if ent_off + 28 > len(data):
                        break
                    size_of_data, _addr_raw, ptr_raw = struct.unpack_from(
                        "<III", data, ent_off + 16
                    )
                    if ptr_raw > 0 and size_of_data > 0 and ptr_raw + size_of_data <= len(data):
                        data[ptr_raw : ptr_raw + size_of_data] = b"\x00" * size_of_data
                    data[ent_off : ent_off + 28] = b"\x00" * 28
        # Zero IMAGE_DIRECTORY_ENTRY_DEBUG
        data[dbg_dd_off : dbg_dd_off + 8] = b"\x00" * 8

    # Belt-and-suspenders: wipe any residual RSDS PDB path signature.
    pos = 0
    while True:
        idx = data.find(b"RSDS", pos)
        if idx == -1:
            break
        end = data.find(b"\x00", idx + 24)
        if end != -1 and end - idx < 512:
            data[idx : end + 1] = b"\x00" * (end + 1 - idx)
        pos = idx + 4

    dst_exe.parent.mkdir(parents=True, exist_ok=True)
    dst_exe.write_bytes(bytes(data))


def clone_repos() -> tuple[str, str]:
    BENCH_SRC_DIR.mkdir(parents=True, exist_ok=True)
    box2d_dir = BENCH_SRC_DIR / "box2d"
    if not (box2d_dir / "CMakeLists.txt").is_file():
        _run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--branch",
                "v2.4.1",
                "https://github.com/erincatto/box2d.git",
                str(box2d_dir),
            ]
        )
    tiny_dir = BENCH_SRC_DIR / "tinyxml2"
    if not (tiny_dir / "tinyxml2.cpp").is_file():
        _run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/leethomason/tinyxml2.git",
                str(tiny_dir),
            ]
        )

    box2d_sha = subprocess.check_output(
        ["git", "-C", str(box2d_dir), "rev-parse", "--short", "HEAD"], text=True
    ).strip()
    tiny_sha = subprocess.check_output(
        ["git", "-C", str(tiny_dir), "rev-parse", "--short", "HEAD"], text=True
    ).strip()
    return box2d_sha, tiny_sha


def build_box2d_elf() -> tuple[Path, Path, str]:
    box2d_src = BENCH_SRC_DIR / "box2d"
    build_dir = BENCH_BUILD_DIR / "box2d"
    build_dir.mkdir(parents=True, exist_ok=True)

    driver_cpp = BENCH_BUILD_DIR / "box2d_driver.cpp"
    driver_cpp.write_text("int main() { return 0; }\n", encoding="utf-8")

    unstripped_elf = BENCH_BUILD_DIR / "box2d_bench_elf"
    stripped_elf = BENCH_BUILD_DIR / "box2d_bench_elf_stripped"

    wsl_src = _to_wsl_path(box2d_src)
    wsl_bld = _to_wsl_path(build_dir)
    wsl_drv = _to_wsl_path(driver_cpp)
    wsl_out = _to_wsl_path(unstripped_elf)
    wsl_str = _to_wsl_path(stripped_elf)

    lib_a = f"{wsl_bld}/bin/libbox2d.a"
    bash = (
        f"set -e; "
        f"cmake -S '{wsl_src}' -B '{wsl_bld}' -G Ninja "
        f"-DBOX2D_BUILD_UNIT_TESTS=OFF -DBOX2D_BUILD_TESTBED=OFF "
        f"-DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=RelWithDebInfo "
        f"-DCMAKE_CXX_FLAGS='-O2 -g' && "
        f"cmake --build '{wsl_bld}' -j8 && "
        f"test -f '{lib_a}' && "
        f"g++ -O2 -g '{wsl_drv}' -Wl,--whole-archive '{lib_a}' "
        f"-Wl,--no-whole-archive -lm -o '{wsl_out}' && "
        f"strip --strip-all '{wsl_out}' -o '{wsl_str}' && "
        f"g++ --version"
    )
    cxx_ver = _run_wsl(bash).strip().splitlines()[0]
    return unstripped_elf, stripped_elf, cxx_ver


def build_tinyxml2_pe() -> tuple[Path, Path, Path, str]:
    tiny_src = BENCH_SRC_DIR / "tinyxml2"
    build_dir = BENCH_BUILD_DIR / "tinyxml2"
    stripped_dir = BENCH_BUILD_DIR / "tinyxml2_stripped"
    build_dir.mkdir(parents=True, exist_ok=True)
    stripped_dir.mkdir(parents=True, exist_ok=True)

    driver_cpp = BENCH_BUILD_DIR / "tinyxml2_driver.cpp"
    driver_cpp.write_text("int main() { return 0; }\n", encoding="utf-8")

    unstripped_exe = build_dir / "tinyxml2_bench_pe.exe"
    pdb_path = build_dir / "tinyxml2_bench_pe.pdb"
    stripped_exe = stripped_dir / "tinyxml2_bench_pe_stripped.exe"

    vcvars = (
        r"C:\Program Files (x86)\Microsoft Visual Studio\18"
        r"\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
    )
    bat_path = BENCH_BUILD_DIR / "build_tinyxml2.bat"
    bat_path.write_text(
        "@echo off\n"
        f'call "{vcvars}"\n'
        "if errorlevel 1 exit /b 1\n"
        f'cl /nologo /O2 /Zi /MD /EHsc /I "{tiny_src}" '
        f'"{tiny_src / "tinyxml2.cpp"}" "{driver_cpp}" '
        f'/Fo:"{build_dir}\\\\" /Fd:"{pdb_path}" /Fe:"{unstripped_exe}" '
        f'/link /OPT:NOREF /DEBUG:FULL /PDB:"{pdb_path}"\n'
        "if errorlevel 1 exit /b 1\n"
        "cl 2>&1\n",
        encoding="utf-8",
    )
    print(f"[build_benchmark] [MSVC] {bat_path}", flush=True)
    res = subprocess.run(["cmd", "/c", str(bat_path)], text=True, capture_output=True)
    if res.returncode != 0 or not unstripped_exe.is_file() or not pdb_path.is_file():
        raise RuntimeError(
            f"MSVC tinyxml2 build failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )

    strip_pe_debug_directory(unstripped_exe, stripped_exe)
    msvc_ver = next(
        (
            ln.strip()
            for ln in (res.stdout + "\n" + res.stderr).splitlines()
            if "Compiler Version" in ln
        ),
        "MSVC cl.exe",
    )
    return unstripped_exe, pdb_path, stripped_exe, msvc_ver


def run_oracle(binary_path: Path, out_json: Path, pdb_path: Path | None = None) -> dict[str, Any]:
    if not ORACLE_BIN.is_file():
        raise FileNotFoundError(
            f"Rust oracle binary missing at {ORACLE_BIN}. Run cargo build --release."
        )
    cmd = [str(ORACLE_BIN), "extract", str(binary_path), "--out", str(out_json)]
    if pdb_path is not None:
        cmd.extend(["--pdb", str(pdb_path)])
    _run(cmd)
    return json.loads(out_json.read_text(encoding="utf-8"))


def run_ghidra_extract(
    binary_path: Path, out_json: Path, max_functions: int = 2500
) -> dict[str, Any]:
    analyze_headless = _find_analyze_headless()
    scripts_dir = _default_scripts_dir()
    proj_dir = out_json.parent / f"ghidra_proj_{out_json.stem}"
    shutil.rmtree(proj_dir, ignore_errors=True)
    proj_dir.mkdir(parents=True, exist_ok=True)
    env = _ghidra_env()

    try:
        cmd = [
            str(analyze_headless),
            str(proj_dir),
            "bench_proj",
            "-import",
            str(binary_path),
            "-overwrite",
            "-deleteProject",
            "-scriptPath",
            str(scripts_dir),
            "-postScript",
            "TypePatchExtract.java",
            str(out_json),
            "--max-functions",
            str(max_functions),
        ]
        _run(cmd, env=env)
        if not out_json.is_file():
            raise RuntimeError(f"Ghidra extract did not produce {out_json}")
        return json.loads(out_json.read_text(encoding="utf-8"))
    finally:
        shutil.rmtree(proj_dir, ignore_errors=True)


def _ghidra_addr_to_rva(addr_hex: str, gt_payload: dict[str, Any]) -> str:
    addr = int(addr_hex, 16)
    fmt = gt_payload.get("format")
    is_pie = bool(gt_payload.get("is_pie", False))
    image_base = int(gt_payload.get("image_base") or 0)
    base = 0x100000 if (fmt == "elf" and is_pie) else image_base
    return f"0x{max(0, addr - base):x}"


def _is_target_symbol(gt_fn: dict[str, Any], prefix_filter: tuple[str, ...]) -> bool:
    dm = str(gt_fn.get("demangled_name") or "")
    raw = str(gt_fn.get("name") or "")
    if any(dm.startswith(p) or raw.startswith(p) for p in prefix_filter):
        return True
    # Also allow Box2D free functions like b2CollideCircles, b2Distance, etc.
    return any(f"::{p}" in dm for p in prefix_filter)


def curate_split(
    split_name: str,
    extracted_payload: dict[str, Any],
    gt_payload: dict[str, Any],
    target_with_acc: int,
    target_zero_acc: int,
    symbol_prefixes: tuple[str, ...],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str], dict[str, Any]]:
    """Align Ghidra functions to GT oracle, run sanity checks, and curate balanced split."""
    gt_structs = dict(gt_payload.get("structs") or {})
    gt_fns_by_rva = {str(gf["rva"]).lower(): gf for gf in (gt_payload.get("functions") or [])}

    raw_funcs = [
        FunctionInput.model_validate(item) for item in (extracted_payload.get("functions") or [])
    ]

    aligned_with_acc: list[tuple[int, dict[str, Any], FunctionInput, dict[str, Any], str]] = []
    aligned_zero_acc: list[tuple[dict[str, Any], FunctionInput, dict[str, Any], str]] = []
    total_aligned_target = 0
    leaked_names = 0

    raw_by_addr = {str(item["addr"]): item for item in (extracted_payload.get("functions") or [])}

    in_bounds_accs = 0
    total_matched_accs = 0

    for fn in raw_funcs:
        if not fn.name.startswith("FUN_"):
            leaked_names += 1
        rva = _ghidra_addr_to_rva(fn.addr, gt_payload).lower()
        gt_fn = gt_fns_by_rva.get(rva)
        if gt_fn is None:
            continue
        if not _is_target_symbol(gt_fn, symbol_prefixes):
            continue
        total_aligned_target += 1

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
            # Prioritize multi-offset, multi-base, ptr/vtbl functions deterministically.
            richness = (
                (100 if has_ptr_or_vtbl else 0)
                + 20 * len(matches)
                + 5 * in_b_cnt
                + (10 if fn.graph.strings or fn.graph.callees else 0)
            )
            aligned_with_acc.append((richness, raw_item, fn, gt_fn, rva))
        else:
            if len(fn.params) > 0:
                aligned_zero_acc.append((raw_item, fn, gt_fn, rva))

    aligned_with_acc.sort(key=lambda t: (-t[0], t[4]))
    aligned_zero_acc.sort(key=lambda t: t[3])

    chosen_with = aligned_with_acc[:target_with_acc]
    chosen_zero = aligned_zero_acc[:target_zero_acc]

    selected_items = [t[1] for t in chosen_with] + [t[0] for t in chosen_zero]
    selected_gt_fns = [t[3] for t in chosen_with] + [t[2] for t in chosen_zero]
    rva_map = {fn.addr: rva for (_, _, fn, _, rva) in chosen_with}
    for _, fn, _, rva in chosen_zero:
        rva_map[fn.addr] = rva

    # Sort selected items deterministically by address.
    order = sorted(range(len(selected_items)), key=lambda i: int(selected_items[i]["addr"], 16))
    selected_items = [selected_items[i] for i in order]
    selected_gt_fns = [selected_gt_fns[i] for i in order]

    # Prune gt_structs strictly to structs referenced by selected functions (+ ptr targets).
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
        "leaked_non_fun_names": leaked_names,
        "aligned_target_total": total_aligned_target,
        "candidates_with_access": len(aligned_with_acc),
        "candidates_zero_access": len(aligned_zero_acc),
        "selected_with_access": len(chosen_with),
        "selected_zero_access": len(chosen_zero),
        "selected_total": len(selected_items),
        "referenced_gt_structs": len(trimmed_structs),
        "matched_access_in_bounds_rate": round(in_bounds_rate, 4),
    }
    print(f"[build_benchmark] {split_name} stats: {json.dumps(stats)}", flush=True)
    if in_bounds_rate < 0.90:
        raise RuntimeError(
            f"Sanity gate failed for {split_name}: in_bounds_rate={in_bounds_rate:.3f} < 0.90"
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


def build_heldout_benchmark(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    BENCH_BUILD_DIR.mkdir(parents=True, exist_ok=True)

    box2d_sha, tiny_sha = clone_repos()
    b2_unstripped, b2_stripped, gxx_ver = build_box2d_elf()
    tx_unstripped, tx_pdb, tx_stripped, msvc_ver = build_tinyxml2_pe()

    b2_gt_full = run_oracle(b2_unstripped, BENCH_BUILD_DIR / "box2d_gt_full.json")
    tx_gt_full = run_oracle(
        tx_unstripped, BENCH_BUILD_DIR / "tinyxml2_gt_full.json", pdb_path=tx_pdb
    )

    b2_ext_full = run_ghidra_extract(
        b2_stripped, BENCH_BUILD_DIR / "box2d_extracted_full.json", max_functions=2500
    )
    tx_ext_full = run_ghidra_extract(
        tx_stripped, BENCH_BUILD_DIR / "tinyxml2_extracted_full.json", max_functions=2500
    )

    b2_ext, b2_gt, b2_rva_map, b2_stats = curate_split(
        split_name="box2d_x64_sysv",
        extracted_payload=b2_ext_full,
        gt_payload=b2_gt_full,
        target_with_acc=126,
        target_zero_acc=14,
        symbol_prefixes=("b2",),
    )
    tx_ext, tx_gt, tx_rva_map, tx_stats = curate_split(
        split_name="tinyxml2_x64_msvc",
        extracted_payload=tx_ext_full,
        gt_payload=tx_gt_full,
        target_with_acc=80,
        target_zero_acc=7,
        symbol_prefixes=("tinyxml2::",),
    )

    (out_dir / "box2d_extracted.json").write_text(json.dumps(b2_ext, indent=2), encoding="utf-8")
    (out_dir / "box2d_gt.json").write_text(json.dumps(b2_gt, indent=2), encoding="utf-8")
    (out_dir / "tinyxml2_extracted.json").write_text(json.dumps(tx_ext, indent=2), encoding="utf-8")
    (out_dir / "tinyxml2_gt.json").write_text(json.dumps(tx_gt, indent=2), encoding="utf-8")

    manifest = {
        "name": "heldout_o2_cpp_200",
        "description": (
            "Held-out -O2 stripped C++ benchmark (Box2D x64_sysv ELF + tinyxml2 x64_msvc PE)"
        ),
        "total_functions": b2_stats["selected_total"] + tx_stats["selected_total"],
        "provenance": {
            "box2d": {
                "repo": "https://github.com/erincatto/box2d",
                "ref": "v2.4.1",
                "commit": box2d_sha,
                "compiler": gxx_ver,
            },
            "tinyxml2": {
                "repo": "https://github.com/leethomason/tinyxml2",
                "ref": "HEAD",
                "commit": tiny_sha,
                "compiler": msvc_ver,
            },
        },
        "splits": [
            {
                "name": "box2d_x64_sysv",
                "extracted": "box2d_extracted.json",
                "ground_truth": "box2d_gt.json",
                "stats": b2_stats,
                "rva_map": b2_rva_map,
            },
            {
                "name": "tinyxml2_x64_msvc",
                "extracted": "tinyxml2_extracted.json",
                "ground_truth": "tinyxml2_gt.json",
                "stats": tx_stats,
                "rva_map": tx_rva_map,
            },
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    readme = (
        "# Held-Out `-O2` Stripped C++ Benchmark (`heldout_o2_cpp_200`)\n\n"
        f"- **Total functions:** {manifest['total_functions']}\n"
        f"- **Box2D (`x64_sysv` ELF, DWARF):** {b2_stats['selected_total']} functions "
        f"({b2_stats['selected_with_access']} with accesses, "
        f"{b2_stats['selected_zero_access']} zero-access), "
        f"{b2_stats['referenced_gt_structs']} GT structs, "
        f"in-bounds alignment = {b2_stats['matched_access_in_bounds_rate']:.1%}\n"
        f"- **tinyxml2 (`x64_msvc` PE, PDB):** {tx_stats['selected_total']} functions "
        f"({tx_stats['selected_with_access']} with accesses, "
        f"{tx_stats['selected_zero_access']} zero-access), "
        f"{tx_stats['referenced_gt_structs']} GT structs, "
        f"in-bounds alignment = {tx_stats['matched_access_in_bounds_rate']:.1%}\n"
    )
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Build held-out -O2 C++ benchmark")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    manifest = build_heldout_benchmark(args.out)
    print(
        json.dumps({"total_functions": manifest["total_functions"], "out": str(args.out)}, indent=2)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
