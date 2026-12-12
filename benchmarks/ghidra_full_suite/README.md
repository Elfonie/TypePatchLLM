# TypePatch Multi-Suite Held-Out Benchmark (`ghidra_full_suite`)

Strictly repo-disjoint from all 15 Phase 3 training repositories + `pugixml`, dropping `<10`-line stubs and preserving stripped binaries for headless Ghidra 12.2 round-trip evaluation.

| Split | Repo | Compiler / Arch / ABI | Functions (With-Acc / Zero-Acc) | GT Structs | In-Bounds Rate |
| --- | --- | --- | ---: | ---: | ---: |
| `lua_gcc_x64_o2` | lua | gcc (Ubuntu 11.4.0) (`x64` / `sysv` / 64-bit) | 50 (42 / 8) | 26 | 100.0% |
| `mbedtls_gcc_x64_o2` | mbedtls | gcc (Ubuntu 11.4.0) (`x64` / `sysv` / 64-bit) | 50 (42 / 8) | 31 | 100.0% |
| `box2d_clang_x64_o2` | box2d | zig-0.17.1 Clang (-O2 x64) (`x64` / `sysv` / 64-bit) | 40 (39 / 1) | 57 | 100.0% |
| `box2d_clang_x64_os` | box2d | zig-0.17.1 Clang (-Os x64) (`x64` / `sysv` / 64-bit) | 40 (37 / 3) | 54 | 100.0% |
| `tinyxml2_msvc_x86_o2` | tinyxml2 | MSVC cl.exe 19.51 (x86) (/O2 /arch:IA32 x86) (`x86` / `msvc` / 32-bit) | 40 (40 / 0) | 24 | 100.0% |
| `lua_msvc_x86_o2` | lua | MSVC cl.exe 19.51 (x86) (/O2 /arch:IA32 x86) (`x86` / `msvc` / 32-bit) | 40 (34 / 6) | 29 | 100.0% |
| `box2d_arm64_elf_o2` | box2d | zig-0.17.1 Clang (-O2 aarch64) (`arm64` / `aapcs64` / 64-bit) | 40 (38 / 2) | 56 | 100.0% |
| `box2d_arm32_elf_o2` | box2d | zig-0.17.1 Clang (-O2 arm32) (`arm32` / `eabi` / 32-bit) | 40 (38 / 2) | 56 | 100.0% |
| `lua_arm32_elf_o2` | lua | zig-0.17.1 Clang (-O2 arm32) (`arm32` / `eabi` / 32-bit) | 40 (34 / 6) | 25 | 100.0% |
| `rust_pulldown_cmark_x64_msvc_o2` | pulldown-cmark | rustc 1.99.1 (58cf8f9c3 2026-10-13) (-O2 x64_msvc) (`x64` / `msvc` / 64-bit) | 40 (34 / 6) | 10 | 100.0% |
| `rust_miniz_oxide_x64_msvc_o2` | miniz_oxide | rustc 1.99.1 (58cf8f9c3 2026-10-13) (-O2 x64_msvc) (`x64` / `msvc` / 64-bit) | 13 (9 / 4) | 12 | 100.0% |

- **Total Curated Functions:** 433
- **Anti-Leakage Audit:** `0` non-`FUN_` symbol leaks, `0` forbidden training-repo symbols, checked against `80700` SFT v3 function hashes.
- **Build Wall Time:** 171.5s (`0` Colab CUs).
