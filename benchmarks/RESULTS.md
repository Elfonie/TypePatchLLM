# TypePatch Benchmark Results (v2.0 & v1.0)

[Back to the installation guide](../README.md) · [Model card (v2.0)](https://huggingface.co/Elfonie/typepatch-lfm3-1.7b-v2) · [Scoring code](../eval/scorer.py)

These measurements cover the full TypePatch pipeline, including constrained JSON generation, static evidence tagging, and 2-pass interprocedural stitching across callers and callees. The schema restricts predictions to observed byte offsets.

## TypePatch v2.0 across 967 unseen functions (Intel Arc B580)

All four suites use `typepatch-lfm3-1.7b-v2-Q4_K_M.gguf` (1.16 GiB) running locally on an Intel Arc B580 (`llama.cpp`, 4 parallel workers, 2-pass propagation):

- **C++ `-O2` Held-Out (200 fns):** x64 SysV Box2D (113) + x64 MSVC TinyXML2 (87)
- **11-Split Multi-Arch + Rust (433 fns):** x64 (`gcc`/`clang` `-O2`/`-Os`), x86 (`msvc`), ARM64, ARM32, and Rust (`pulldown-cmark`, `miniz_oxide`)
- **MIPS32 LE/BE Suite (150 fns):** big-endian and little-endian Lua, mbedTLS, and TinyXML2 (`-O2`)
- **Embedded Suite (184 fns):** PowerPC32 BE (`-O2`/`-Os`), RISC-V 32 (`-O2`/`-Os`), RISC-V 64 (`-O2`/`-Os`), and ARM Thumb-2 (`-Os`)

| Suite | Functions | Clean Apply (v1 -> v2) | Ptr Prec (v1 -> v2) | Ptr Rec (v1 -> v2) | Ptr F1 (v1 -> v2) | Vtbl Rec (v1 -> v2) | Scalar Acc (v1 -> v2) | CC Acc (v1 -> v2) | Merge F1 (v1 -> v2) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `heldout_o2_cpp_200` | 200 | 100.0% -> 100.0% | 92.8% -> **98.0%** | 49.5% -> **69.6%** | 64.5% -> **81.4%** | 71.8% -> **98.6%** | 64.4% -> **66.8%** | 100.0% -> **100.0%** | 15.1% -> 15.2% |
| `ghidra_full_suite` | 433 | 100.0% -> 100.0% | 82.3% -> **89.4%** | 45.0% -> **54.5%** | 58.2% -> **67.8%** | 56.8% -> **97.3%** | 60.8% -> **61.2%** | 99.5% -> 99.1% | 45.1% -> 45.5% |
| `mips32_suite` | 150 | 100.0% -> 100.0% | 74.0% -> **89.3%** | 34.9% -> **57.5%** | 47.4% -> **70.0%** | 41.1% -> **75.0%** | 45.1% -> **48.9%** | 0.0% -> **100.0%** | 34.9% -> 34.9% |
| `embedded_suite` | 184 | 99.5% -> 99.5% | 80.6% -> **87.1%** | 40.5% -> **51.5%** | 53.9% -> **64.7%** | 35.4% -> **54.2%** | 47.1% -> **49.2%** | 34.2% -> **100.0%** | 45.8% -> 45.8% |

![Pointer F1 and Vtable Recall v1.0 vs v2.0](../assets/typepatch_v1_vs_v2_benchmarks.png)

### New architectures breakdown (split mean across `mips32_suite` and `embedded_suite`)

| Target Family | Functions (Splits) | Calling-Conv Acc (v1 -> v2) | Ptr Precision (v1 -> v2) | Ptr F1 (v1 -> v2) |
| --- | ---: | ---: | ---: | ---: |
| MIPS32 (LE/BE) | 150 (6 splits) | 0.0% -> **100.0%** | 78.4% -> **89.6%** | 44.8% -> **69.9%** |
| PowerPC32 (BE) | 69 (3 splits) | 0.0% -> **100.0%** | 77.3% -> **89.2%** | 49.3% -> **63.1%** |
| RISC-V (32/64) | 92 (4 splits) | 43.5% -> **100.0%** | 80.5% -> **87.2%** | 59.2% -> **66.6%** |
| ARM Thumb-2 (`-Os`) | 23 (1 split) | 100.0% -> **100.0%** | 83.3% -> **87.5%** | 28.3% -> **54.7%** |

![New architectures in TypePatch v2.0](../assets/typepatch_v2_new_architectures.png)

## TypePatch v2.0 vs. Base LFM3-1.7B & Qwen4-35B-A3B (`heldout_o2_cpp_200`, 2-Pass)

Baseline runs used an NVIDIA A100-SXM4-40GB (`llama.cpp` build `e43fe3b`, `-np 4`, Flash Attention, 1-shot schema prompt). Qwen4 with `high` reasoning stopped at 140/200 functions due to compute budget; TypePatch v2.0 ran locally on an Intel Arc B580 across all 200/200 functions.

| Metric | Base LFM3-1.7B | TypePatch v1.0 | Qwen4-35B (`off`) | Qwen4-35B (`high`, n=140) | TypePatch v2.0 (Arc B580) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Disk Size (GiB) | 1.02 | 1.16 | 32.77 | 32.77 | **1.16** |
| Throughput (`-np 4`) | 0.39 fn/s | 0.70 fn/s | 0.18 fn/s | 0.06 fn/s | **0.69 fn/s** |
| Clean Apply | 98.5% | 100.0% | 97.5% | 98.6% | **100.0%** |
| Field Kind Acc (All / Ptr-Sized) | 73.5% / 49.9% | 85.4% / 73.0% | 89.0% / 80.0% | 92.8% / 86.2% | **92.1% / 86.1%** |
| Pointer Precision | 50.2% | 90.5% | 86.4% | 97.5% | **98.0%** |
| Pointer Recall / F1 | 72.4% / 59.3% | 49.7% / 64.2% | 66.6% / 75.2% | 70.3% / 81.7% | **69.6% / 81.4%** |
| Vtable (`+0x0`) Recall | 23.9% | 70.4% | 85.9% | 97.1% | **98.6%** |
| Calling-Conv Acc | 87.0% | 100.0% | 100.0% | 100.0% | **100.0%** |
| Field / Scalar C-Type Acc | 34.1% / 45.9% | 50.1% / 64.1% | 42.4% / 52.4% | 45.4% / 56.0% | **53.8% / 66.8%** |

![TypePatch v2.0 vs Qwen4-35B-A3B](../assets/typepatch_v2_vs_qwen4_35b.png)

## Local and hosted inference on 15 functions

Both local TypePatch runs and the hosted Mistral Large 4 run processed the same 15 stripped TinyXML2 functions (MSVC x86 `-O2`, 4 workers, 2 passes, Ghidra 12.2 round-trip apply). Hosted used `mistral-large-4-0` with low reasoning effort, JSON mode, and a 16,384-token limit (0 truncations).

| Metric | TypePatch v1.0 (Local B580) | Mistral Large 4 (`mistral-large-4-0` Cloud) | TypePatch v2.0 (Local B580) |
| --- | ---: | ---: | ---: |
| Processing time | 13.09 s | 138.06 s | **12.53 s** (`11.0x` faster) |
| Throughput | 1.15 fn/s | 0.11 fn/s | **1.20 fn/s** |
| Clean Apply | 100.0% (`15/15`) | 100.0% (`15/15`) | **100.0% (`15/15`)** |
| Raw pointer dereferences (`87` before) | `87 -> 13` (85.1%) | `87 -> 0` (100.0%) | **`87 -> 0` (100.0%)** |
| API Cost (15-Function Slice) | $0.00 (offline) | `$0.1364` | **$0.00 (offline)** |

![TypePatch v2.0 vs Mistral Large 4](../assets/typepatch_v2_vs_mistral_large4.png)

## Safety & anti-hallucination check

![TypePatch v2.0 higher recall and higher precision](../assets/typepatch_v2_safety_precision.png)

Across all four suites, pointer precision improved alongside recall (`+5.2` to `+15.3` percentage points) while keeping 99.5% to 100.0% valid patches.

## Reproducing the evaluation

The repository includes extracted inputs and ground-truth JSONs across [heldout_o2_cpp_200](heldout_o2_cpp_200/), [ghidra_full_suite](ghidra_full_suite/), [mips32_suite](mips32_suite/), and [embedded_suite](embedded_suite/), plus the [benchmark runner](../eval/benchmark.py) and [bake-off harness](../eval/bakeoff.py). Original compiled binaries are excluded from git.
