# TypePatch v1.0

Fast, 100% offline neuro-symbolic struct, pointer, and vtable recovery for Ghidra 12.2 (`1.16 GiB` Q4_K_M GGUF, `100.0%` clean apply).

![TypePatch v1.0 Live Demo](assets/typepatch_demo.webp)

- **Live Demo Video (1080p60 MP4):** [assets/typepatch_demo.mp4](assets/typepatch_demo.mp4) ([GIF fallback](assets/typepatch_demo.gif))
- **Hugging Face Weights & Model Card:** [huggingface.co/Elfonie/typepatch-lfm3-1.7b-v1](https://huggingface.co/Elfonie/typepatch-lfm3-1.7b-v1)
- **v1.0.0 Release Assets:** [github.com/Elfonie/TypePatchLLM/releases/tag/v1.0.0](https://github.com/Elfonie/TypePatchLLM/releases/tag/v1.0.0)

---

## Quickstart (3 Commands)

```bash
pip install -e .
typepatch setup
typepatch serve
```

Or install from the prebuilt wheel attached to the [`v1.0.0` release](https://github.com/Elfonie/TypePatchLLM/releases/tag/v1.0.0) / Hugging Face [`tools/`](https://huggingface.co/Elfonie/typepatch-lfm3-1.7b-v1/tree/main/tools) folder.

1. **`typepatch setup`** previews unified diffs, creates `.bak` backups of existing config files, configures `typepatch mcp --transport stdio` across **Claude Desktop**, **Claude Code**, **Cursor**, **Codex CLI**, and **Gemini CLI**, installs [`skills/typepatch/SKILL.md`](skills/typepatch/SKILL.md), and copies `ghidra_12.2_PUBLIC_20261211_TypePatch.zip` into Ghidra's Extensions folder when `GHIDRA_INSTALL_DIR` is detected. Pass `--dry-run` to preview changes safely without writing files, or `--ghidra <dir>` to target a specific Ghidra installation.
2. **`typepatch serve`** automatically downloads `typepatch-lfm3-1.7b-v1-Q4_K_M.gguf` (`1.16 GiB`) and `typepatch_v1_calibration.json` from [Elfonie/typepatch-lfm3-1.7b-v1](https://huggingface.co/Elfonie/typepatch-lfm3-1.7b-v1) into `~/.cache/typepatch/` with SHA-256 verification (skip with `--no-download`), launches `llama-server` (`-c 65536 -cb -np 4 -fa on --jinja`), and starts the Ghidra CodeBrowser HTTP daemon on `http://127.0.0.1:8765`.
3. **`typepatch doctor [--json]`** verifies Python dependencies, `llama-server` GPU backend detection, cached GGUF + calibration integrity, daemon/server health, `GHIDRA_INSTALL_DIR` / Java 25, and detected MCP client configs, printing exact copy-paste fix commands for any warnings or failures.

---

## Ghidra 12.2 Plugin & CLI Usage

### Ghidra 12.2 CodeBrowser Plugin
- Run `typepatch setup --ghidra /path/to/ghidra_12.2_PUBLIC` (or manually copy `ghidra_12.2_PUBLIC_20261211_TypePatch.zip` into `<GHIDRA_INSTALL_DIR>/Extensions/Ghidra/`).
- Restart Ghidra 12.2 and enable **TypePatchPlugin** under `File -> Configure...`.
- Start `typepatch serve` in a terminal, then right-click inside a decompiled function (`TypePatch -> TypePatch This Function`) or run `Tools -> TypePatch -> Sweep & Stitch Binary`. All changes apply inside a single transaction (`Ctrl+Z` reverts atomically).

### Headless CLI & MCP Server
```bash
# Single-command binary sweep -> plan.json + recovered_types.h (+ optional --apply into Ghidra)
typepatch sweep path/to/binary --json --apply

# Pre-downloaded / explicit model & calibration pull
typepatch download

# MCP server for Claude Desktop, Claude Code, Cursor, Codex CLI, Gemini CLI
typepatch mcp --transport stdio
typepatch mcp --transport http --port 8766
```

**Language & Safety Guards:**
- **Go Guard:** Compiled Go binaries (`.gopclntab`, `.go.buildinfo`) fail fast with exit code `4` (`--force-go` overrides).
- **Rust Comment-Only Default:** `--rust-comment-only` defaults to `True` on `sweep`, `run-binary`, and `apply-plan` (`--no-rust-comment-only` overrides), writing inferred Rust field annotations as harmless `[TypePatch Rust]` EOL comments instead of mutating structs.

---

## Real Ghidra Before vs. After

![Real Ghidra 12.2 Before vs. After](assets/ghidra-before-after.webp)

TypePatch never rewrites pseudocode control flow or arithmetic directly. It predicts a compact offset-locked JSON patch constrained by `llguidance` (`<|meta|>`, `<|code|>`, `<|access|>`, `<|graph|>`, `<|json|>`), stitches cross-function pointer bindings via Union-Find + Pass-2 caller/callee propagation, and writes structs and types directly into Ghidra's database so Ghidra re-decompiles nested pointer arithmetic cleanly.

---

## Benchmarks

### 1. Multi-Arch & Rust Ghidra 12.2 Round-Trip Suite (633 Unseen Functions)

Evaluated locally on an Intel Arc B580 (`llama.cpp -np 4`) with 2-pass stitching and real headless Ghidra 12.2 extraction, struct application, and re-decompilation across all 11 splits of `ghidra_full_suite` (`433` functions across `x64`, `x86-32`, `arm32`, `arm64`, and `Rust`) plus `heldout_o2_cpp_200` (`200` unseen `-O2` C++ functions):

| Metric (2-Pass) | `ghidra_full_suite` `Q8_0` (`433` fns) | `ghidra_full_suite` `Q4_K_M` (`433` fns) | `heldout_o2_cpp_200` `Q4_K_M` (`200` fns) |
| --- | ---: | ---: | ---: |
| Clean Apply Rate | **100.0%** | **100.0%** | **100.0%** |
| Byte-Offset F1 | 90.1% | 90.1% | 92.2% |
| Field Kind Acc (All / Ptr-Sized) | 83.6% / 76.0% | **84.2% / 76.8%** | 85.6% / 73.5% |
| Pointer Precision / Recall / F1 | 79.8% / 44.3% / 57.0% | **82.3% / 45.0% / 58.2%** | 92.8% / 49.5% / 64.5% |
| Vtable (`+0x0`) Recall | 56.8% | 56.8% | 71.8% |
| Field / Scalar C-Type Acc | 46.9% / 60.6% | **47.0% / 60.8%** | 50.4% / 64.4% |
| Ghidra Raw Deref Elimination | 85.2% (`9,770 -> 1,449`) | **86.7%** (`9,770 -> 1,302`) | N/A |
| Stitcher Merge F1 (`Prec / Rec`) | 45.1% (`78.3% / 31.7%`) | 45.1% (`78.3% / 31.7%`) | 15.1% (`42.5% / 9.2%`) |
| Conformal OOD Prec@tau (Coverage) | 95.71% (`26.31%`) | 95.60% (`27.62%`) | 97.50% (`27.49%`) |
| Throughput (`-np 4`, Arc B580) | 0.31 fn/s | **0.37 fn/s** | 0.68 fn/s (`0.83s` canary) |

### 2. Single-Hardware A100-40GB 4-Way Bake-Off (`heldout_o2_cpp_200`)

Evaluated on `200` unseen `-O2` C++ functions (`box2d` x64 SysV + `tinyxml2` x64 MSVC) on the exact same `NVIDIA A100-SXM4-40GB` VM and `llama.cpp` (`e43fe3b`, `-cb -np 4 -fa on --jinja`) with 2-pass stitching. Non-TypePatch models used a fair system prompt plus 1 leak-free few-shot example from the training split. `Qwen4-35B-A3B (high)` stopped at `140/200` under the session compute cap.

![Accuracy vs. Speed](assets/accuracy-vs-speed.webp)

| Metric (2-Pass) | Base LFM3-1.7B (`Q4_K_M`) | TypePatch v1.0 (`Q4_K_M`) | Qwen4-35B-A3B (`off`) | Qwen4-35B-A3B (`high`, 140/200) |
| --- | ---: | ---: | ---: | ---: |
| Disk Size | 1.02 GiB | **1.16 GiB** | 32.77 GiB | 32.77 GiB |
| Peak VRAM / Host RAM | 2.36 / 3.57 GiB | **2.37 / 4.87 GiB** | 26.41 / 22.45 GiB | 26.41 / 22.45 GiB |
| Wall-Clock Sweep Time | 512.1 s | **285.4 s** | 1,114.7 s | 2,444.8 s |
| Throughput (`-np 4`) | 0.39 fn/s | **0.70 fn/s** | 0.18 fn/s | 0.06 fn/s |
| Median Latency | 7.74 s/fn | **4.06 s/fn** | 16.91 s/fn | 37.17 s/fn |
| Avg Completion Tokens | 506.2 | **488.1** | 539.6 | 4,046.3 (3,185.6 reasoning) |
| Raw JSON Validity | 100.0% | 100.0% | 100.0% | 100.0% |
| Clean Apply Rate | 98.5% | **100.0%** | 97.5% | 98.6% |
| Field Kind Acc (All) | 73.5% | 85.4% | 89.0% | **92.8%** |
| Pointer Precision | 50.2% | 90.5% | 86.4% | **97.5%** |
| Pointer Recall / F1 | 72.4% / 59.3% | 49.7% / 64.2% | 66.6% / 75.2% | 70.3% / **81.7%** |
| Vtable (`+0x0`) Recall | 23.9% | 70.4% | 85.9% | **97.1%** |
| Calling-Conv Acc | 87.0% | **100.0%** | **100.0%** | **100.0%** |
| Field C-Type / Scalar Acc | 34.1% / 45.9% | **50.1% / 64.1%** | 42.4% / 52.4% | 45.4% / 56.0% |

![Model Comparison](assets/model-comparison.webp)

![Speed and Memory Footprint](assets/speed-and-footprint.webp)

### 3. Live Local Arc B580 vs. Mistral Large 4 (`mistral-large-4-0`, 15 Functions)

Live race on `15` stripped x86-32 MSVC `-O2` functions from `tinyxml2_msvc_x86_o2.exe` (`4` workers each, 2-pass stitcher, real headless Ghidra 12.2 round-trip apply; Mistral run with `max_tokens=16384`, `reasoning_effort="low"`, JSON mode, 0 truncations):

| Metric | TypePatch v1.0 (Local Arc B580) | Mistral Large 4 (`mistral-large-4-0` Cloud) |
| --- | ---: | ---: |
| Wall-Clock Time (15 Functions) | **13.09 s** (`10.5x` faster) | 138.06 s |
| Clean Apply Rate | **100.0%** (`15/15`, `0` truncated) | **100.0%** (`15/15`, `0` truncated) |
| Ghidra 12.2 Applied | 32 structs / 25 vars | 32 structs / 25 vars |
| Raw Pointer Derefs (`87` before) | `87 -> 13` (85.1% eliminated) | **`87 -> 0`** (**100.0%** eliminated) |
| Total Tokens | **21,665** (`0` reasoning) | 87,434 (`48,392` reasoning) |
| API Cost (15-Function Slice) | **$0.00** (100% offline) | `$0.1364` (`$0.70/1M` in, `$2.10/1M` out) |
| 1,000-Function Binary Projection | **14m 33s / $0.00** | 2h 33m / `$9.10` |

---

## Limitations (v1.0)

- **Ghidra & Runtime Requirements:** Built and verified for **Ghidra 12.2** with **Java 25** (`Temurin JDK 25`) and `llama-server` (`llama.cpp b13024+` with `--jinja`).
- **Go Binaries Excluded:** Compiled Go binaries (`.gopclntab`, `.go.buildinfo`) are rejected pre-flight (`exit 4`) unless `--force-go` is passed.
- **Rust Comment-Only Default (`--rust-comment-only`):** Out-of-distribution conformal precision on Rust fields is `20.0%` (`2.84%` coverage on `ghidra_full_suite`), so Rust fields default to `[TypePatch Rust]` EOL comments instead of mutating structs.
- **`x86-32` Conformal Precision:** Multi-arch OOD Split-Conformal precision@tau exceeds `96%` on `x64` (`96.0%`), `arm32` (`96.0%`), and `arm64` (`99.4%`), and measures `84.8%` (`84.78%` at `12.80%` coverage) on `x86-32`.
- **Whole-Binary Stitcher Merge F1:** Cross-function Union-Find struct merging reaches `45.1%` F1 (`78.3%` precision, `31.7%` recall) on `ghidra_full_suite`; unmerged per-function structs still apply cleanly without corrupting callers.

---

## Repository Layout

```text
TypePatchLLM/
├── README.md                              # Project documentation, quickstart & benchmarks
├── pyproject.toml                         # Package config & `typepatch` CLI entrypoint
├── typepatch_v1_calibration.json          # Multi-arch Split-Conformal & field-probe bundle
├── SHA256SUMS.txt                         # Release artifact SHA-256 manifest
├── assets/                                # Demo video, animated GIF & benchmark charts
├── serving/                               # CLI, setup wizard, doctor, HF hub, llama client, daemon & MCP
├── stitcher/                              # Union-Find struct stitcher & Pass-2 interprocedural propagator
├── plugins/
│   ├── ghidra/                            # Headless Java extractor & applier scripts
│   └── ghidra_extension/                  # Gradle source for Ghidra 12.2 CodeBrowser extension
├── skills/typepatch/SKILL.md              # Agent workflow skill for Claude, Codex & Gemini CLI
├── eval/                                  # Ground-truth scorer, calibration fitter & bake-off runner
├── data_factory/debug_oracle_rs/          # Rust DWARF/PDB oracle & verifier
├── examples/                              # Stripped C++ fixture & sample extracted JSON
└── tests/                                 # Unit & integration test suite
```

## License

Model weights are a derivative fine-tune of `LiquidAI/LFM3-1.7B-Base` and remain subject to the LiquidAI LFM Open License v1.0 (`lfm1.0`).
