# TypePatch — `TypePatch-LFM3-1.7B`

> **Product-First Neuro-Symbolic Struct & Type Recovery Engine**
>
> Full feasibility study & literature review: [`Research/Binary Type-Recovery Model Spec.docx`](Research/Binary%20Type-Recovery%20Model%20Spec.docx)

---

## 1. Project Goal

**TypePatch** is a fast, offline, non-destructive **Struct & Type Recovery** engine built for modern stripped C/C++ binaries—covering Windows desktop/game binaries (`x64_msvc` PE) alongside Linux, Android, and embedded ELF targets (`x64_sysv`, `arm64_linux`, and `arm32_eabi`).

Rather than rewriting decompiled code (which risks silently corrupting program logic), TypePatch acts as a neuro-symbolic "detective." It reads a single stripped function plus lightweight static clues and emits a strict **100–250 token JSON annotation patch**—recovering nested struct layouts, exact byte offsets, field types, function signatures, local variable types, and conservative names—that Ghidra (and later IDA / Binary Ninja) applies directly into its own deterministic decompiler database.

### Design Principles & Hard Boundaries

- **Non-destructive by design:** Never rewrites control flow, math, or program logic; the decompiler remains the source of truth for execution semantics.
- **Neuro-symbolic division of labor:** Deterministic P-code/AST extraction handles hexadecimal offset enumeration, offset-locked JSON Schema enforcement (`llguidance`), and whole-binary cross-function struct stitching—dedicating 100% of neural capacity to statistical type, layout, and naming inference.
- **Product-first validation (0 CUs upfront):** The Ghidra plugin, dynamic offset-locked `llguidance` grammar, RecStruct Union-Find stitcher, and before/after audit runner ship first against stock `LiquidAI/LFM3-1.7B` (`enable_thinking: false`). We audit real stripped C++ binaries and measure exact failure modes *before* spending any Colab Pro+ compute units.
- **Clean-room bulk data:** Zero commercial headless scraping of IDA Pro or Binary Ninja; dataset extraction relies strictly on Apache-2.0 Ghidra + Rust `gimli`/`pdb` + deterministic AST dialect augmentation.
- **Explicitly out of scope:** Recompiling AAA games into buildable source trees, cracking DRM/Denuvo/anti-cheat, or swallowing whole binaries into a single LLM context window.

---

## 2. Backbone Architecture (`LiquidAI/LFM3-1.7B`)

| Component | Locked Specification | Details & Rationale |
| --- | --- | --- |
| **Backbone** | `LiquidAI/LFM3-1.7B` (Phase 1) → `LiquidAI/LFM3-1.7B-Base` (Phase 3 fine-tune) | **1.73B params**, 24-layer tri-hybrid stack: **13 gated short convolutions (`conv_L_cache=7`) + 5 sliding-window attention (`window=256`) + 6 global GQA layers (`n_q=16, n_kv=4, d_head=128`)**. Pretrained on **22T tokens** (256K max context). Native first-class support in `transformers`, `llama.cpp` (`src/models/lfm3.cpp` + `conversion/lfm3.py`), and OpenVINO GenAI. *(License: LFM Open License v1.0.)* |
| **Memory & KV Cache** | `~1.84 GB` (`Q8_0`) / `~1.0 GB` (`Q4_K_M`), `<0.7 GB` KV+conv state @ Batch=64 | Only the 6 global attention layers grow KV cache with sequence length (`12 KiB/tok` in F16 / `~6.4 KiB/tok` in `Q8_0`), making continuous batching fast and tiny on **Intel Arc B580 (12 GB VRAM)**, AMD RDNA, NVIDIA, and Apple Silicon. |
| **Inference Mode** | Non-thinking (`enable_thinking: false`) + `llguidance` fast-forward | LFM3's chat template supports `enable_thinking: false` directly (`<think></think>` prefill), eliminating reasoning-token overhead during 10k-function whole-binary sweeps. |
| **Offset-Locked Decoding** | Dynamic per-function `json_schema` via `llguidance` | Native LFM3 BPE splits hex addresses (`0x1400a210` → `['0','x','140','0','a','210']`); dynamic `enum` constraints over observed `<|access|>` offsets make hallucinated offsets mathematically impossible. |

---

## 3. Input / Output Contract

### Causal Input Ordering (Simulating Bidirectional Visibility)

Placing `<|meta|>` first gives pointer-width and ABI context; placing `<|access|>` and `<|graph|>` after `<|code|>` lets LFM3's 13 short-convolution + 5 256-token sliding-window + 6 global layers inspect the complete function body directly before reading offset tables and emitting JSON:

```text
<|meta|> arch=x64 abi=sysv bitness=64
<|code|>
void fn_401120(u64 p0, f32 p1) {
    f32 v0 = *(f32 *)(p0 + 0x18) - p1;
    *(f32 *)(p0 + 0x18) = v0;
    if (v0 <= 0.0f) { *(u8 *)(p0 + 0x20) = 1; }
}
<|access|>
p0: +0x18 (4B f32, RW), +0x20 (1B u8, W)
flags: none
<|graph|>
callers: main_loop(p0->arg0)
callees: play_sound(u32)
strings: "player_death_sfx"
<|json|>
```

### Strict JSON Output Schema (~100–250 Tokens)

```json
{
  "sig": {
    "ret": "void",
    "cc": "__sysv",
    "has_this": true,
    "params": [
      {"id": "p0", "ty": "Player*"},
      {"id": "p1", "ty": "float"}
    ]
  },
  "locals": [
    {"id": "v0", "ty": "float"}
  ],
  "structs": [
    {
      "base": "p0",
      "name": "Player",
      "fields": [
        {"off": "0x18", "sz": 4, "kind": "data", "ty": "float", "ptr_to": null, "arr": 1},
        {"off": "0x20", "sz": 1, "kind": "data", "ty": "bool",  "ptr_to": null, "arr": 1}
      ]
    }
  ],
  "names": [
    {"id": "fn",   "name": "apply_damage"},
    {"id": "p0",   "name": "player"},
    {"id": "p1",   "name": "damage"},
    {"id": "v0",   "name": "new_health"},
    {"id": "0x18", "name": "health"},
    {"id": "0x20", "name": "is_dead"}
  ]
}
```

### Schema & Calibration Guarantees

- **Offset-locked dynamic grammars:** `serving/schema.py` compiles a per-function JSON Schema constraining `structs[*].base`, `fields[*].off`, `sig.params[*].id`, `locals[*].id`, and `names[*].id` strictly to observed entities from `<|access|>` and the function's variable map.
- **Explicit pointer vs. data edges:** `kind` (`"data" | "ptr" | "vtbl"`) + `ptr_to` let the RecStruct stitcher separate pointer links (`LinkDref`) from primitive fields (`DataDref`) cleanly without brittle C-type string parsing.
- **Conservative naming (`"unknown"`):** When a stripped function lacks semantic clues (strings, informative callees), TypePatch emits `"unknown"` rather than inventing plausible-sounding names—preserving type/layout precision while avoiding misleading renames.

---

## 4. Product-First 3-Phase Roadmap

1. **Phase 1 — End-to-End Product MVP (0 CUs, Shipped First)**
   - Thin Ghidra 12.2 Java plugin (`plugins/ghidra/TypePatchExtract.java`, `TypePatchApply.java`, `TypePatchLive.java`).
   - Locked I/O contract + dynamic `llguidance` schema builder + validator (`serving/schema.py`).
   - Non-thinking `llama-server` client for stock `LiquidAI/LFM3-1.7B` + offline deterministic `HeuristicBaselineBackend` (`serving/client.py`).
   - RecStruct Stack-Driven Union-Find cross-function stitcher (`stitcher/union_find.py`).
   - Local HTTP daemon (`serving/daemon.py`), one-command headless CLI (`typepatch run-binary`), and Before/After Markdown audit generator (`eval/audit.py`).
   - **Gate:** Audit stock `LiquidAI/LFM3-1.7B` on real stripped C++ binaries on Intel Arc B580 to see real before/after output and pinpoint exact failure modes before spending any Colab CUs.

2. **Phase 2 — Compiler-Verified Data Factory & Held-Out Eval (0 CUs, Gated on Phase 1 Audit)**
   - Rust `gimli`/`pdb` ground-truth DWARF & CodeView extractor + RLVR verifier (`data_factory/debug_oracle_rs/`).
   - Multi-ABI build harness (`x64_msvc` PE/PDB via `xwin`/`clang-cl`, `x64_sysv`, `arm64_linux`, `-O0..-O3/-Os`) + Tree-sitter IDA/Binja AST dialect rewriter + repo-disjoint MinHash splitter.

3. **Phase 3 — Colab Pro+ Fine-Tuning & RLVR (~750–850 CUs, Only If Phase 1 Audit Shows Headroom)**
   - Full-parameter BF16 continual decompiler adaptation + compiler-verified SFT on `LiquidAI/LFM3-1.7B-Base` (24h H100/G4 runs, WSD schedule + 4h HF/Drive checkpoints).
   - Critic-free GRPO + CalibraRL scored directly by our deterministic Rust `gimli`/`pdb` + ABI-alignment verifier.
   - Late EMA checkpoint averaging, split-conformal log-prob calibration, and `Q8_0` GGUF / OpenVINO IR `INT8` export.

---

## 5. Quickstart (Intel Arc B580 / Local `llama-server`)

### 1. Start `llama-server` with stock `LiquidAI/LFM3-1.7B-GGUF:Q8_0`

```bash
llama-server -hf LiquidAI/LFM3-1.7B-GGUF:Q8_0 \
  --host 127.0.0.1 --port 8080 -c 32768 -cb -np 16 -fa on --jinja
```

*(Verified on **Intel Arc B580 Vulkan0 (`llama.cpp b13024`)**: keep default `f16` KV cache—passing `-ctk q8_0 -ctv q8_0` triggers a Vulkan `SET_ROWS` buffer error on `cache_k_l2`. Because LFM3 has only 6 global attention layers, `f16` KV cache is already tiny at `12 KiB/tok`. Run `typepatch canary --server http://127.0.0.1:8080` first; if you ever see garbled JSON on older `anv` drivers, restart with `GGML_VK_DISABLE_COOPMAT=1`.)*

### 2. Verify the 1-function canary & run on extracted fixtures or binaries

```bash
# 1) Canary check against stock LFM3-1.7B
typepatch canary --server http://127.0.0.1:8080

# 2) Run directly on the pre-extracted stripped C++ fixture (no local Ghidra required)
typepatch run-extracted examples/extracted_game_entity.json --backend llama --server http://127.0.0.1:8080

# 3) Or run full Ghidra extract -> LFM3-1.7B + llguidance -> Union-Find stitch -> Ghidra apply -> Before/After report
typepatch run-binary /path/to/stripped_binary --out ./runs/demo --backend llama --server http://127.0.0.1:8080

# 4) Or run completely offline using the deterministic heuristic backend (0 GPU)
typepatch run-binary /path/to/stripped_binary --out ./runs/smoke --backend heuristic
```

`run-extracted` writes `plan.json`, `raw_results.json`, and `report.md` (defaulting to `./runs/<fixture_name>/`); `run-binary` additionally writes `extracted.json` and post-patch Ghidra `after.json`.

### 3. Live Ghidra CodeBrowser workflow

1. Start the local TypePatch daemon:
   ```bash
   typepatch serve --port 8765 --backend llama --server http://127.0.0.1:8080
   ```
2. Add `plugins/ghidra` to Ghidra's **Script Manager** directories and run `TypePatchLive.java` on any open stripped binary.

---

## 6. Repository Structure

```text
TypePatchLLM/
├── README.md                          # Spec, contract, product-first roadmap & quickstart
├── pyproject.toml                     # Package config & `typepatch` CLI entrypoint
├── Research/
│   └── Binary Type-Recovery Model Spec.docx
├── serving/
│   ├── schema.py                      # Canonical I/O models, prompt formatter, dynamic llguidance schema & validator
│   ├── client.py                      # LlamaServerBackend (LFM3 non-thinking) & HeuristicBaselineBackend
│   ├── daemon.py                      # Local HTTP /analyze_binary daemon for Ghidra GUI integration
│   └── cli.py                         # `typepatch` CLI (`canary`, `serve`, `run-binary`)
├── stitcher/
│   └── union_find.py                  # RecStruct Stack-Driven Union-Find & interval conflict resolver
├── plugins/
│   └── ghidra/
│       ├── TypePatchExtract.java      # Ghidra 12.2 headless/GUI P-code + canonical C extractor
│       ├── TypePatchApply.java        # Non-destructive struct & symbol applier + re-decompiler
│       └── TypePatchLive.java         # One-click CodeBrowser bridge to local TypePatch daemon
├── eval/
│   └── audit.py                       # Side-by-side Before/After Markdown audit & failure-mode checklist
├── examples/
│   └── game_entity.cpp                # Realistic stripped C++ benchmark (nested structs, vtable, clue-free helper)
└── tests/
    ├── test_schema_llguidance.py      # Dynamic JSON schema + real llguidance grammar tests
    ├── test_stitcher.py               # Union-Find, transitive LinkDref, cycle & conflict tests
    └── test_e2e_ghidra.py             # End-to-end stripped -O2 C++ ELF test via Ghidra 12.2
```
