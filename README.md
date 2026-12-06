# TypePatch — `TypePatch-306M` (`320.4M-SoftMTP`)

> **Project Goal & Locked Architecture Specification**
>
> Full feasibility study and literature review: [`Research/Binary Type-Recovery Model Spec.docx`](Research/Binary%20Type-Recovery%20Model%20Spec.docx)

---

## 1. Project Goal

**TypePatch** is a from-scratch, sub-1B, per-function **Struct & Type Recovery** engine built for modern stripped C/C++ binaries—specifically PC games and Windows desktop software (`x64_msvc` PE) alongside Linux, Android, smart TV, and monitor firmware (`x64_sysv`, `arm64_linux`, and `arm32_eabi` ELF).

Rather than rewriting decompiled code (which risks silently corrupting program logic), TypePatch acts as a fast, offline, non-destructive "detective." It reads a single stripped function plus lightweight static clues and emits a strict **100–250 token JSON annotation patch**—recovering nested struct layouts, exact byte offsets, field types, function signatures, local variable types, and conservative names—that Ghidra, IDA, or Binary Ninja applies back into its own deterministic decompiler database.

### Design Principles & Hard Boundaries

- **Non-destructive by design:** Never rewrites control flow, math, or program logic; the decompiler remains the source of truth for execution semantics.
- **Neuro-symbolic division of labor:** Deterministic code outside the neural network handles hexadecimal offset extraction, JSON grammar enforcement, standard-library pre-filtering, and cross-function whole-binary struct stitching—dedicating 100% of neural capacity to statistical type, layout, and naming inference.
- **Whole-binary local speed, zero CUDA lock-in:** Small enough (`~325 MB` in `Q8_0`) to sweep 10,000+ stripped functions locally in minutes at `$0` API cost across Intel Arc B580 (12 GB), AMD RDNA, and NVIDIA GPUs.
- **Clean-room bulk data:** Zero commercial headless scraping of IDA Pro or Binary Ninja; bulk corpus extraction relies strictly on Apache-2.0 Ghidra (and optional BSD-2-Clause `angr`) plus deterministic AST dialect augmentation.
- **Explicitly out of scope:** Recompiling AAA games into buildable source trees, cracking DRM/Denuvo/anti-cheat, or swallowing whole binaries into a single LLM context window.

---

## 2. Locked Model Architecture (`TypePatch-306M` Serving / `320.4M` Training)

| Component | Locked Specification | Details & Rationale |
| --- | --- | --- |
| **Backbone** | 24-layer Causal-Ordered Decoder-Only (`qwen3` HF layout) | `d_model=1024`, `d_ff=3072` (SwiGLU), RMSNorm, QK-Norm, RoPE (`base=100k`), tied embeddings = **306.24M params** (289.46M non-embedding). Matches HuggingFace `qwen3` dense 1:1 for zero-patch `convert_hf_to_gguf.py`, `llama-server`, and OpenVINO GenAI export. *(Stage 0b proxy check: `24L × 1024` vs. `18L × 1280`.)* |
| **Attention & KV Cache** | `n_q=8`, `n_kv=2`, `d_head=128` (4:1 GQA) | Standard head dimension across Vulkan/ROCm/CUDA/OpenVINO with strong multi-head pointer/offset separation. **12.75 KiB/tok** in `Q8_0` KV (vs. 24.00 KiB/tok in `F16`, 24L). Benchmark `q8_0` KV (~1.33 GB total VRAM @ Batch=64, ~1.2k ctx) vs. `f16` KV (~2.22 GB total VRAM @ Batch=64, ~1.2k ctx) on Intel Arc B580. |
| **Training Speed Head** | 1 Sequential DeepSeek-style Soft-MTP Layer (`+14.16M`) | Brings total training size to **320.40M params**. Uses Soft-MTP (KL gradient recovery) instead of vanilla MTP cross-entropy to prevent noisy residual gradients from degrading next-token learning at zero extra compute. **Gated in Stage 0b:** keep only if the `+10.1%` FLOPs overhead lifts held-out struct F1. |
| **Serving Artifact** | 24L Backbone GGUF `Q8_0` (~325 MB) + `llguidance` fast-forward | Flagship Batch=64 build slices off the 24L `qwen3` backbone to avoid active `llama.cpp` `draft-mtp` multi-slot (`-np > 1`) contamination and `json_schema` grammar crashes. The ~15 MB Soft-MTP weights are saved separately for Batch=1 interactive or future multi-slot + grammar MTP serving. |
| **Custom Tokenizer** | 16,384-vocab SentencePiece Unigram (MinGram-init) | Tied embeddings = **16.78M params** (`5.48%` of 306.24M serving / `5.24%` of 320.40M training). Serialized as standard SentencePiece `tokenizer.model` to bypass `convert_hf_to_gguf.py` BPE pre-tokenizer `chkhsh` rejection. Case-preserved (`ID3D11Device` vs. `device`), atomic single hex/decimal nibbles (`0x` + `[0-9a-f]`), and atomic special section tags (`<\|meta\|>`, `<\|code\|>`, `<\|access\|>`, `<\|graph\|>`, `<\|json\|>`). |

---

## 3. Input / Output Contract

### Causal Input Ordering (Simulating Bidirectional Visibility)

Placing `<|meta|>` first gives every code token pointer-width and ABI context; placing `<|access|>` and `<|graph|>` after `<|code|>` lets standard causal attention inspect the entire function body before attending to offset tables and caller/callee bindings:

```text
<|meta|> arch=x64 abi=msvc bitness=64
<|code|>
void fn_1400a210(u64 p0, f32 p1) {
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
    "cc": "__fastcall",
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

- **Offset-locked dynamic grammars:** At inference time, the plugin builds a per-function JSON Schema constraining `off` and `id` strictly to the function's observed `<|access|>` offsets and variable enums—making hallucinated hex offsets mathematically impossible.
- **Explicit pointer vs. data edges:** `kind` (`"data" | "ptr" | "vtbl"`) + `ptr_to` and `sig.cc` / `sig.has_this` let the downstream stitcher separate pointer links (`LinkDref`) from primitive field accesses (`DataDref`) without brittle C-type string parsing.
- **No verbal confidence tokens:** Confidence floats are never generated as text; exact span log-probabilities are mapped through a split-conformal temperature calibrator and injected post-hoc by the local daemon.

---

## 4. End-to-End Neuro-Symbolic Runtime Pipeline

1. **Thin Decompiler Plugin (Ghidra v1; IDA / Binary Ninja v1.1):** Canonicalizes surface syntax (`u32`, `p0`, explicit byte offsets), pre-extracts `[base + offset]` accesses, caller/callee reaching-definition bindings, strings, and lowered C++ STL/vtable residue flags (including `std::rb_tree_container` for indistinguishable `std::map`/`std::set` trees).
2. **Upstream Pre-Filter (v1.1 Add-On):** Bitness-separated (32-bit vs. 64-bit) XTRIDE-style Rust n-gram lookup resolves standard Win32/POSIX/DirectX/CRT library wrappers at `~3,000 fn/s` before touching the GPU.
3. **Cross-Vendor Batched GPU Serving (Est. `~33–35 fn/s` on Arc B580 @ Batch=64, `~5 min / 10k fns`):**
   - **Universal Default (AMD, NVIDIA, Intel Arc, Apple Silicon):** `llama-server -cb -np 64 -fa on -ctk q8_0 -ctv q8_0` (Vulkan/ROCm/CUDA/Metal) with GGUF `Q8_0` + `llguidance` fast-forward tokens, plus a 1-function startup canary check to auto-disable Vulkan cooperative matrix on buggy Intel `anv` drivers.
   - **Intel Arc B580 Fast-Path:** OpenVINO GenAI (`INT8` IR weights tapping all 160 XMX engines + native XGrammar structured outputs).
4. **Post-Hoc Calibration Layer:** Computes calibrated confidence floats from span log-probabilities so plugins only apply annotations above the user's confidence threshold.
5. **Downstream Deterministic Struct Stitcher (Rust/Python Daemon):** Builds a Type Distribution Graph over the binary's call graph and runs RecStruct-style Stack-Driven Union-Find to merge partial per-function struct layouts into complete nested and recursive structs (with a v1.1 CLASScanner-style Object Flow Graph pass to cluster C++ virtual-dispatch methods sharing vtable constructors).

---

## 5. Data Factory & 6-Day Training Plan (950 Colab Pro+ CUs)

Training runs in pure PyTorch + `torchao` FP8 on Colab Pro+ H100 (or Blackwell G4, verified live via Colab compute-unit rate) using 24-hour unattended background execution to stay inside the 6-day target.

### Optimization & Corpus Rules

- **Optimizer & Schedule:** NorMuon + Polar Express (2D hidden matrices, spectral norm + `1/D` weight decay) + AdamW (1D/embeddings), `Complete(d)P` zero-shot proxy transfer, Warmup-Stable-Decay (WSD) with 4-hour Drive checkpoints and 15% linear cooldown, plus late EMA averaging.
- **Target Corpus Mix (v1):** `40%` Windows PE (`x64_msvc` via Assemblage + `xwin`/`clang-cl`/`lld-link` PDBs), `35%` `x64_sysv`, `25%` `arm64_linux` across `-O0..-O3` and `-Os` (`arm32_eabi` deferred to v1.1).
- **Extraction & Hygiene:** Apache-2.0 Ghidra headless (native Java scripts, `-Xmx6G`, `/tmp` on `tmpfs`, 8 workers per 16 vCPUs, 60s `Popen.kill()`) + optional BSD-2-Clause `angr` + deterministic Tree-sitter AST rewriting for synthetic IDA/Binja surface idioms. Ground-truth layouts parsed via Rust `gimli`/`pdb`. Strictly Git-repository-disjoint train/val/test splits + MinHash deduplication + deterministic evidence-gated `"unknown"` name masking.

### Stage Allocation

| Stage | Timing | Budget | Deliverable / Gate |
| --- | --- | --- | --- |
| **External Data Factory** | Day 1 | 0 CUs (local PC or ~$15–30 spot CPU) | Cross-compiled binaries, headless Ghidra extraction, Rust `gimli`/`pdb` verifier, 16,384 SentencePiece Unigram `tokenizer.model`, repo-disjoint eval splits. |
| **Stage 0: B580 Canary + Proxy Sweep** | Days 1–2 | ~45 CUs | **Day 1 Gate (0 CUs):** Dummy 24L `qwen3` + `tokenizer.model` → `convert_hf_to_gguf.py` → `llama-server` (`-cb -np 64` + `llguidance`) & OpenVINO benchmark on Arc B580. **Proxy Sweep:** 45M model comparing NorMuon vs. AdamW, `24L×1024` vs. `18L×1280`, pseudocode-first ordering, and Soft-MTP F1 lift. |
| **Stage 1: FP8 Domain Pretraining** | Days 2–3 | ~500 CUs | WSD plateau over ~40B–50B deduplicated domain tokens (C/C++ source & headers, stripped pseudocode + access tables, aligned IR/pairs). |
| **Stage 2: WSD Cooldown + Verified SFT** | Days 3–4 | ~220 CUs | 15% linear WSD cooldown into 3–5 epochs of compiler-verified SFT (variable renaming, caller-dropout, synthetic IDA/Binja dialects). Gate on held-out repo Byte-Offset F1 + small manual interactive IDA Free / Binja Free eval slice. |
| **Stage 3: GRPO + CalibraRL** | Days 4–5 | ~130 CUs | Critic-free RLVR scored directly against the DWARF/PDB + ABI-alignment verifier, plus CalibraRL Beta-posterior abstention rewards and Brier penalties to suppress hallucinations without Abstention Inflation. |
| **Stage 4: Calibration, Export & Optional QAT** | Days 5–6 | ~55 CUs | Average late EMA checkpoints, fit split-conformal log-prob thresholds, export flagship GGUF `Q8_0` + OpenVINO IR `INT8`, and optionally run ~5,000 steps of KL-QAT-STE for a secondary `Q4_0` CPU tier. |
| **Total** | **6 Days** | **950 CUs** | End-to-end verified release artifacts. |

---

## 6. Evaluation Scoreboard & V2 Roadmap

### Core Metrics (Scored Strictly on Held-Out Upstream Repositories)

- **Clean Apply Rate:** % of outputs that parse as valid JSON, contain zero invented offsets, pass C/ABI alignment checks, and import cleanly into Ghidra.
- **Byte-Offset & Size F1:** Exact field boundary recovery against unstripped DWARF/PDB debug symbols.
- **Type & Signature Accuracy:** Exact match on primitives, arrays, pointers, nested structs, `kind` (`data`/`ptr`/`vtbl`), and function signatures.
- **Calibration / Abstention Rate:** Expected Calibration Error (ECE) and selective accuracy when emitting `"unknown"` on evidence-free targets (verifying zero Abstention Inflation).

### Planned Repository Structure

```text
TypePatchLLM/
├── README.md                                        # Project goal, locked spec & schema contract
├── Research/
│   └── Binary Type-Recovery Model Spec.docx         # Full late-2026 feasibility & research report
├── data_factory/
│   ├── build_toolchains/                            # xwin/clang-cl (Win PE) + GCC/Clang (ELF/ARM64)
│   ├── ghidra_java/                                 # Native Java headless extractor (-Xmx6G)
│   ├── debug_oracle_rs/                             # Rust gimli (DWARF) + pdb (CodeView) parser
│   └── dialect_aug/                                 # Tree-sitter IDA/Binja AST rewriter & masker
├── tokenizer/                                       # 16,384 SentencePiece Unigram (MinGram-init)
├── train/
│   ├── model_qwen3_softmtp.py                       # 24L qwen3 backbone + optional Soft-MTP head
│   ├── optim_normuon.py                             # NorMuon + Polar Express + Complete(d)P + WSD
│   ├── pretrain_sft.py                              # PyTorch + torchao FP8 training loop
│   └── rlvr_calibrarl.py                            # GRPO + CalibraRL + DWARF/PDB verifier
├── eval/                                            # Repo-disjoint eval harness + conformal calibrator
├── serving/                                         # GGUF/OpenVINO export, B580 canary, llguidance schemas
├── stitcher/                                        # RecStruct Stack-Driven Union-Find daemon
└── plugins/                                         # Thin Ghidra v1 (IDA / Binja v1.1) bridges
```

### Track 2 (Future V2 Upgrade — Same Corpus, Verifier & Stitcher)

Once Track 1 is shipped and validated in production, reuse the exact same dataset, DWARF/PDB verifier, and Union-Find daemon to build **Track 2**: a **287M** Non-Autoregressive **18L Bidirectional Slot-Encoder (217M) + 4L Micro-Decoder (48M) + Parallel Slot Heads (5M) + Tied Embeddings (16.8M)** that classifies all pre-extracted offsets in a single forward pass and invokes the micro-decoder strictly for evidence-gated names (`~70 fn/s` and `~0.45 GB` VRAM at Batch=64 on Intel Arc B580).
