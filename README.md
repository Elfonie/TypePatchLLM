# TypePatch

**Recover types locally. Ask your agent about the code that matters.**

TypePatch turns stripped binaries into C structs you can inspect in Ghidra or query from your coding agent over MCP. A 1.7B model (1.16 GiB quantized) handles type, pointer, and vtable recovery on your own machine across x64, x86, ARM64, ARM32/Thumb-2, MIPS32 (LE/BE), PowerPC32 (BE), RISC-V (32/64), and Rust, with **no API key or cloud tokens required for inference**.

In v2.0, on the 200-function C++ `-O2` held-out test, the 1.7B local model reaches **92.1% field kind accuracy** and **98.0% pointer precision** (matching `Qwen4-35B-A3B` high thinking at 1/28th the disk size and ~11.5x the throughput). On [15 TinyXML2 functions](benchmarks/RESULTS.md#local-and-hosted-inference-on-15-functions), TypePatch v2.0 eliminated all **87 -> 0 raw pointer dereferences** locally in **12.53 seconds** (`$0.00`) on an Intel Arc B580, compared to **138.06 seconds** (`$0.14`) for Mistral Large 4 over the API.

[Use an AI agent](AGENT_GUIDE.md) · [Install the Ghidra plugin](#install) · [Model weights (v2.0)](https://huggingface.co/Elfonie/typepatch-lfm3-1.7b-v2) · [Demo](#demo) · [Benchmarks](benchmarks/RESULTS.md)

![TypePatch v1.0 vs. v2.0 benchmark gains across 967 unseen functions](assets/typepatch_v1_vs_v2_benchmarks.png)

![New architectures in TypePatch v2.0: MIPS32, PowerPC32, RISC-V, and ARM Thumb-2](assets/typepatch_v2_new_architectures.png)

![In the sample, one function subtracts from a float and plays a death sound. Another adds to it and caps it. The likely fields are health and max_health.](assets/agent-example.webp)

## Try it with an agent

Paste this into a coding agent that can run local commands:

> Set up TypePatch from https://github.com/Elfonie/TypePatchLLM using AGENT_GUIDE.md. Run the rule-based demo first. Show me the settings for this client before changing them. Then use the bundled example to explain the field at 0x14 in function 0x1012e0. Which other function uses it, and how do you know?

Or run these commands yourself with Git and Python 3.12+:

```bash
git clone https://github.com/Elfonie/TypePatchLLM.git
cd TypePatchLLM
python agent_setup.py --demo
```

The helper creates an isolated Python environment, tests the four-tool MCP connection with sample data, and prints client settings. The demo needs no GPU, model download, or Ghidra. [Connect your client and switch to the 1.7B model](AGENT_GUIDE.md) when you are ready.

[Instructions for agents](skills/typepatch/SKILL.md) · [Example input](examples/extracted_game_entity.json) · [Example source](examples/game_entity.cpp)

## In Ghidra

![In TinyXML2, Ghidra displays param_1->field_0x34 in place of a cast and an offset after TypePatch applies a struct.](assets/field-recovery.webp)

Both lines come from the same TinyXML2 function. Field names show their offsets because original debug names are stripped.

## Install

These steps are for the interactive Ghidra plugin. For agent-only use, follow the [agent guide](AGENT_GUIDE.md).

You need **Python 3.12+**, **Ghidra 12.2** with **JDK 25**, and [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) with `llama-server` on your `PATH` (or set `TYPEPATCH_LLAMA_SERVER`).

### 1. Start the local server

```bash
python -m pip install https://github.com/Elfonie/TypePatchLLM/releases/download/v2.0.0/typepatch-2.0.0-py3-none-any.whl
typepatch setup
typepatch serve
```

On first launch, TypePatch downloads the **1.16 GiB v2.0 Q4 model** and calibration file from Hugging Face (`Elfonie/typepatch-lfm3-1.7b-v2`) into `~/.cache/typepatch/` and verifies SHA-256 hashes. Leave the terminal open while using Ghidra.

### 2. Install the Ghidra extension

1. Download the [TypePatch extension ZIP](https://github.com/Elfonie/TypePatchLLM/releases/download/v2.0.0/ghidra_12.2_PUBLIC_20261212_TypePatch.zip). Leave it zipped (or let `typepatch setup --ghidra <path>` copy it for you).
2. In Ghidra's project window, open **File -> Install Extensions**, click **+** and select the ZIP.
3. Restart Ghidra. Open CodeBrowser and enable **TypePatchPlugin** under **File -> Configure** if prompted.

### 3. Try one function

Open a function in the decompiler, right-click, and choose **TypePatch -> TypePatch This Function**. **Ctrl+Z** undoes the entire patch. Once comfortable, **Tools -> TypePatch -> Sweep & Stitch Binary** recovers shared structs across functions.

<details>
<summary>Connection checks and offline setup</summary>

Run `typepatch doctor` in a second terminal. The plugin connects to `127.0.0.1:8765` and the model server uses `127.0.0.1:8080`. To prepare for offline work, run `typepatch download` while connected, then `typepatch serve --no-download` later.

</details>

## Demo

[Watch the 1080p video](assets/typepatch_demo.mp4) · [GIF version](assets/typepatch_demo.gif)

![Accelerated replay showing local TypePatch and Mistral Large 4 processing 15 TinyXML2 functions.](assets/typepatch_demo.webp)

![TypePatch v2.0 vs Mistral Large 4 on 15 TinyXML2 functions](assets/typepatch_v2_vs_mistral_large4.png)

In v2.0 on those same 15 stripped TinyXML2 functions (Intel Arc B580, 4 workers), TypePatch finished in **12.53s** at **$0.00** and removed **all 87 -> 0 raw pointer dereferences (100.0%)**, matching Mistral Large 4 (`138.06s`, `$0.1364`).

## Results

![TypePatch v2.0 vs Qwen4-35B-A3B accuracy and speed](assets/typepatch_v2_vs_qwen4_35b.png)

![TypePatch v2.0 pointer precision and clean apply across 967 functions](assets/typepatch_v2_safety_precision.png)

Evaluated across **967 unseen stripped functions** (2-pass interprocedural stitching, zero benchmark overlap):

| Suite | Functions | Clean Apply | Ptr Prec | Ptr F1 | Vtable Rec | CC Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C++ `-O2` Held-Out (`x64` Box2D + TinyXML2) | 200 | 100.0% | 98.0% | 81.4% | 98.6% | 100.0% |
| 11-Split Multi-Arch + Rust (`x64`, `x86`, `ARM`, `Rust`) | 433 | 100.0% | 89.4% | 67.8% | 97.3% | 99.1% |
| MIPS32 LE/BE (`Lua`, `mbedTLS`, `TinyXML2`) | 150 | 100.0% | 89.3% | 70.0% | 75.0% | 100.0% |
| Embedded (`PPC32`, `RISC-V 32/64`, `ARM Thumb-2`) | 184 | 99.5% | 87.1% | 64.7% | 54.2% | 100.0% |

[See full benchmark tables, Qwen4-35B / Mistral Large 4 comparisons, and limitations](benchmarks/RESULTS.md)

## Where to be careful

- **Types are predictions.** Verify pointer targets and merged structs before relying on them. Two unrelated structs with identical offsets can be merged.
- **Rust and Go.** By default, Rust binaries apply pointer/struct notes as EOL comments (`--rust-comment-only`) and Go binaries are skipped cleanly by the CLI.
- **Confidence thresholds.** The shipped `typepatch_v1_calibration.json` conformal thresholds were calibrated on v1.0; v2.0 improves raw pointer precision and recall directly, so treat v1 threshold numbers cautiously until v2 calibration is refit.

## How it works

The [Ghidra plugin](plugins/ghidra_extension) extracts decompiled code, memory accesses, and call relationships. A deterministic static evidence tagger extracts pointer, API, vtable, and store cues with control-flow liveness tracking ([schema.py](serving/schema.py)), and the [model](https://huggingface.co/Elfonie/typepatch-lfm3-1.7b-v2) emits a constrained JSON patch locked to observed offsets. The [stitcher](stitcher) merges compatible layouts across callers and callees and runs a second interprocedural pass. Ghidra applies the types and re-decompiles.

[Example input](examples/extracted_game_entity.json) · [Output schema](serving/schema.py) · [Training](train) · [Evaluation](eval) · [Tests](tests)

## License

Source code in this repository is licensed under the [MIT License](LICENSE). Model weights are derived from [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) and are subject to the [LiquidAI LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE).
