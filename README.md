# TypePatch

**Recover types locally. Ask your agent about the code that matters.**

TypePatch turns stripped binaries into C structs you can inspect in Ghidra or query from your coding agent over MCP. A 1.7B model handles the type recovery on your machine, with **no API key or cloud tokens required for that step**.

On [15 TinyXML2 functions](benchmarks/RESULTS.md#local-and-hosted-inference-on-15-functions), TypePatch took **13 seconds** on an Intel Arc B580. Mistral Large 4 took **138 seconds** over the network. That’s **10.5× faster** for inference and stitching in this test. Mistral resolved more of the raw pointer accesses.

Run the analysis once. Your agent can look up one struct in the saved plan and explain which functions use it. A hosted agent can still charge for chat and tool results.

[Use an AI agent](AGENT_GUIDE.md) · [Install the Ghidra plugin](#install) · [Model weights](https://huggingface.co/Elfonie/typepatch-lfm3-1.7b-v1) · [Demo](#demo) · [Benchmarks](benchmarks/RESULTS.md)

![In the sample, one function subtracts from a float and plays a death sound. Another adds to it and caps it. The likely fields are health and max_health.](assets/agent-example.webp)

## Try it with an agent

Paste this into a coding agent that can run local commands.

> Set up TypePatch from https://github.com/Elfonie/TypePatchLLM using AGENT_GUIDE.md. Run the rule-based demo first. Show me the settings for this client before changing them. Then use the bundled example to explain the field at 0x14 in function 0x1012e0. Which other function uses it, and how do you know?

Or run these commands yourself with Git and Python 3.12+.

```bash
git clone https://github.com/Elfonie/TypePatchLLM.git
cd TypePatchLLM
python agent_setup.py --demo
```

The helper creates an isolated Python environment, tests the four-tool MCP connection with sample data and prints client settings. The demo needs no GPU, model download or Ghidra. [Connect your client and switch to the 1.7B model](AGENT_GUIDE.md) when you’re ready.

You can stay in chat for the whole workflow. Real binaries need Ghidra installed, but you don’t have to open it. TypePatch runs locally. A hosted agent may send tool results to its provider.

[Instructions for agents](skills/typepatch/SKILL.md) · [Example input](examples/extracted_game_entity.json) · [Example source](examples/game_entity.cpp)

## In Ghidra

![In TinyXML2, Ghidra displays param_1->field_0x34 in place of a cast and an offset after TypePatch applies a struct.](assets/field-recovery.webp)

Both lines come from the same TinyXML2 function. The field names still show their offsets because the original names are unknown.

## Install

These steps are for the interactive Ghidra plugin. For agent-only use, follow the [agent guide](AGENT_GUIDE.md).


You’ll need **Python 3.12+**, **Ghidra 12.2** with **JDK 25**, and [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) with `llama-server` on your PATH. The release was tested with build `b13024`. You can also point `TYPEPATCH_LLAMA_SERVER` at the executable.

### 1. Start the local server

Run these commands in a Python environment of your choice.

```bash
python -m pip install https://github.com/Elfonie/TypePatchLLM/releases/download/v1.0.0/typepatch-1.0.0-py3-none-any.whl
typepatch serve
```

On first launch, TypePatch downloads the **1.16 GiB Q4 model** and calibration file to `~/.cache/typepatch/`, then checks their SHA-256 hashes. Leave the terminal open. When you see `TypePatch daemon listening`, the plugin can connect.

### 2. Install the Ghidra extension

1. Download the [TypePatch extension ZIP](https://github.com/Elfonie/TypePatchLLM/releases/download/v1.0.0/ghidra_12.2_PUBLIC_20261211_TypePatch.zip). Leave it zipped.
2. In Ghidra’s project window, open **File → Install Extensions**, click **+** and select the ZIP.
3. Restart Ghidra. Open CodeBrowser and enable **TypePatchPlugin** under **File → Configure** if prompted.

### 3. Try one function

Open a function in the decompiler, right-click and choose **TypePatch → TypePatch This Function**. Check the new types against the surrounding code. **Ctrl+Z** undoes the entire operation.

Once you’re comfortable with the results, **Tools → TypePatch → Sweep & Stitch Binary** looks for structures shared across functions.

<details>
<summary>Connection problems or offline setup</summary>

Run `typepatch doctor` in a second terminal. The plugin connects to `127.0.0.1:8765` and the model server uses `127.0.0.1:8080`. If a server is already listening on port 8080, TypePatch will reuse it. Check that it’s serving the right model.

To prepare for offline work, run `typepatch download` while connected, then `typepatch serve --no-download` when you’re offline.

</details>

## Demo

[Watch the 1080p video](assets/typepatch_demo.mp4) · [GIF version](assets/typepatch_demo.gif)

![Accelerated replay showing local TypePatch and Mistral Large 4 processing 15 TinyXML2 functions.](assets/typepatch_demo.webp)

On 15 TinyXML2 functions, TypePatch on an Intel Arc B580 took **13 seconds** and Mistral Large 4 over the network took **138 seconds**. The timers stop before Ghidra applies the results. Afterward, Ghidra showed 13 raw pointer dereferences with TypePatch and none with Mistral, down from 87.

## Results

![200 functions on one A100 took 4 minutes 45 seconds with TypePatch, 8 minutes 32 seconds with LFM3 and 18 minutes 35 seconds with Qwen4 thinking off.](assets/sweep-time.webp)

On this C++ test, TypePatch used **2.37 GiB of peak VRAM** and identified **49.7%** of the true pointers. Of the fields it marked as pointers, **90.5%** were correct. Qwen4 with reasoning off found more pointers (66.6% recall) and used 26.41 GiB.

[See all results, test conditions and Ghidra errors](benchmarks/RESULTS.md)

## Where to be careful

- **Types are predictions.** Check pointer targets and shared structs before relying on them. Two similar layouts can belong to different types.
- **Architecture matters.** The test suite covers x86, x64, ARM32 and ARM64. Confidence estimates were less reliable on 32-bit x86 than on x64.
- **Rust and Go.** The headless sweep defaults to comments for detected Rust binaries and skips detected Go binaries. Those checks are specific to the CLI.

## Other ways to use TypePatch

<details>
<summary>Headless analysis from a source checkout</summary>

The headless workflow uses Java scripts in [plugins/ghidra](plugins/ghidra), which ship in the source tree separately from the wheel. With Git installed, use a fresh Python environment and set `GHIDRA_HOME` to your Ghidra installation. Keep the model server running.

```bash
git clone https://github.com/Elfonie/TypePatchLLM.git
cd TypePatchLLM
python -m pip install -e .
typepatch sweep path/to/binary --json
```

Replace `path/to/binary` with your file. Review `plan.json` and `recovered_types.h`. The sweep applies the plan in a temporary project and saves the results in `after.json`.

</details>

## How it works

The [Ghidra plugin](plugins/ghidra_extension) extracts decompiled code, memory accesses and call relationships. The [model](https://huggingface.co/Elfonie/typepatch-lfm3-1.7b-v1) proposes a JSON patch constrained to the observed offsets. The [stitcher](stitcher) combines compatible layouts across functions. Ghidra applies the types and decompiles the function again.

[Example input](examples/extracted_game_entity.json) · [Output schema](serving/schema.py) · [Training](train) · [Evaluation](eval) · [Tests](tests)

## License

The model weights are derived from [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) and are subject to the [LiquidAI LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE). This repository does not specify a separate license for the source code.
