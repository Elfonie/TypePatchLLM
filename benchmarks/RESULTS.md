# TypePatch v1.0 benchmark results

[Back to the installation guide](../README.md) · [Model card](https://huggingface.co/Elfonie/typepatch-lfm3-1.7b-v1) · [Scoring code](../eval/scorer.py)

These measurements cover the full TypePatch pipeline, including constrained generation and a second pass that shares type information across calls. The schema limits fields to observed offsets, so offset F1 alone tells you little about which model to choose.

## What counts as a valid patch?

The scorer checks the patch for validation errors and checks the syntax of its C types. A passing patch can contain a wrong type. Ghidra can also reject individual edits. We report these separately below.

## Local results on Intel Arc B580

The [multi-architecture suite](ghidra_full_suite/) includes 433 functions across 11 builds of C, C++ and Rust projects on x64, x86, ARM32 and ARM64. The [C++ set](heldout_o2_cpp_200/) adds 113 Box2D and 87 TinyXML2 functions compiled with `-O2`. Both runs used four workers.

| Metric | Q8 · 433 | Q4 · 433 | Q4 · 200 |
| --- | ---: | ---: | ---: |
| Passed validation | 100.0% | 100.0% | 100.0% |
| Byte-Offset F1 | 90.1% | 90.1% | 92.2% |
| Field kind accuracy (all / pointer-sized) | 83.6% / 76.0% | 84.2% / 76.8% | 85.6% / 73.5% |
| Pointer Precision / Recall / F1 | 79.8% / 44.3% / 57.0% | 82.3% / 45.0% / 58.2% | 92.8% / 49.5% / 64.5% |
| Vtable (`+0x0`) Recall | 56.8% | 56.8% | 71.8% |
| Field / scalar type accuracy | 46.9% / 60.6% | 47.0% / 60.8% | 50.4% / 64.4% |
| Raw dereferences removed | 85.2% (`9,770 -> 1,449`) | 86.7% (`9,770 -> 1,302`) | N/A |
| Stitcher Merge F1 (`Prec / Rec`) | 45.1% (`78.3% / 31.7%`) | 45.1% (`78.3% / 31.7%`) | 15.1% (`42.5% / 9.2%`) |
| Precision at threshold (Coverage) | 95.71% (`26.31%`) | 95.60% (`27.62%`) | 97.50% (`27.49%`) |
| Throughput (functions/s) | Unavailable | 0.37 | 0.68 |

The Q8 scoreboard lists 0.31 functions/s for the first pass only. The two-pass timing was not recorded.

The Q4 run produced valid patches for all 633 functions. The 433-function suite also has saved Ghidra 12.2 application and re-decompilation reports. Ghidra recorded **26 errors** across two builds.

| Build | Errors | What happened |
| --- | ---: | --- |
| TinyXML2, MSVC x86 | 22 | Ghidra rejected edits to the automatic `this` parameter. |
| mbed TLS, GCC x64 | 4 | Ghidra rejected fields that would make a type contain itself. |
| Other nine builds | 0 | No application errors recorded. |

These counts describe individual edits. Several edits can belong to one function. The separate 200-function local run has no saved re-decompilation counts, so its dereference reduction is unknown.

**Reading the confidence numbers.** At the chosen threshold, the Q4 system reached 95.6% precision on the 27.62% of fields it selected in the larger suite. Results varied by platform. Precision was 84.8% at 12.8% coverage on 32-bit x86 and 20% at 2.84% coverage on Rust. Treat these estimates cautiously.

## Comparing models on the same A100

The runs used an NVIDIA A100-SXM4-40GB, `llama.cpp` build `e43fe3b`, four slots, continuous batching and Flash Attention. The other models received a system prompt and one example from the training split.

**Qwen4 with high reasoning completed 140 of 200 functions** before the compute budget ran out. Its wall time and scores describe that subset. Use the other three columns for a comparison across the full set.

| Metric | LFM3 Q4 | TypePatch Q4 | Qwen4 35B off | Qwen4 35B high (140) |
| --- | ---: | ---: | ---: | ---: |
| Disk Size | 1.02 GiB | 1.16 GiB | 32.77 GiB | 32.77 GiB |
| Peak VRAM / Host RAM | 2.36 / 3.57 GiB | 2.37 / 4.87 GiB | 26.41 / 22.45 GiB | 26.41 / 22.45 GiB |
| Wall-Clock Sweep Time | 512.1 s | 285.4 s | 1,114.7 s | 2,444.8 s |
| Throughput (`-np 4`) | 0.39 fn/s | 0.70 fn/s | 0.18 fn/s | 0.06 fn/s |
| Median Latency | 7.74 s/fn | 4.06 s/fn | 16.91 s/fn | 37.17 s/fn |
| Avg Completion Tokens | 506.2 | 488.1 | 539.6 | 4,046.3 (3,185.6 reasoning) |
| Raw JSON Validity | 100.0% | 100.0% | 100.0% | 100.0% |
| Passed validation | 98.5% | 100.0% | 97.5% | 98.6% |
| Field kind accuracy | 73.5% | 85.4% | 89.0% | 92.8% |
| Pointer Precision | 50.2% | 90.5% | 86.4% | 97.5% |
| Pointer Recall / F1 | 72.4% / 59.3% | 49.7% / 64.2% | 66.6% / 75.2% | 70.3% / 81.7% |
| Vtable (`+0x0`) Recall | 23.9% | 70.4% | 85.9% | 97.1% |
| Calling convention accuracy | 87.0% | 100.0% | 100.0% | 100.0% |
| Field / scalar type accuracy | 34.1% / 45.9% | 50.1% / 64.1% | 42.4% / 52.4% | 45.4% / 56.0% |

The Q4 results on the A100 and Arc B580 come from separate runs. For example, pointer F1 was 64.2% on the A100 and 64.5% on the B580.

## Local and hosted inference on 15 functions

![TypePatch took 13.09 seconds on an Arc B580 and Mistral Large 4 took 138.06 seconds over the network.](../assets/local-inference.webp)

[Watch the accelerated replay](../assets/typepatch_demo.mp4)

Both systems processed the same 15 stripped TinyXML2 functions compiled with MSVC for 32-bit x86. Each used four workers and two passes. The hosted run used `mistral-large-4-0` with low reasoning effort, JSON mode and a 16,384-token limit. No responses were truncated.

| Metric | TypePatch v1.0 (Local Arc B580) | Mistral Large 4 (`mistral-large-4-0` Cloud) |
| --- | ---: | ---: |
| Processing time | 13.09 s (`10.5x` faster) | 138.06 s |
| Passed validation | 100.0% (`15/15`, `0` truncated) | 100.0% (`15/15`, `0` truncated) |
| Ghidra 12.2 Applied | 32 structs / 25 vars | 32 structs / 25 vars |
| Raw pointer dereferences (`87` before) | `87 -> 13` (85.1% eliminated) | `87 -> 0` (100.0% eliminated) |
| Total Tokens | 21,665 (`0` reasoning) | 87,434 (`48,392` reasoning) |
| API Cost (15-Function Slice) | $0.00 (100% offline) | `$0.1364` (`$0.70/1M` in, `$2.10/1M` out) |

The timers include inference and stitching and stop before Ghidra applies the plan. Network time is part of the hosted result. Both runs logged seven rejected edits to the automatic `this` parameter. API cost excludes the cost of running local hardware. This small example does not predict performance on a whole binary.

### Where the tokens went

[Per-function timings and token counts](tinyxml2-inference.csv) cover the same 15 addresses in each run. Each backend made one inference request per function. All 15 TypePatch requests went to the local model. All 15 Mistral requests went to its hosted API.

| Tokens reported by each backend | TypePatch local | Mistral hosted |
| --- | ---: | ---: |
| Input | 17,391 | 33,690 |
| Output, including reasoning | 4,274 | 53,744 |
| Of which reasoning | 0 | 48,392 |
| Total | 21,665 | 87,434 |

The local run reported **75.2% fewer tokens**. Much of the difference came from Mistral’s reasoning tokens. Prompts and tokenizers also differ. These figures describe the two inference backends. Neither run measured a coding agent’s conversation, tool overhead or subscription limits.

For follow-up questions, [query the saved plan](../AGENT_GUIDE.md#ask-follow-up-questions-without-another-sweep) to avoid repeating the inference work.

## Reproducing the evaluation

The repository includes [extracted inputs and ground truth](./), the [benchmark runner](../eval/benchmark.py) and the [model comparison code](../eval/bakeoff.py). The tables summarize saved runs. The original binaries and full per-call logs aren’t bundled here.
