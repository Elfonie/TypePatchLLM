# TypePatch v2 Pipeline Scoreboard — `heldout_o2_cpp_200` (0 Colab CUs)

> **Model Evaluated:** Exact same `6.13`-CU `SFT-Micro LFM3-1.7B` (`models/typepatch-lfm3-1.7b-sft-micro-Q8_0.gguf`, 0 retraining CUs) re-evaluated locally on Intel Arc B580 (`Vulkan0`, `llama-server -c 65536 -cb -np 8 -fa on --jinja`) after fixing the two schema/stitcher bottlenecks.

---

## 1. Pipeline Fixes Applied (0 CUs)

1. **Non-struct `locals[]` filtered + `max_tokens=3072` + C-type `pattern` (`serving/schema.py`, `serving/client.py`, `data_factory/synthesize_sft.py`):**
   - Filtered schema/synthesizer `locals[]` (and local `names[]`) strictly to locals that appear as struct bases or pointer dereferences in `fn.accesses` (dropping non-struct scalar locals from `1,185 -> 177` in Box2D and `330 -> 49` in `tinyxml2`).
   - Added `C_TYPE_PATTERN` (`^[A-Za-z_][A-Za-z0-9_ :*]*$`) to JSON Schema `"ty"` and `"ret"` strings, blocking `},{` JSON delimiter leakage that occurred on 19 functions when `llguidance` blocked `"},{"` on old all-locals weights.
   - Raised `LlamaServerBackend.max_tokens` from `512` -> `3072`, eliminating all truncation failures on large 50–87-access `-O2` functions.
2. **Input-grounded `-O2` overlapping accesses handled in `stitcher/union_find.py` (`serving/schema.py`, `stitcher/union_find.py`):**
   - Kept fast-forward `prefixItems` locked on all structs (removing the unconstrained `"items"` fallback on overlapping bases).
   - Updated `validate_patch` so overlaps strictly grounded in observed `fn.accesses` spans are deferred to `stitch_binary` rather than dropping the entire function (invented/inflated overlaps and duplicate offsets are still rejected).
   - Added a deterministic natural-alignment tie-breaker (`+0.15` aligned vs `-0.25` unaligned) to `stitcher/union_find.py`, cleanly resolving `195` Box2D and `90` `tinyxml2` interval conflicts into `441` valid global structs.

---

## 2. Overall Scoreboard (`200` Held-Out `-O2` Functions)

| Metric | Heuristic (`v2`) | Stock `LFM3-1.7B` (`v1`) | `SFT-Micro` (`v1`) | `SFT-Micro` (`v2`) | Delta (`v2 - v1`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Total / Aligned Functions | 200 / 200 | 200 / 200 | 200 / 200 | **200 / 200** | — |
| Clean Apply Rate (Schema + C Syntax) | 100.0% | 43.5% | 49.0% | **100.0%** | **+51.0 pp** |
| Parse / Overlap / Syntax Failures | 0 / 0 / 0 | — | 53 / 98 / 0 | **0 / 0 / 0** | **-151** |
| Byte-Offset Precision | 85.6% | 90.0% | 90.8% | **85.5%** | -5.3 pp |
| Byte-Offset Recall | 100.0% | 91.1% | 95.9% | **99.9%** | **+4.0 pp** |
| Byte-Offset F1 | 92.2% | 90.5% | 93.3% | **92.1%** | -1.2 pp |
| Field Kind Acc (All Fields) | 75.7% | 73.8% | 79.0% | **78.8%** | -0.2 pp |
| Field Kind Acc (Ptr-Sized Only) | 54.1% | 50.7% | 61.4% | **60.1%** | -1.3 pp |
| Pointer Precision | 96.1% | 93.9% | 68.1% | **63.6%** | -4.5 pp |
| Pointer Recall | 13.5% | 12.7% | 40.1% | **43.4%** | **+3.3 pp** |
| Pointer F1 | 23.7% | 22.4% | 50.4% | **51.6%** | **+1.2 pp** |
| Vtable Slot (`+0x0`) Recall | 45.1% | 46.5% | 40.8% | **57.8%** | **+17.0 pp** |
| Field C-Type Acc (All Matched) | 32.2% | 34.5% | 35.8% | **40.0%** | **+4.2 pp** |
| Scalar C-Type Acc | 42.7% | 46.2% | 47.9% | **52.1%** | **+4.2 pp** |
| Signature Return Acc | 72.0% | 71.5% | 75.5% | **75.5%** | 0.0 pp |
| Signature Calling-Conv Acc | 100.0% | 71.5% | 100.0% | **100.0%** | 0.0 pp |
| Signature `has_this` Acc | 88.5% | 37.5% | 54.0% | **44.0%** | -10.0 pp |
| Signature Param-Type Acc | 10.3% | 12.6% | 15.1% | **15.6%** | +0.5 pp |
| Signature Exact Acc | 0.0% | 0.5% | 2.0% | **2.0%** | 0.0 pp |
| Abstention Rate (With Clues / Clue-Free) | 100.0% / 100.0% | 96.4% / 95.5% | 99.1% / 100.0% | **100.0% / 100.0%** | — |
| Stitched Struct Coverage | 88.5% | 21.4% | 27.3% | **87.6%** | **+60.3 pp** |
| Stitched Global Structs Count | 441 | 124 | 157 | **441** | **+284** |
| Soft ECE (10-bin) / Soft Brier | 0.3601 / 0.2375 | 0.5538 / 0.4156 | 0.5000 / 0.3969 | **0.1920 / 0.1254** | **-0.3080** |
| Calibrated Strict ECE (Platt, `val_calib_sft`) | — | 0.0072 | 0.0104 | **0.0603** | +0.0499 |
| Arc B580 Inference Wall / Throughput | 4.61s / 43.42 fn/s | 238.07s / 0.84 fn/s | 202.48s / 0.99 fn/s | **253.48s / 0.79 fn/s** | *(note 1)* |

> *Note 1:* Overall wall time rose (`202.5s -> 253.5s`) solely because `53` large Box2D functions (`v1`: cut off at `512` tokens) now finish full decoding (`125.6s -> 177.4s`), while `tinyxml2` (`0` prior truncations) sped up slightly (`76.9s -> 76.0s`, `1.14 fn/s`).

---

## 3. Per-ABI Split Breakdown

### `box2d_x64_sysv` (`113` ELF `-O2` Functions)

| Metric | Heuristic (`v2`) | Stock (`v1`) | `SFT-Micro` (`v1`) | `SFT-Micro` (`v2`) |
| --- | ---: | ---: | ---: | ---: |
| Clean Apply Rate | 100.0% | 39.8% | 41.6% | **100.0%** |
| Byte-Offset F1 | 94.0% | 92.6% | 95.0% | **93.8%** |
| Field Kind Acc (Ptr-Sized) | 59.2% | 55.9% | 65.9% | **62.4%** |
| Pointer F1 (Prec / Rec) | 32.4% (95.1% / 19.5%) | 30.8% (92.5% / 18.5%) | 53.1% (85.6% / 38.5%) | **53.2%** (68.5% / 43.5%) |
| Vtable (`+0x0`) Recall | 13.3% | 33.3% | 33.3% | **100.0%** |
| Scalar C-Type Acc | 45.0% | 49.4% | 48.1% | **53.0%** |
| Stitched Struct Coverage | 85.9% (306 structs) | 13.4% (61 structs) | 16.4% (72 structs) | **86.2%** (306 structs) |
| Stitcher Conflicts Resolved | 193 | — | 2 | **195** |

### `tinyxml2_x64_msvc` (`87` PE `-O2` Functions)

| Metric | Heuristic (`v2`) | Stock (`v1`) | `SFT-Micro` (`v1`) | `SFT-Micro` (`v2`) |
| --- | ---: | ---: | ---: | ---: |
| Clean Apply Rate | 100.0% | 48.3% | 58.6% | **100.0%** |
| Byte-Offset F1 | 88.3% | 86.0% | 89.5% | **88.3%** |
| Field Kind Acc (Ptr-Sized) | 47.8% | 44.4% | 55.9% | **57.3%** |
| Pointer F1 (Prec / Rec) | 11.6% (100.0% / 6.2%) | 10.5% (100.0% / 5.6%) | 47.7% (55.3% / 42.0%) | **49.6%** (58.3% / 43.2%) |
| Vtable (`+0x0`) Recall | 53.6% | 50.0% | 42.9% | **46.4%** |
| Scalar C-Type Acc | 33.7% | 33.9% | 47.3% | **48.6%** |
| Stitched Struct Coverage | 94.8% (135 structs) | 40.9% (63 structs) | 53.5% (85 structs) | **91.1%** (135 structs) |
| Stitcher Conflicts Resolved | 82 | — | 1 | **90** |
