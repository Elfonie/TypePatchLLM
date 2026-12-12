# TypePatch SFT Micro-Test Scoreboard — `heldout_o2_cpp_200`

> **Experiment:** `6.13` Colab Compute Units (`NVIDIA L4`, BF16 LoRA `r=32, alpha=64` merged into `LiquidAI/LFM3-1.7B` -> GGUF `Q8_0`), trained on `7,855` compiler-verified repo-disjoint functions (`sqlite3`, `cjson`, `zlib`, `zstd`, `imgui`, `recast`, `bullet3` across `x64_sysv` ELF & `x64_msvc` PE) with `634` `pugixml` validation examples (`init_val_loss: 0.5983 -> best_val_loss: 0.1356` at Epoch 1). Evaluated locally on Intel Arc B580 (`Vulkan0`, `llama-server` `-c 65536 -np 8 -fa on --jinja`).

---

## 1. Overall 3-Way Scoreboard (Micro-Averaged Across All 200 Functions)

| Metric | Heuristic | Stock `LFM3-1.7B` | `SFT-Micro LFM3-1.7B` | Delta (`SFT - Stock`) |
| --- | ---: | ---: | ---: | ---: |
| Total / Aligned Functions | 200 / 200 | 200 / 200 | 200 / 200 | — |
| Clean Apply Rate (Schema + C Syntax) | 100.0% | 43.5% | **49.0%** | **+5.5 pp** |
| C Syntax Errors (`(long) long`, `u8 [16]`, etc.) | 0 | 5 | **0** | **-5** |
| Byte-Offset Precision | 94.3% | 90.0% | **90.8%** | +0.8 pp |
| Byte-Offset Recall | 94.2% | 91.1% | **95.9%** | **+4.8 pp** |
| Byte-Offset F1 | 94.2% | 90.5% | **93.3%** | **+2.8 pp** |
| Field Kind Acc (All Fields) | 75.3% | 73.8% | **79.0%** | **+5.2 pp** |
| Field Kind Acc (Ptr-Sized Only) | 54.7% | 50.7% | **61.4%** | **+10.7 pp** |
| Pointer Precision | 96.1% | 93.9% | 68.1% | -25.8 pp |
| Pointer Recall | 13.5% | 12.7% | **40.1%** | **+27.4 pp** |
| Pointer F1 | 23.7% | 22.4% | **50.4%** | **+28.0 pp** |
| Vtable Slot (`+0x0`) Recall | 45.1% | 46.5% | 40.8% | -5.7 pp |
| Field C-Type Acc (All Matched) | 32.0% | 34.5% | **35.8%** | +1.3 pp |
| Scalar C-Type Acc | 42.6% | 46.2% | **47.9%** | +1.7 pp |
| Signature Return Acc | 72.0% | 71.5% | **75.5%** | +4.0 pp |
| Signature Calling-Conv Acc | 100.0% | 71.5% | **100.0%** | **+28.5 pp** |
| Signature `has_this` Acc | 88.5% | 37.5% | **54.0%** | **+16.5 pp** |
| Signature Param-Type Acc | 10.3% | 12.6% | **15.1%** | +2.5 pp |
| Signature Exact Acc | 0.0% | 0.5% | **2.0%** | **+1.5 pp** |
| Abstention Rate (With Clues) | 100.0% | 96.4% | 99.1% | +2.7 pp |
| Abstention Rate (Clue-Free) | 100.0% | 95.5% | **100.0%** | +4.5 pp |
| Stitched Struct Coverage | 88.9% | 21.4% | **27.3%** | **+5.9 pp** |
| Stitched Global Structs Count | 441 | 124 | 157 | +33 |
| Arc B580 Throughput (fn/s) | 44.09 | 0.84 | **0.99** | **+18%** |

---

## 2. Per-ABI Split Breakdown

### `box2d_x64_sysv` (`113` ELF `-O2` Functions)

| Metric | Heuristic | Stock `LFM3-1.7B` | `SFT-Micro LFM3-1.7B` |
| --- | ---: | ---: | ---: |
| Clean Apply Rate | 100.0% | 39.8% | **41.6%** |
| Byte-Offset F1 | 95.3% | 92.6% | **95.0%** |
| Field Kind Acc (Ptr-Sized) | 59.8% | 55.9% | **65.9%** |
| Pointer F1 (Prec / Rec) | 32.4% (95.1% / 19.5%) | 30.8% (92.5% / 18.5%) | **53.1%** (85.6% / 38.5%) |
| Vtable (`+0x0`) Recall | 13.3% | 33.3% | 33.3% |
| Signature CC Acc | 100.0% | 100.0% | **100.0%** |
| Signature `has_this` Acc | 83.2% | 47.8% | **62.8%** |

### `tinyxml2_x64_msvc` (`87` PE `-O2` Functions)

| Metric | Heuristic | Stock `LFM3-1.7B` | `SFT-Micro LFM3-1.7B` |
| --- | ---: | ---: | ---: |
| Clean Apply Rate | 100.0% | 48.3% | **58.6%** |
| Byte-Offset F1 | 91.8% | 86.0% | **89.5%** |
| Field Kind Acc (Ptr-Sized) | 48.6% | 44.4% | **55.9%** |
| Pointer F1 (Prec / Rec) | 11.6% (100.0% / 6.2%) | 10.5% (100.0% / 5.6%) | **47.7%** (55.3% / 42.0%) |
| Vtable (`+0x0`) Recall | 53.6% | 50.0% | 42.9% |
| Signature CC Acc | 100.0% | 34.5% | **100.0%** |
| Signature `has_this` Acc | 95.4% | 24.1% | **42.5%** |

---

## 3. Post-Hoc Calibration (Fitted Strictly on Held-Out `pugixml` `val_calib`)

| Model | Raw ECE (10-bin) | Raw Brier | Calibrated ECE (10-bin) | Calibrated Brier | Val-Fitted Calibrator |
| --- | ---: | ---: | ---: | ---: | --- |
| Stock `LFM3-1.7B` | 0.3544 | 0.2966 | **0.0097** | **0.0142** | Platt (`a=17.0, b=-1.8`) |
| `SFT-Micro LFM3-1.7B` | 0.3983 | 0.3911 | **0.0104** | **0.0683** | Platt (`a=17.0, b=-1.4`) |

---

## 4. Concrete Failure-Mode Analysis & Phase 3 Action Items

1. **`max_tokens=512` truncation accounts for 100% of Box2D `Parse/schema` failures (`53/53`):**
   - Huge `-O2` functions with 30–106 locals emit >512 JSON tokens just listing `locals[]` + `fields[]`, cutting off mid-JSON around char `1,385–1,396`. Raising `LlamaServerBackend.max_tokens` to `1024–1536` (and omitting redundant trivial `locals` or keeping `locals` compact) eliminates these truncations and unblocks `stitched_struct_coverage`.
2. **Overlapping `-O2` vectorized/unaligned accesses account for `tinyxml2` overlap errors (`76` overlapping `p0` fields, `22` in Box2D):**
   - Under `-O2`, MSVC & GCC emit overlapping stores (e.g. `p0 +0x0 (8B)` + `p0 +0x1 (4B)` or `+0x0 (4B)` + `+0x2 (8B)`). Currently `build_dynamic_json_schema` switches to `"items"` and allows the model to emit both offsets, which then fail `validate_patch`'s non-overlap check, AND `synthesize_sft.py` dropped overlapping examples during SFT. Merging/disambiguating overlapping accesses deterministically in `TypePatchExtract` / `schema.py` will boost `clean_apply_rate` directly toward `~95%+`.
3. **Why `has_this` is `54.0%` (still below Heuristic's `88.5%`) and `tinyxml2` `vtbl_recall` dropped `50.0% -> 42.9%`:**
   - `sqlite3`, `cjson`, `zlib`, and `zstd` are pure C (`has_this=False`), while `pugixml`/`tinyxml2` are almost all C++ methods (`has_this=True`), and `synthesize_sft.py` dropped many C++ destructor/virtual functions when local/unaligned bases failed matching. Balancing Phase 3 training toward C++ member functions + explicit vtable calls (`vtable_slot_call`) will fix both `has_this` and `vtbl_recall`.
4. **Why `sig_param_type_acc` (`15.1%`) and `field_type_acc` (`35.8%`) stayed modest:**
   - When clue-free, our SFT synthesis masked struct-pointer types to `"unknown*"`, while `eval/scorer.py` checks exact GT struct names (e.g., `b2Body*`, `XMLNode*`). Tracking `scalar_type_acc` (`47.9%`) and `kind_acc_ptr_sized` (`61.4%`) separately confirms the model learned pointer-vs-data semantics cleanly without hallucinating names (`100.0%` clue-free abstention).
