# TypePatch Benchmark Scoreboard — `heldout_o2_cpp_200`

## 1. Overall (Micro-Averaged Across All Splits)

| Metric | heuristic | llama:LFM3-1.7B |
| --- | ---: | ---: |
| Total / Aligned Functions | 200 / 200 | 200 / 200 |
| Clean Apply Rate (Schema + C Syntax) | 100.0% | 43.5% |
| Byte-Offset Precision | 94.3% | 90.0% |
| Byte-Offset Recall | 94.2% | 91.1% |
| Byte-Offset F1 | 94.2% | 90.5% |
| Field Kind Acc (All Fields) | 75.3% | 73.8% |
| Field Kind Acc (Ptr-Sized Only) | 54.7% | 50.7% |
| Pointer Precision | 96.1% | 93.9% |
| Pointer Recall | 13.5% | 12.7% |
| Pointer F1 | 23.7% | 22.4% |
| Vtable Slot (`+0x0`) Recall | 45.1% | 46.5% |
| Field C-Type Acc (All Matched) | 32.0% | 34.5% |
| Scalar C-Type Acc | 42.6% | 46.2% |
| Signature Return Acc | 72.0% | 71.5% |
| Signature Calling-Conv Acc | 100.0% | 71.5% |
| Signature `has_this` Acc | 88.5% | 37.5% |
| Signature Param-Type Acc | 10.3% | 12.6% |
| Signature Exact Acc | 0.0% | 0.5% |
| ECE (10-bin, Strict Fn Correct) | 0.9350 | 0.3544 |
| Brier Score (Strict) | 0.9350 | 0.2966 |
| ECE (10-bin, Soft Field Acc) | 0.3918 | 0.5538 |
| Abstention Rate (With Clues) | 100.0% | 96.4% |
| Abstention Rate (Clue-Free) | 100.0% | 95.5% |
| Stitched Struct Coverage | 88.9% | 21.4% |
| Stitched Global Structs Count | 441 | 124 |
| Throughput (fn/s) | 44.09 | 0.84 |

## 2. Per-ABI Split Breakdown

### `box2d_x64_sysv`

| Metric | heuristic | llama:LFM3-1.7B |
| --- | ---: | ---: |
| Total / Aligned Functions | 113 / 113 | 113 / 113 |
| Clean Apply Rate (Schema + C Syntax) | 100.0% | 39.8% |
| Byte-Offset Precision | 96.6% | 94.9% |
| Byte-Offset Recall | 94.1% | 90.5% |
| Byte-Offset F1 | 95.3% | 92.6% |
| Field Kind Acc (All Fields) | 82.8% | 81.7% |
| Field Kind Acc (Ptr-Sized Only) | 59.8% | 55.9% |
| Pointer Precision | 95.1% | 92.5% |
| Pointer Recall | 19.5% | 18.5% |
| Pointer F1 | 32.4% | 30.8% |
| Vtable Slot (`+0x0`) Recall | 13.3% | 33.3% |
| Field C-Type Acc (All Matched) | 34.9% | 39.1% |
| Scalar C-Type Acc | 44.1% | 49.4% |
| Signature Return Acc | 81.4% | 82.3% |
| Signature Calling-Conv Acc | 100.0% | 100.0% |
| Signature `has_this` Acc | 83.2% | 47.8% |
| Signature Param-Type Acc | 11.6% | 11.9% |
| Signature Exact Acc | 0.0% | 0.9% |
| ECE (10-bin, Strict Fn Correct) | 0.8850 | 0.3014 |
| Brier Score (Strict) | 0.8850 | 0.2508 |
| ECE (10-bin, Soft Field Acc) | 0.3060 | 0.5424 |
| Abstention Rate (With Clues) | 100.0% | 100.0% |
| Abstention Rate (Clue-Free) | 100.0% | 95.8% |
| Stitched Struct Coverage | 86.8% | 13.4% |
| Stitched Global Structs Count | 306 | 61 |
| Throughput (fn/s) | 36.83 | 0.78 |

### `tinyxml2_x64_msvc`

| Metric | heuristic | llama:LFM3-1.7B |
| --- | ---: | ---: |
| Total / Aligned Functions | 87 / 87 | 87 / 87 |
| Clean Apply Rate (Schema + C Syntax) | 100.0% | 48.3% |
| Byte-Offset Precision | 89.3% | 80.1% |
| Byte-Offset Recall | 94.4% | 92.7% |
| Byte-Offset F1 | 91.8% | 86.0% |
| Field Kind Acc (All Fields) | 57.2% | 55.2% |
| Field Kind Acc (Ptr-Sized Only) | 48.6% | 44.4% |
| Pointer Precision | 100.0% | 100.0% |
| Pointer Recall | 6.2% | 5.6% |
| Pointer F1 | 11.6% | 10.5% |
| Vtable Slot (`+0x0`) Recall | 53.6% | 50.0% |
| Field C-Type Acc (All Matched) | 24.9% | 23.8% |
| Scalar C-Type Acc | 36.8% | 33.9% |
| Signature Return Acc | 59.8% | 57.5% |
| Signature Calling-Conv Acc | 100.0% | 34.5% |
| Signature `has_this` Acc | 95.4% | 24.1% |
| Signature Param-Type Acc | 8.6% | 13.5% |
| Signature Exact Acc | 0.0% | 0.0% |
| ECE (10-bin, Strict Fn Correct) | 1.0000 | 0.4234 |
| Brier Score (Strict) | 1.0000 | 0.3560 |
| ECE (10-bin, Soft Field Acc) | 0.5032 | 0.5687 |
| Abstention Rate (With Clues) | 100.0% | 94.4% |
| Abstention Rate (Clue-Free) | 100.0% | 93.8% |
| Stitched Struct Coverage | 93.9% | 40.8% |
| Stitched Global Structs Count | 135 | 63 |
| Throughput (fn/s) | 59.23 | 0.94 |
