"""Unit tests for pure-Python RLCR/GRPO trainer helpers."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from train.grpo_rewards import RewardConfig
from train.rlcr_grpo_lfm3 import (
    compute_grpo_advantages,
    load_jsonl_records,
    selection_objective,
    strip_think_prefix,
    summarize_val_records,
)


def test_grpo_advantages_normalization_and_flat_group() -> None:
    advs = compute_grpo_advantages([1.0, -1.0, 0.5, -0.5, 0.2, 0.2, 0.2, 0.2], group_size=4)
    assert len(advs) == 8
    assert advs[0] > advs[2] > 0 > advs[3] > advs[1]
    assert advs[4:] == [0.0, 0.0, 0.0, 0.0]


def test_strip_think_prefix_and_load_jsonl_gz(tmp_path: Path) -> None:
    assert strip_think_prefix("<think>abc</think>\n{\"a\":1}") == '{"a":1}'
    p = tmp_path / "sample.jsonl.gz"
    with gzip.open(p, "wt", encoding="utf-8") as f:
        f.write(json.dumps({"k": 1}) + "\n")
    assert load_jsonl_records(p) == [{"k": 1}]


def test_summarize_val_records_and_selection_objective() -> None:
    rec = {
        "abi": "sysv",
        "bitness": 64,
        "fn_input": {
            "addr": "0x1000",
            "name": "FUN_1000",
            "arch": "x86_64",
            "abi": "sysv",
            "bitness": 64,
            "code": "void FUN_1000(long *p) { long v = *(long *)(*p); }",
            "params": ["p1"],
            "locals": [],
            "accesses": [
                {"base": "p1", "offset": 0, "size": 8, "mode": "R", "raw_type": "ptr"}
            ],
            "flags": [],
        },
        "gt_fn": {
            "ret": "void",
            "cc": "sysv",
            "has_this": False,
            "params": [{"index": 0, "name": "s", "points_to_struct": "Node", "reg_class": "int"}],
        },
        "gt_structs": {
            "Node": {
                "name": "Node",
                "flat_fields": [{"off": "0x0", "offset": 0, "sz": 8, "kind": "ptr", "ty": "Node*"}],
            }
        },
    }
    good_json = json.dumps(
        {
            "sig": {
                "ret": "void",
                "cc": "sysv",
                "has_this": False,
                "params": [{"id": "p1", "ty": "AutoStruct_0*"}],
            },
            "locals": [],
            "structs": [
                {
                    "base": "p1",
                    "name": "AutoStruct_0",
                    "fields": [
                        {
                            "off": "0x0",
                            "sz": 8,
                            "kind": "ptr",
                            "ty": "void*",
                            "ptr_to": None,
                            "arr": 1,
                        }
                    ],
                }
            ],
            "names": [],
        }
    )
    summary = summarize_val_records([rec], [good_json], [0.95], RewardConfig(sig_weight=0.25))
    assert summary["clean_apply"] == 1.0
    assert summary["ptr_precision"] == 1.0
    assert summary["ptr_recall"] == 1.0
    assert summary["field_struct_acc"] == 1.0
    passes, score = selection_objective(summary)
    assert passes is True and score > 0.5
