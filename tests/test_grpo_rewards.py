"""Unit tests for RLCR Brier calibration & asymmetric GRPO rewards."""

from __future__ import annotations

import json

from serving.schema import AccessEntry, FunctionInput, GraphContext
from train.grpo_rewards import (
    RewardConfig,
    compute_patch_reward,
    make_typepatch_grpo_reward_fn,
)


def _fixture() -> tuple[FunctionInput, dict, dict]:
    fn = FunctionInput(
        addr="0x104000",
        name="FUN_00104000",
        arch="x64",
        abi="sysv",
        bitness=64,
        code=(
            "void FUN_00104000(u64 p0) {\n"
            "  u64 v0;\n"
            "  *(u64 *)(p0 + 0x0) = 0;\n"
            "  v0 = *(u64 *)(p0 + 0x8);\n"
            "  *(u32 *)(v0 + 0x4) = 1;\n"
            "}"
        ),
        params=["p0"],
        locals=["v0"],
        accesses=[
            AccessEntry(base="p0", offset=0x0, size=8, raw_type="u64", mode="W"),
            AccessEntry(base="p0", offset=0x8, size=8, raw_type="u64", mode="R"),
            AccessEntry(base="v0", offset=0x4, size=4, raw_type="u32", mode="W"),
        ],
        graph=GraphContext(),
    )
    gt_structs = {
        "Parent": {
            "name": "Parent",
            "size": 24,
            "fields": [],
            "flat_fields": [
                {
                    "off": "0x0",
                    "offset": 0,
                    "sz": 8,
                    "kind": "ptr",
                    "ty": "Hidden*",
                    "ptr_to": "Hidden",
                    "arr": 1,
                },
                {
                    "off": "0x8",
                    "offset": 8,
                    "sz": 8,
                    "kind": "ptr",
                    "ty": "Child*",
                    "ptr_to": "Child",
                    "arr": 1,
                },
            ],
        },
        "Child": {
            "name": "Child",
            "size": 16,
            "fields": [],
            "flat_fields": [
                {
                    "off": "0x4",
                    "offset": 4,
                    "sz": 4,
                    "kind": "data",
                    "ty": "uint32_t",
                    "ptr_to": None,
                    "arr": 1,
                }
            ],
        },
    }
    gt_fn = {
        "rva": "0x4000",
        "demangled_name": "Parent::update()",
        "ret": "void",
        "cc": "__sysv",
        "has_this": True,
        "params": [
            {
                "index": 0,
                "name": "this",
                "ty": "Parent*",
                "size": 8,
                "reg_class": "int",
                "is_ptr": True,
                "is_this": True,
                "points_to_struct": "Parent",
            }
        ],
    }
    return fn, gt_fn, gt_structs


def test_asymmetric_outcome_reward_ordering() -> None:
    fn, gt_fn, gt_structs = _fixture()
    cfg = RewardConfig()

    def _make_json(
        off0_kind: str,
        off0_ty: str,
        off0_ptr: str | None,
        off8_kind: str,
        off8_ty: str,
        off8_ptr: str | None,
        p0_name: str = "AutoStruct_104000_0",
        names: list[dict[str, str]] | None = None,
    ) -> str:
        return json.dumps(
            {
                "sig": {
                    "ret": "void",
                    "cc": "__sysv",
                    "has_this": True,
                    "params": [{"id": "p0", "ty": f"{p0_name}*"}],
                },
                "locals": [{"id": "v0", "ty": "Child*"}],
                "structs": [
                    {
                        "base": "p0",
                        "name": p0_name,
                        "fields": [
                            {
                                "off": "0x0",
                                "sz": 8,
                                "kind": off0_kind,
                                "ty": off0_ty,
                                "ptr_to": off0_ptr,
                                "arr": 1,
                            },
                            {
                                "off": "0x8",
                                "sz": 8,
                                "kind": off8_kind,
                                "ty": off8_ty,
                                "ptr_to": off8_ptr,
                                "arr": 1,
                            },
                        ],
                    },
                    {
                        "base": "v0",
                        "name": "AutoStruct_104000_1",
                        "fields": [
                            {
                                "off": "0x4",
                                "sz": 4,
                                "kind": "data",
                                "ty": "uint32_t",
                                "ptr_to": None,
                                "arr": 1,
                            }
                        ],
                    },
                ],
                "names": names or [],
            }
        )

    # 1. Invalid JSON / C syntax -> -2.0
    bd_invalid = compute_patch_reward(fn, "{broken json", gt_fn, gt_structs, config=cfg)
    assert bd_invalid.valid is False
    assert bd_invalid.outcome_reward == -2.0
    assert bd_invalid.total_reward == -2.0

    # 2. Honest abstention (+0.15) on unobservable +0x0 + exact (+1.0) on +0x8 -> mean = +0.575
    bd_honest = compute_patch_reward(
        fn,
        _make_json("data", "uint64_t", None, "ptr", "Child*", "Child"),
        gt_fn,
        gt_structs,
        config=cfg,
    )
    assert bd_honest.valid is True
    assert bd_honest.field_rewards["p0:0x0"] == 0.15
    assert bd_honest.field_rewards["p0:0x8"] == 1.0
    assert abs(bd_honest.outcome_reward - 0.575) < 1e-6

    # 3. Conservative abstention (0.0) on observable +0x8 -> strictly below honest/exact
    bd_conserv = compute_patch_reward(
        fn,
        _make_json("data", "uint64_t", None, "data", "uint64_t", None),
        gt_fn,
        gt_structs,
        config=cfg,
    )
    assert bd_conserv.field_rewards["p0:0x0"] == 0.15
    assert bd_conserv.field_rewards["p0:0x8"] == 0.0

    # 4. Wrong specific guess (-1.5) beats only invalid patch (-2.0)
    bd_wrong = compute_patch_reward(
        fn,
        _make_json("ptr", "Bogus*", "Bogus", "data", "double", None),
        gt_fn,
        gt_structs,
        config=cfg,
    )
    assert bd_wrong.field_rewards["p0:0x0"] == -1.5
    assert bd_wrong.field_rewards["p0:0x8"] == -1.5
    assert 1.0 > 0.15 > 0.0 > -1.5 > -2.0
    assert (
        bd_honest.total_reward
        > bd_conserv.total_reward
        > bd_wrong.total_reward
        > bd_invalid.total_reward
    )

    # 5. Hallucinated semantic name on clue-free function incurs -1.5 penalty
    bd_halluc_name = compute_patch_reward(
        fn,
        _make_json(
            "data",
            "uint64_t",
            None,
            "ptr",
            "Child*",
            "Child",
            p0_name="InventedPlayer",
            names=[{"id": "fn", "name": "invented_tick"}],
        ),
        gt_fn,
        gt_structs,
        config=cfg,
    )
    assert bd_halluc_name.counts["name_hallucination"] == 2
    assert bd_halluc_name.total_reward < bd_honest.total_reward


def test_rlcr_brier_calibration_penalty_and_grpo_batch_interface() -> None:
    fn, gt_fn, gt_structs = _fixture()
    cfg = RewardConfig(brier_lambda=0.5)

    good_obj = {
        "sig": {
            "ret": "void",
            "cc": "__sysv",
            "has_this": True,
            "params": [{"id": "p0", "ty": "AutoStruct_104000_0*"}],
        },
        "locals": [{"id": "v0", "ty": "AutoStruct_104000_1*"}],
        "structs": [
            {
                "base": "p0",
                "name": "AutoStruct_104000_0",
                "fields": [
                    {
                        "off": "0x0",
                        "sz": 8,
                        "kind": "data",
                        "ty": "uint64_t",
                        "ptr_to": None,
                        "arr": 1,
                    },
                    {
                        "off": "0x8",
                        "sz": 8,
                        "kind": "ptr",
                        "ty": "Child*",
                        "ptr_to": "Child",
                        "arr": 1,
                    },
                ],
            },
            {
                "base": "v0",
                "name": "AutoStruct_104000_1",
                "fields": [
                    {
                        "off": "0x4",
                        "sz": 4,
                        "kind": "data",
                        "ty": "uint32_t",
                        "ptr_to": None,
                        "arr": 1,
                    }
                ],
            },
        ],
        "names": [],
    }
    good_json = json.dumps(good_obj)
    wrong_obj = json.loads(good_json)
    wrong_obj["structs"][0]["fields"][1]["kind"] = "data"
    wrong_obj["structs"][0]["fields"][1]["ty"] = "double"
    wrong_obj["structs"][0]["fields"][1]["ptr_to"] = None
    wrong_json = json.dumps(wrong_obj)
    bd_overconf = compute_patch_reward(
        fn,
        wrong_json,
        gt_fn,
        gt_structs,
        field_confidences={"p0:0x0": 0.95, "p0:0x8": 0.95},
        config=cfg,
    )
    bd_calibrated = compute_patch_reward(
        fn,
        wrong_json,
        gt_fn,
        gt_structs,
        field_confidences={"p0:0x0": 0.9, "p0:0x8": 0.1},
        config=cfg,
    )
    assert bd_overconf.brier_penalty > bd_calibrated.brier_penalty
    assert bd_calibrated.total_reward > bd_overconf.total_reward

    reward_fn = make_typepatch_grpo_reward_fn(cfg)
    rewards = reward_fn(
        prompts=["p1", "p2"],
        completions=[good_json, [{"role": "assistant", "content": "{invalid"}]],
        fn_input=[fn, fn.model_dump(mode="json", by_alias=True)],
        gt_fn=[gt_fn, json.dumps(gt_fn)],
        gt_structs=[gt_structs, json.dumps(gt_structs)],
        confidence=[0.9, 0.8],
    )
    assert len(rewards) == 2
    assert rewards[0] > 0.5
    assert rewards[1] < -2.0  # -2.0 invalid - 0.5 * 0.8^2 = -2.32


def test_structural_grading_accepts_anonymous_ptrs_and_stripped_enums() -> None:
    from eval.scorer import is_field_structurally_correct

    assert is_field_structurally_correct("ptr", "void*", "ptr", "Child*") is True
    assert is_field_structurally_correct("ptr", "AutoStruct_104000_1*", "ptr", "Child*") is True
    assert is_field_structurally_correct("ptr", "char*", "ptr", "uint8_t*") is True
    assert is_field_structurally_correct("ptr", "Bogus*", "ptr", "Child*") is False
    assert is_field_structurally_correct("ptr", "float*", "ptr", "Child*") is False
    assert is_field_structurally_correct("data", "int32_t", "data", "pugi::xml_encoding", sz=4)
    assert not is_field_structurally_correct("data", "uint32_t", "data", "float", sz=4)
    assert not is_field_structurally_correct("data", "uint64_t", "data", "b2Vec2", sz=8)

    fn, gt_fn, gt_structs = _fixture()
    cfg = RewardConfig(sig_weight=0.25)
    bd_anon = compute_patch_reward(
        fn,
        json.dumps(
            {
                "sig": {
                    "ret": "void",
                    "cc": "__sysv",
                    "has_this": True,
                    "params": [{"id": "p0", "ty": "AutoStruct_104000_0*"}],
                },
                "locals": [{"id": "v0", "ty": "void*"}],
                "structs": [
                    {
                        "base": "p0",
                        "name": "AutoStruct_104000_0",
                        "fields": [
                            {
                                "off": "0x0",
                                "sz": 8,
                                "kind": "data",
                                "ty": "uint64_t",
                                "ptr_to": None,
                                "arr": 1,
                            },
                            {
                                "off": "0x8",
                                "sz": 8,
                                "kind": "ptr",
                                "ty": "void*",
                                "ptr_to": None,
                                "arr": 1,
                            },
                        ],
                    },
                    {
                        "base": "v0",
                        "name": "AutoStruct_104000_1",
                        "fields": [
                            {
                                "off": "0x4",
                                "sz": 4,
                                "kind": "data",
                                "ty": "uint32_t",
                                "ptr_to": None,
                                "arr": 1,
                            }
                        ],
                    },
                ],
                "names": [],
            }
        ),
        gt_fn,
        gt_structs,
        config=cfg,
    )
    assert bd_anon.field_rewards["p0:0x8"] == 1.0
    assert bd_anon.total_reward > 0.6
