"""RLCR calibration-aware & asymmetric outcome rewards for TRL GRPOTrainer."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import jsonschema

from data_factory.synthesize_sft import compute_field_observability
from eval.scorer import (
    _gt_field_by_offset,
    _gt_field_lookup,
    _validate_patch_c_syntax,
    is_field_structurally_correct,
    match_bases_to_gt,
    types_equivalent,
)
from serving.schema import (
    FunctionInput,
    StructField,
    TypePatchOutput,
    build_dynamic_json_schema,
    has_semantic_clues,
    parse_hex_offset,
    validate_patch,
)

WIDTH_ONLY_SCALARS = {
    "uint8_t",
    "u8",
    "byte",
    "uint16_t",
    "u16",
    "ushort",
    "uint32_t",
    "u32",
    "uint",
    "uint64_t",
    "u64",
    "ulong",
    "ulonglong",
}
GENERIC_NAME_RE = re.compile(r"^(unknown|autostruct_[0-9a-fx_]+)$", re.IGNORECASE)


@dataclass(frozen=True)
class RewardConfig:
    """Asymmetric GRPO outcome + RLCR Brier calibration hyperparameters."""

    r_correct: float = 1.0
    r_honest_abstain: float = 0.15
    r_conservative_abstain: float = 0.0
    r_wrong_specific: float = -1.5
    r_invalid_patch: float = -2.0
    brier_lambda: float = 0.5
    sig_weight: float = 0.0
    r_correct_ptr_vtbl: float | None = None


@dataclass
class PatchRewardBreakdown:
    """Detailed per-completion reward breakdown for logging and debugging."""

    total_reward: float
    outcome_reward: float
    brier_penalty: float
    valid: bool
    field_rewards: dict[str, float] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


def _is_generic_struct_name(name: str) -> bool:
    return bool(GENERIC_NAME_RE.match(name.strip()))


def _completion_to_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict) and "content" in last:
            return str(last["content"] or "")
    if isinstance(completion, dict) and "content" in completion:
        return str(completion["content"] or "")
    return str(completion or "")


def _clip_prob(p: float | None) -> float | None:
    if p is None:
        return None
    return min(1.0, max(0.0, float(p)))


def score_field_outcome(
    pred_field: StructField,
    gt_field: dict[str, Any],
    obs_flags: dict[str, bool],
    abi: str = "sysv",
    bitness: int = 64,
    config: RewardConfig | None = None,
) -> tuple[float, float, str]:
    """Score one predicted struct field with asymmetric abstention vs hallucination incentives.

    Returns `(reward, correctness_c_i, category)`.
    """
    cfg = config or RewardConfig()
    gt_kind = str(gt_field.get("kind") or "data")
    if gt_kind == "struct":
        gt_kind = "data"
    gt_ty = str(gt_field.get("ty") or "uint64_t")

    if is_field_structurally_correct(
        pred_field.kind,
        pred_field.ty,
        gt_kind,
        gt_ty,
        abi=abi,
        bitness=bitness,
        sz=gt_field.get("sz"),
    ):
        rew = (
            cfg.r_correct_ptr_vtbl
            if (cfg.r_correct_ptr_vtbl is not None and gt_kind in ("ptr", "vtbl"))
            else cfg.r_correct
        )
        return rew, 1.0, "correct"

    pred_ty_low = pred_field.ty.strip().lower()
    if (
        pred_field.kind == "data"
        and pred_field.ptr_to is None
        and pred_ty_low in WIDTH_ONLY_SCALARS
    ):
        is_unobservable = (gt_kind == "ptr" and not obs_flags.get("has_deref_chain", False)) or (
            gt_kind == "vtbl" and not obs_flags.get("has_vtable_call", False)
        )
        if is_unobservable:
            return cfg.r_honest_abstain, 1.0, "honest_abstain"
        return cfg.r_conservative_abstain, 0.0, "conservative_abstain"

    return cfg.r_wrong_specific, 0.0, "wrong_specific"


def compute_patch_reward(
    fn: FunctionInput,
    completion_text: str,
    gt_fn: dict[str, Any],
    gt_structs: dict[str, dict[str, Any]],
    abi: str | None = None,
    bitness: int | None = None,
    confidence: float | None = None,
    field_confidences: dict[str, float] | None = None,
    config: RewardConfig | None = None,
) -> PatchRewardBreakdown:
    """Compute RLCR total reward = outcome_reward - brier_lambda * mean((q_hat - c)^2)."""
    cfg = config or RewardConfig()
    eff_abi = abi or fn.abi
    eff_bitness = bitness or fn.bitness
    q_global = _clip_prob(confidence)

    def _invalid(errs: list[str]) -> PatchRewardBreakdown:
        brier = (cfg.brier_lambda * (q_global**2)) if q_global is not None else 0.0
        total = cfg.r_invalid_patch - brier
        return PatchRewardBreakdown(
            total_reward=round(total, 6),
            outcome_reward=round(cfg.r_invalid_patch, 6),
            brier_penalty=round(brier, 6),
            valid=False,
            counts={"invalid_patch": 1},
            errors=errs,
        )

    raw_text = _completion_to_text(completion_text).strip()
    try:
        parsed = json.loads(raw_text)
        schema = build_dynamic_json_schema(fn, lock_clue_free_names=False)
        jsonschema.validate(instance=parsed, schema=schema)
        patch = TypePatchOutput.model_validate(parsed)
    except Exception as exc:
        return _invalid([f"JSON/schema validation error: {exc}"])

    val_errs = validate_patch(fn, patch) + _validate_patch_c_syntax(patch)
    if val_errs:
        return _invalid(val_errs)

    counts: dict[str, int] = {
        "correct": 0,
        "honest_abstain": 0,
        "conservative_abstain": 0,
        "wrong_specific": 0,
        "name_hallucination": 0,
    }
    field_rewards: dict[str, float] = {}
    brier_terms: list[float] = []

    clue_bearing = has_semantic_clues(fn)
    name_hallucinations = 0
    if not clue_bearing:
        if patch.names:
            name_hallucinations += len(patch.names)
        for sp in patch.structs:
            if not _is_generic_struct_name(sp.name):
                name_hallucinations += 1
        counts["name_hallucination"] = name_hallucinations

    obs_map = compute_field_observability(fn)
    base_matches = match_bases_to_gt(fn, gt_fn, gt_structs)
    pred_by_base = {sp.base: sp for sp in patch.structs}

    outcome_items: list[float] = []
    for base_id, (_, gt_st) in base_matches.items():
        obs_accs = [a for a in fn.accesses if a.base == base_id]
        exact_lookup = _gt_field_lookup(gt_st)
        by_off_lookup = _gt_field_by_offset(gt_st)

        gt_expected: dict[tuple[int, int], dict[str, Any]] = {}
        for acc in obs_accs:
            key = (acc.offset, acc.size)
            if key in exact_lookup:
                gt_expected[key] = exact_lookup[key]
            elif acc.offset in by_off_lookup:
                gt_expected[key] = by_off_lookup[acc.offset][0]

        sp = pred_by_base.get(base_id)
        pred_by_key: dict[tuple[int, int], StructField] = {}
        if sp is not None:
            for fld in sp.fields:
                off_i = parse_hex_offset(fld.off)
                if off_i is not None:
                    pred_by_key[(off_i, fld.sz)] = fld

        for key, gt_fld in sorted(gt_expected.items()):
            obs_flags = obs_map.get(
                (base_id, key[0]),
                {
                    "has_deref_chain": False,
                    "has_vtable_call": False,
                    "has_float_op": False,
                    "has_string_or_api_clue": clue_bearing,
                },
            )
            fkey = f"{base_id}:0x{key[0]:x}"
            pf = pred_by_key.get(key)
            if pf is None:
                rew = cfg.r_wrong_specific
                c_i = 0.0
                cat = "wrong_specific"
            else:
                rew, c_i, cat = score_field_outcome(
                    pred_field=pf,
                    gt_field=gt_fld,
                    obs_flags=obs_flags,
                    abi=eff_abi,
                    bitness=eff_bitness,
                    config=cfg,
                )
            counts[cat] = counts.get(cat, 0) + 1
            field_rewards[fkey] = rew
            outcome_items.append(rew)

            q_f = (
                _clip_prob(field_confidences[fkey])
                if field_confidences and fkey in field_confidences
                else q_global
            )
            if q_f is not None:
                brier_terms.append((q_f - c_i) ** 2)

    ret_ok = types_equivalent(
        patch.sig.ret, str(gt_fn.get("ret") or "void"), abi=eff_abi, bitness=eff_bitness
    )
    cc_ok = patch.sig.cc == str(gt_fn.get("cc") or patch.sig.cc)
    this_ok = patch.sig.has_this == bool(gt_fn.get("has_this", False))
    sig_ok = ret_ok and cc_ok and this_ok

    # Zero-matched-field functions score signature exactness (return type + has_this + cc).
    sig_bonus = 0.0
    if not outcome_items:
        c_sig = 1.0 if sig_ok else 0.0
        outcome_items.append(cfg.r_correct if sig_ok else cfg.r_wrong_specific)
        if q_global is not None:
            brier_terms.append((q_global - c_sig) ** 2)
    elif cfg.sig_weight > 0.0:
        sig_frac = (int(ret_ok) + int(cc_ok) + int(this_ok)) / 3.0
        sig_bonus = cfg.sig_weight * (2.0 * sig_frac - 1.0)

    for _ in range(name_hallucinations):
        outcome_items.append(cfg.r_wrong_specific)
        if q_global is not None:
            brier_terms.append(q_global**2)

    outcome_reward = (sum(outcome_items) / len(outcome_items)) + sig_bonus
    brier_penalty = (
        cfg.brier_lambda * (sum(brier_terms) / len(brier_terms)) if brier_terms else 0.0
    )
    total_reward = outcome_reward - brier_penalty
    return PatchRewardBreakdown(
        total_reward=round(total_reward, 6),
        outcome_reward=round(outcome_reward, 6),
        brier_penalty=round(brier_penalty, 6),
        valid=True,
        field_rewards=field_rewards,
        counts=counts,
    )


def make_typepatch_grpo_reward_fn(
    config: RewardConfig | None = None,
) -> Callable[..., list[float]]:
    """Create a TRL GRPOTrainer-compatible reward function over batch completions."""
    cfg = config or RewardConfig()

    def _reward_fn(
        prompts: list[Any],
        completions: list[Any],
        **kwargs: Any,
    ) -> list[float]:
        del prompts
        fn_inputs = kwargs.get("fn_input") or kwargs.get("fn_inputs")
        gt_fns = kwargs.get("gt_fn") or kwargs.get("gt_fns")
        gt_structs_list = kwargs.get("gt_structs")
        abis = kwargs.get("abi")
        bitnesses = kwargs.get("bitness")
        confidences = kwargs.get("confidence") or kwargs.get("confidences")
        field_confs_list = kwargs.get("field_confidences")

        if fn_inputs is None or gt_fns is None or gt_structs_list is None:
            raise ValueError(
                "GRPO reward_fn requires dataset columns: fn_input, gt_fn, gt_structs"
            )

        rewards: list[float] = []
        for idx, comp in enumerate(completions):
            raw_fn = fn_inputs[idx]
            fn = (
                raw_fn
                if isinstance(raw_fn, FunctionInput)
                else FunctionInput.model_validate(
                    json.loads(raw_fn) if isinstance(raw_fn, str) else raw_fn
                )
            )
            raw_gt_fn = gt_fns[idx]
            gt_fn = json.loads(raw_gt_fn) if isinstance(raw_gt_fn, str) else raw_gt_fn
            raw_gt_st = gt_structs_list[idx]
            gt_structs = json.loads(raw_gt_st) if isinstance(raw_gt_st, str) else raw_gt_st

            abi_i = str(abis[idx]) if abis is not None else fn.abi
            bit_i = int(bitnesses[idx]) if bitnesses is not None else fn.bitness
            conf_i = (
                float(confidences[idx]) if (confidences and confidences[idx] is not None) else None
            )
            fconfs_i = field_confs_list[idx] if field_confs_list is not None else None

            bd = compute_patch_reward(
                fn=fn,
                completion_text=_completion_to_text(comp),
                gt_fn=gt_fn,
                gt_structs=gt_structs,
                abi=abi_i,
                bitness=bit_i,
                confidence=conf_i,
                field_confidences=fconfs_i,
                config=cfg,
            )
            rewards.append(bd.total_reward)
        return rewards

    return _reward_fn
