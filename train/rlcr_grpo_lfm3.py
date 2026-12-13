"""Stage A corrective SFT + Stage B RLCR/GRPO post-training for LFM3-1.7B (Colab GPU VM)."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import re
import subprocess
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _ensure_pkg_imports() -> None:
    missing: list[str] = []
    for mod, pkg_spec in (
        ("llguidance", "llguidance>=1.0"),
        ("jsonschema", "jsonschema>=4.20"),
        ("pydantic", "pydantic>=2.6"),
        ("requests", "requests>=2.31"),
    ):
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg_spec)
    if missing:
        subprocess.run(["python3", "-m", "pip", "install", "-q", *missing], check=True)


_ensure_pkg_imports()

from eval.scorer import (  # noqa: E402
    _gt_field_by_offset,
    _gt_field_lookup,
    is_field_structurally_correct,
    match_bases_to_gt,
    types_equivalent,
)
from serving.schema import (  # noqa: E402
    FunctionInput,
    StructField,
    TypePatchOutput,
    format_function_prompt,
    parse_hex_offset,
)
from train.grpo_rewards import RewardConfig, compute_patch_reward  # noqa: E402

THINK_BLOCK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)


def load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    """Load JSONL or .jsonl.gz records cleanly."""
    opener = gzip.open if path.suffix == ".gz" else open
    records: list[dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def strip_think_prefix(text: str) -> str:
    """Remove optional leading <think>...</think> wrapper if present."""
    return THINK_BLOCK_RE.sub("", text).strip()


def build_chat_prompt_text(tokenizer: Any, prompt: str, prompts_cfg: dict[str, Any]) -> str:
    """Format canonical 0-shot or 1-shot TypePatch chat prompt for LFM3."""
    msgs: list[dict[str, str]] = [{"role": "system", "content": prompts_cfg["SYSTEM_PROMPT"]}]
    one_u = prompts_cfg.get("ONE_SHOT_USER")
    one_a = prompts_cfg.get("ONE_SHOT_ASSISTANT")
    if one_u and one_a:
        msgs.append({"role": "user", "content": str(one_u)})
        msgs.append({"role": "assistant", "content": str(one_a)})
    msgs.append({"role": "user", "content": prompt})
    try:
        return str(
            tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        )
    except TypeError:
        return str(
            tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        )


def compute_grpo_advantages(
    rewards: list[float],
    group_size: int,
    *,
    eps: float = 1e-4,
    clip: float = 5.0,
) -> list[float]:
    """Normalize rewards within each prompt group of size G; zero near-constant groups."""
    if len(rewards) % group_size != 0:
        raise ValueError(f"Expected multiple of group_size={group_size}, got {len(rewards)}")
    advantages: list[float] = []
    for start in range(0, len(rewards), group_size):
        grp = rewards[start : start + group_size]
        mean_r = sum(grp) / len(grp)
        var_r = sum((r - mean_r) ** 2 for r in grp) / len(grp)
        std_r = math.sqrt(var_r)
        if std_r < eps:
            advantages.extend([0.0] * len(grp))
        else:
            for r in grp:
                adv = (r - mean_r) / (std_r + eps)
                advantages.append(max(-clip, min(clip, adv)))
    return advantages


def summarize_val_records(
    records: list[dict[str, Any]],
    completions: list[str],
    confidences: list[float],
    reward_cfg: RewardConfig,
) -> dict[str, Any]:
    """Compute exact structural, pointer/vtable, signature, and Brier metrics on rl_val."""
    n = len(records)
    clean_ok = 0
    cc_ok_cnt = 0
    ret_ok_cnt = 0
    this_ok_cnt = 0

    ptr_tp = 0
    ptr_fp = 0
    ptr_fn = 0
    vtbl_tp = 0
    vtbl_tot = 0
    field_ok = 0
    field_tot = 0
    reward_sum = 0.0
    brier_terms: list[float] = []

    for rec, raw_text, conf in zip(records, completions, confidences, strict=True):
        fn = FunctionInput(**rec["fn_input"])
        gt_fn = rec["gt_fn"]
        gt_structs = rec["gt_structs"]
        abi = str(rec.get("abi") or fn.abi)
        bitness = int(rec.get("bitness") or fn.bitness)
        cleaned = strip_think_prefix(raw_text)

        bd = compute_patch_reward(
            fn,
            cleaned,
            gt_fn,
            gt_structs,
            abi=abi,
            bitness=bitness,
            confidence=conf,
            config=reward_cfg,
        )
        reward_sum += bd.total_reward
        if not bd.valid:
            continue
        clean_ok += 1

        patch = TypePatchOutput.model_validate_json(cleaned)
        if patch.sig.cc == str(gt_fn.get("cc") or patch.sig.cc):
            cc_ok_cnt += 1
        if types_equivalent(
            patch.sig.ret, str(gt_fn.get("ret") or "void"), abi=abi, bitness=bitness
        ):
            ret_ok_cnt += 1
        if patch.sig.has_this == bool(gt_fn.get("has_this", False)):
            this_ok_cnt += 1

        matches = match_bases_to_gt(fn, gt_fn, gt_structs)
        pred_by_base = {sp.base: sp for sp in patch.structs}
        for base_id, (_, gt_st) in matches.items():
            exact_lk = _gt_field_lookup(gt_st)
            by_off_lk = _gt_field_by_offset(gt_st)
            seen_keys: set[tuple[int, int]] = set()
            expected: dict[tuple[int, int], dict[str, Any]] = {}
            for acc in fn.accesses:
                if acc.base != base_id:
                    continue
                k = (acc.offset, acc.size)
                if k in seen_keys:
                    continue
                seen_keys.add(k)
                if k in exact_lk:
                    expected[k] = exact_lk[k]
                elif acc.offset in by_off_lk:
                    expected[k] = by_off_lk[acc.offset][0]

            sp = pred_by_base.get(base_id)
            pred_map: dict[tuple[int, int], StructField] = {}
            if sp is not None:
                for fld in sp.fields:
                    off_i = parse_hex_offset(fld.off)
                    if off_i is not None:
                        pred_map[(off_i, fld.sz)] = fld

            for key, gt_fld in expected.items():
                gt_kind = str(gt_fld.get("kind") or "data")
                if gt_kind == "struct":
                    gt_kind = "data"
                gt_ty = str(gt_fld.get("ty") or "uint64_t")
                pf = pred_map.get(key)
                pred_kind = pf.kind if pf is not None else "data"
                pred_ty = pf.ty if pf is not None else "uint64_t"

                is_ok = (
                    pf is not None
                    and is_field_structurally_correct(
                        pred_kind,
                        pred_ty,
                        gt_kind,
                        gt_ty,
                        abi=abi,
                        bitness=bitness,
                        sz=gt_fld.get("sz"),
                    )
                )
                field_tot += 1
                if is_ok:
                    field_ok += 1
                brier_terms.append((conf - (1.0 if is_ok else 0.0)) ** 2)

                gt_is_ptr = gt_kind in ("ptr", "vtbl")
                pred_is_ptr = pred_kind in ("ptr", "vtbl")
                if pred_is_ptr and gt_is_ptr:
                    ptr_tp += 1
                elif pred_is_ptr and not gt_is_ptr:
                    ptr_fp += 1
                elif not pred_is_ptr and gt_is_ptr:
                    ptr_fn += 1

                if gt_kind == "vtbl":
                    vtbl_tot += 1
                    if pred_kind == "vtbl":
                        vtbl_tp += 1

    ptr_prec = ptr_tp / max(1, ptr_tp + ptr_fp)
    ptr_rec = ptr_tp / max(1, ptr_tp + ptr_fn)
    ptr_f1 = (2.0 * ptr_prec * ptr_rec) / max(1e-9, ptr_prec + ptr_rec)
    vtbl_rec = vtbl_tp / max(1, vtbl_tot)
    clean_rate = clean_ok / max(1, n)
    field_acc = field_ok / max(1, field_tot)
    cc_acc = cc_ok_cnt / max(1, clean_ok)
    brier_mse = sum(brier_terms) / max(1, len(brier_terms))

    return {
        "n": n,
        "clean_ok": clean_ok,
        "clean_apply": round(clean_rate, 4),
        "ptr_tp": ptr_tp,
        "ptr_fp": ptr_fp,
        "ptr_fn": ptr_fn,
        "ptr_precision": round(ptr_prec, 4),
        "ptr_recall": round(ptr_rec, 4),
        "ptr_f1": round(ptr_f1, 4),
        "vtbl_tp": vtbl_tp,
        "vtbl_total": vtbl_tot,
        "vtbl_recall": round(vtbl_rec, 4),
        "field_struct_acc": round(field_acc, 4),
        "cc_acc": round(cc_acc, 4),
        "ret_acc": round(ret_ok_cnt / max(1, clean_ok), 4),
        "has_this_acc": round(this_ok_cnt / max(1, clean_ok), 4),
        "brier_mse": round(brier_mse, 4),
        "mean_reward": round(reward_sum / max(1, n), 4),
    }


def selection_objective(metrics: dict[str, Any]) -> tuple[bool, float]:
    """Score validation metrics; prioritize clean apply >= 98.5% and ptr_precision >= 85%."""
    passes = metrics["clean_apply"] >= 0.985 and metrics["ptr_precision"] >= 0.85
    score = (
        0.45 * metrics["ptr_f1"]
        + 0.30 * metrics["vtbl_recall"]
        + 0.15 * metrics["field_struct_acc"]
        + 0.10 * (1.0 - min(1.0, metrics["brier_mse"]))
    )
    return passes, round(score, 6)


def _run_cmd(cmd: list[str], cwd: str | None = None) -> None:
    print(f"[rlcr_grpo] $ {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=cwd)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed (exit={res.returncode}): {' '.join(cmd)}")


def _extract_completion_token_logprobs(
    model: Any,
    sequences: Any,
    attention_mask: Any,
    comp_mask: Any,
) -> tuple[Any, Any]:
    """Compute per-sequence summed/mean logprob and token mask over completion tokens cleanly."""
    import torch
    import torch.nn.functional as F

    if hasattr(model, "model") and hasattr(model, "lm_head"):
        out = model.model(input_ids=sequences, attention_mask=attention_mask, use_cache=False)
        hidden = out[0]
        shift_hidden = hidden[:, :-1, :]
        shift_targets = sequences[:, 1:]
        shift_mask = comp_mask[:, 1:] > 0
        if not shift_mask.any():
            zero = model.lm_head(shift_hidden[:, :1, :]).sum() * 0.0
            b = sequences.shape[0]
            return zero.expand(b, 1), torch.zeros(b, 1, dtype=torch.bool, device=sequences.device)
        sel_hidden = shift_hidden[shift_mask]
        sel_targets = shift_targets[shift_mask]
        logits = model.lm_head(sel_hidden)
        flat_lp = -F.cross_entropy(logits.float(), sel_targets, reduction="none")
        token_lp = torch.zeros(
            shift_targets.shape, dtype=torch.float32, device=sequences.device
        )
        token_lp[shift_mask] = flat_lp
        return token_lp, shift_mask

    logits = model(input_ids=sequences, attention_mask=attention_mask, use_cache=False).logits
    shift_logits = logits[:, :-1, :]
    shift_targets = sequences[:, 1:]
    shift_mask = comp_mask[:, 1:] > 0
    flat_lp = -F.cross_entropy(
        shift_logits[shift_mask].float(), shift_targets[shift_mask], reduction="none"
    )
    token_lp = torch.zeros(shift_targets.shape, dtype=torch.float32, device=sequences.device)
    token_lp[shift_mask] = flat_lp
    return token_lp, shift_mask


def _decode_completions(
    tokenizer: Any,
    gen_seqs: Any,
    prompt_width: int,
) -> tuple[list[str], list[list[int]]]:
    """Trim generated completion token IDs at first EOS and decode strings."""
    eos_id = tokenizer.eos_token_id
    texts: list[str] = []
    comp_id_lists: list[list[int]] = []
    for row in gen_seqs:
        comp = row[prompt_width:].tolist()
        if eos_id is not None and eos_id in comp:
            cut = comp.index(eos_id) + 1
            comp = comp[:cut]
        comp_id_lists.append(comp)
        texts.append(strip_think_prefix(tokenizer.decode(comp, skip_special_tokens=True)))
    return texts, comp_id_lists


def _build_left_padded_sequences(
    prompt_ids_list: list[list[int]],
    comp_ids_list: list[list[int]],
    pad_id: int,
    device: Any,
) -> tuple[Any, Any, Any]:
    """Assemble full [prompt + comp] tensors with completion mask for forward passes."""
    import torch

    max_len = max(len(p) + len(c) for p, c in zip(prompt_ids_list, comp_ids_list, strict=True))
    seqs: list[list[int]] = []
    attns: list[list[int]] = []
    cmasks: list[list[int]] = []
    for p_ids, c_ids in zip(prompt_ids_list, comp_ids_list, strict=True):
        tot = len(p_ids) + len(c_ids)
        right_pad = max_len - tot
        seqs.append(p_ids + c_ids + [pad_id] * right_pad)
        attns.append([1] * tot + [0] * right_pad)
        cmasks.append([0] * len(p_ids) + [1] * len(c_ids) + [0] * right_pad)
    return (
        torch.tensor(seqs, dtype=torch.long, device=device),
        torch.tensor(attns, dtype=torch.long, device=device),
        torch.tensor(cmasks, dtype=torch.long, device=device),
    )


def _generate_batch(
    model: Any,
    tokenizer: Any,
    prompt_texts: list[str],
    *,
    num_return_sequences: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    device: Any,
) -> tuple[list[str], list[list[int]], list[list[int]]]:
    """Tokenize left-padded prompts, generate completions, return decoded texts and IDs."""
    import torch

    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)
    raw_prompt_ids = [tokenizer.encode(t, add_special_tokens=False) for t in prompt_texts]

    max_p = max(len(x) for x in raw_prompt_ids)
    padded_ids: list[list[int]] = []
    padded_mask: list[list[int]] = []
    expanded_raw_prompts: list[list[int]] = []
    for pids in raw_prompt_ids:
        lp = max_p - len(pids)
        p_row = [pad_id] * lp + pids
        m_row = [0] * lp + [1] * len(pids)
        for _ in range(num_return_sequences):
            padded_ids.append(p_row)
            padded_mask.append(m_row)
            expanded_raw_prompts.append(pids)

    inp = torch.tensor(padded_ids, dtype=torch.long, device=device)
    attn = torch.tensor(padded_mask, dtype=torch.long, device=device)
    gen_kwargs: dict[str, Any] = {
        "input_ids": inp,
        "attention_mask": attn,
        "max_new_tokens": max_new_tokens,
        "pad_token_id": pad_id,
        "eos_token_id": eos_id,
        "use_cache": True,
        "do_sample": do_sample,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    prev_cache = getattr(getattr(model, "config", None), "use_cache", False)
    try:
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        if hasattr(model, "config"):
            model.config.use_cache = True
        with torch.no_grad():
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out_seqs = model.generate(**gen_kwargs)
            else:
                out_seqs = model.generate(**gen_kwargs)
    finally:
        if hasattr(model, "config"):
            model.config.use_cache = prev_cache
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

    texts, comp_lists = _decode_completions(tokenizer, out_seqs, max_p)
    return texts, expanded_raw_prompts, comp_lists


def _check_left_padding_safe(
    model: Any,
    tokenizer: Any,
    sample_prompts: list[str],
    device: Any,
) -> bool:
    """Verify batched left-padded greedy generation matches single-item unpadded output."""
    if len(sample_prompts) < 2:
        return True
    p0, p1 = sample_prompts[:2]
    t_single0, _, _ = _generate_batch(
        model,
        tokenizer,
        [p0],
        num_return_sequences=1,
        do_sample=False,
        temperature=0.0,
        top_p=1.0,
        max_new_tokens=96,
        device=device,
    )
    t_single1, _, _ = _generate_batch(
        model,
        tokenizer,
        [p1],
        num_return_sequences=1,
        do_sample=False,
        temperature=0.0,
        top_p=1.0,
        max_new_tokens=96,
        device=device,
    )
    t_batch, _, _ = _generate_batch(
        model,
        tokenizer,
        [p0, p1],
        num_return_sequences=1,
        do_sample=False,
        temperature=0.0,
        top_p=1.0,
        max_new_tokens=96,
        device=device,
    )
    ok = (t_batch[0] == t_single0[0]) and (t_batch[1] == t_single1[0])
    print(f"[rlcr_grpo] Left-padding greedy equivalence check: ok={ok}", flush=True)
    return ok


def _evaluate_val(
    model: Any,
    tokenizer: Any,
    val_records: list[dict[str, Any]],
    prompts_cfg: dict[str, str],
    reward_cfg: RewardConfig,
    *,
    batch_size: int,
    max_new_tokens: int,
    device: Any,
    tag: str,
) -> dict[str, Any]:
    """Run greedy evaluation on rl_val.jsonl and compute completion confidence Brier stats."""
    import torch

    t0 = time.monotonic()
    model.eval()
    prompt_texts = [
        build_chat_prompt_text(tokenizer, r["prompt"], prompts_cfg) for r in val_records
    ]
    all_texts: list[str] = []
    all_confs: list[float] = []
    pad_id = int(tokenizer.pad_token_id)

    for start in range(0, len(prompt_texts), batch_size):
        chunk_texts = prompt_texts[start : start + batch_size]
        texts, raw_pids, comp_lists = _generate_batch(
            model,
            tokenizer,
            chunk_texts,
            num_return_sequences=1,
            do_sample=False,
            temperature=0.0,
            top_p=1.0,
            max_new_tokens=max_new_tokens,
            device=device,
        )
        seqs, attns, cmasks = _build_left_padded_sequences(raw_pids, comp_lists, pad_id, device)
        with torch.no_grad():
            tok_lp, tok_mask = _extract_completion_token_logprobs(model, seqs, attns, cmasks)
        for i in range(len(texts)):
            n_t = int(tok_mask[i].sum().item())
            if n_t > 0:
                mean_lp = float((tok_lp[i][tok_mask[i]]).mean().item())
                conf = max(0.0, min(1.0, math.exp(mean_lp)))
            else:
                conf = 0.0
            all_texts.append(texts[i])
            all_confs.append(conf)

    metrics = summarize_val_records(val_records, all_texts, all_confs, reward_cfg)
    passes, score = selection_objective(metrics)
    metrics["passes_gates"] = passes
    metrics["selection_score"] = score
    metrics["eval_s"] = round(time.monotonic() - t0, 1)
    print(f"[rlcr_grpo] VAL[{tag}] {json.dumps(metrics)}", flush=True)
    return metrics


def _snapshot_cpu_state(model: Any) -> dict[str, Any]:
    return {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}


def _restore_cpu_state(model: Any, cpu_state: dict[str, Any], device: Any) -> None:
    model.load_state_dict({k: v.to(device) for k, v in cpu_state.items()})


def _make_sft_batch(
    tokenizer: Any,
    recs: list[dict[str, Any]],
    prompts_cfg: dict[str, str],
    device: Any,
) -> dict[str, Any]:
    import torch

    pad_id = int(tokenizer.pad_token_id)
    eos = tokenizer.eos_token or ""
    rows_ids: list[list[int]] = []
    rows_lbl: list[list[int]] = []
    for rec in recs:
        p_txt = build_chat_prompt_text(tokenizer, rec["prompt"], prompts_cfg)
        p_ids = tokenizer.encode(p_txt, add_special_tokens=False)
        t_ids = tokenizer.encode(rec["target_json"] + eos, add_special_tokens=False)
        rows_ids.append(p_ids + t_ids)
        rows_lbl.append(([-100] * len(p_ids)) + t_ids)
    max_l = max(len(x) for x in rows_ids)
    inp, attn, lbl = [], [], []
    for ids, lbs in zip(rows_ids, rows_lbl, strict=True):
        pn = max_l - len(ids)
        inp.append(ids + [pad_id] * pn)
        attn.append([1] * len(ids) + [0] * pn)
        lbl.append(lbs + [-100] * pn)
    return {
        "input_ids": torch.tensor(inp, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(attn, dtype=torch.long, device=device),
        "labels": torch.tensor(lbl, dtype=torch.long, device=device),
    }


def _export_gguf(out_hf: Path, work_dir: Path, out_prefix: str) -> tuple[Path, Path]:
    llama_dir = work_dir / "llama.cpp"
    if not (llama_dir / "convert_hf_to_gguf.py").is_file():
        _run_cmd(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/ggml-org/llama.cpp.git",
                str(llama_dir),
            ]
        )
    gguf_q8 = work_dir / f"{out_prefix}-Q8_0.gguf"
    gguf_f16 = work_dir / f"{out_prefix}-F16.gguf"
    _run_cmd(
        [
            "python3",
            str(llama_dir / "convert_hf_to_gguf.py"),
            str(out_hf),
            "--outfile",
            str(gguf_q8),
            "--outtype",
            "q8_0",
        ]
    )
    _run_cmd(
        [
            "python3",
            str(llama_dir / "convert_hf_to_gguf.py"),
            str(out_hf),
            "--outfile",
            str(gguf_f16),
            "--outtype",
            "f16",
        ]
    )
    return gguf_q8, gguf_f16


def _run_smoke_test(args: argparse.Namespace) -> int:
    """Zero-GPU smoke test: verifies imports, prompt/reward math, and PyTorch CPU step."""
    import torch
    import torch.nn.functional as F

    print("[smoke_test] Starting CPU smoke verification...", flush=True)
    rl_recs = load_jsonl_records(args.rl_prompts)
    val_recs = load_jsonl_records(args.rl_val)
    assert len(rl_recs) > 0 and len(val_recs) > 0, "Empty rl_prompts or rl_val"

    reward_cfg = RewardConfig(
        r_correct=1.0,
        r_honest_abstain=0.20,
        r_conservative_abstain=-0.25,
        r_wrong_specific=args.r_wrong_specific,
        r_invalid_patch=-2.0,
        brier_lambda=0.5,
        sig_weight=0.25,
        r_correct_ptr_vtbl=args.r_correct_ptr_vtbl,
    )

    sample = val_recs[: min(8, len(val_recs))]
    comps = [r["target_json"] for r in sample]
    confs = [0.95] * len(sample)
    summary = summarize_val_records(sample, comps, confs, reward_cfg)
    assert summary["clean_apply"] == 1.0, f"Expected clean_apply=1.0 on GT targets: {summary}"

    # Verify reward math on mined prompt records + GRPO advantages.
    rec0 = rl_recs[0]
    fn0 = FunctionInput(**rec0["fn_input"])
    assert len(format_function_prompt(fn0)) > 0
    r_gt = compute_patch_reward(
        fn0,
        rec0["target_json"],
        rec0["gt_fn"],
        rec0["gt_structs"],
        abi=rec0["abi"],
        bitness=rec0["bitness"],
        confidence=0.92,
        config=reward_cfg,
    )
    r_bad = compute_patch_reward(
        fn0, "{bad json", rec0["gt_fn"], rec0["gt_structs"], confidence=0.5, config=reward_cfg
    )
    assert r_gt.valid and r_gt.total_reward > r_bad.total_reward
    advs = compute_grpo_advantages([r_gt.total_reward, r_bad.total_reward, 0.0, 0.1], 4)
    assert len(advs) == 4 and advs[0] > 0 > advs[1]

    # Verify per-token GRPO k3 KL + policy gradient loss runs cleanly on PyTorch CPU.
    logits = torch.randn(4, 12, 32, requires_grad=True)
    ref_logits = logits.detach().clone()
    targets = torch.randint(0, 32, (4, 12))
    log_pi = -F.cross_entropy(logits.view(-1, 32), targets.view(-1), reduction="none").view(4, 12)
    log_ref = -F.cross_entropy(
        ref_logits.view(-1, 32), targets.view(-1), reduction="none"
    ).view(4, 12)
    log_old = log_pi.detach()
    kl_diff = torch.clamp(log_ref - log_pi, -20.0, 20.0)
    kl_k3 = torch.exp(kl_diff) - kl_diff - 1.0
    adv_t = torch.tensor(advs, dtype=torch.float32).unsqueeze(1)
    ratio = torch.exp(log_pi - log_old)
    loss = (-(ratio * adv_t) + 0.03 * kl_k3).mean()
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    from train.sft_lfm3 import (  # noqa: F401
        ensure_deps,
        load_weights_from_gguf,
        map_hf_param_to_gguf_name,
        save_bf16_hf,
    )

    ensure_deps()
    from transformers import AutoConfig, AutoModelForCausalLM  # noqa: E402
    from transformers.models.lfm3.modeling_lfm3 import Lfm3ForCausalLM  # noqa: E402

    _cfg = AutoConfig.from_pretrained(args.base_model_id)
    assert _cfg is not None and AutoModelForCausalLM is not None and Lfm3ForCausalLM is not None
    with torch.device("meta"):
        _meta_model = AutoModelForCausalLM.from_config(_cfg)
    _fake_gguf: dict[str, Any] = {
        "token_embd.weight": True,
        "output.weight": True,
        "output_norm.weight": True,
    }
    for _li in range(len(_meta_model.model.layers)):
        for _sfx in (
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "attn_gate.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "attn_norm.weight",
            "post_attention_norm.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
            "ffn_norm.weight",
            "post_ffw_norm.weight",
            "shortconv.conv.weight",
            "shortconv.in_proj.weight",
            "shortconv.out_proj.weight",
        ):
            _fake_gguf[f"blk.{_li}.{_sfx}"] = True
    unmapped = [
        n
        for n, p in _meta_model.named_parameters()
        if map_hf_param_to_gguf_name(n, tuple(p.shape), _fake_gguf) is None
    ]
    assert not unmapped, f"Unmapped LFM3 HF parameters: {unmapped}"

    print(
        f"SMOKE_TEST_OK rl_prompts={len(rl_recs)} rl_val={len(val_recs)} "
        f"gt_val_summary={json.dumps(summary)}",
        flush=True,
    )
    return 0


def _run_training(args: argparse.Namespace) -> int:
    from train.sft_lfm3 import (
        LengthGroupedBatchSampler,
        SftJsonlDataset,
        compute_masked_ce_loss,
        ensure_deps,
        load_weights_from_gguf,
        make_collate_fn,
        save_bf16_hf,
    )

    ensure_deps()

    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    t_wall0 = time.monotonic()
    assert torch.cuda.is_available(), "CUDA GPU required for RLCR/GRPO training"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"[rlcr_grpo] GPU={gpu_name} ({vram_gb:.2f} GiB)", flush=True)

    prompts_cfg = json.loads(args.prompts_json.read_text(encoding="utf-8"))
    warmup_recs = load_jsonl_records(args.warmup_sft)
    rl_recs = load_jsonl_records(args.rl_prompts)
    val_recs = load_jsonl_records(args.rl_val)
    print(
        f"[rlcr_grpo] Loaded warmup={len(warmup_recs)}, rl_prompts={len(rl_recs)}, "
        f"rl_val={len(val_recs)}",
        flush=True,
    )

    model_id = args.base_model_id
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id = int(tokenizer.pad_token_id)

    cfg = AutoConfig.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.bfloat16)
    loaded_tensors = load_weights_from_gguf(model, args.resume_gguf)
    print(f"[rlcr_grpo] Restored {loaded_tensors} tensors from {args.resume_gguf}", flush=True)
    model.to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    reward_cfg = RewardConfig(
        r_correct=1.0,
        r_honest_abstain=0.20,
        r_conservative_abstain=-0.25,
        r_wrong_specific=args.r_wrong_specific,
        r_invalid_patch=-2.0,
        brier_lambda=0.5,
        sig_weight=0.25,
        r_correct_ptr_vtbl=args.r_correct_ptr_vtbl,
    )

    val_sample_prompts = [
        build_chat_prompt_text(tokenizer, r["prompt"], prompts_cfg) for r in val_recs[:2]
    ]
    left_pad_ok = _check_left_padding_safe(model, tokenizer, val_sample_prompts, device)
    eval_bs = 12 if (left_pad_ok and vram_gb >= 70.0) else (8 if left_pad_ok else 1)

    best_cpu_state = _snapshot_cpu_state(model)
    baseline_val = _evaluate_val(
        model,
        tokenizer,
        val_recs,
        prompts_cfg,
        reward_cfg,
        batch_size=eval_bs,
        max_new_tokens=args.max_new_tokens,
        device=device,
        tag="baseline_cooldown",
    )
    best_passes, best_score = selection_objective(baseline_val)
    best_tag = "baseline_cooldown"
    best_val_metrics = baseline_val
    val_history: list[dict[str, Any]] = [{"tag": "baseline_cooldown", **baseline_val}]

    # =========================================================================
    # Stage A: Corrective SFT Warmup on newly observable ptr/vtbl + multi-arch
    # =========================================================================
    if args.stage_a_epochs > 0:
        sft_ds = SftJsonlDataset(
            warmup_recs, tokenizer, prompts_cfg, max_len=2560, verify_mask=True
        )
        micro_bs = 8 if vram_gb >= 70.0 else 4
        grad_accum = max(1, 32 // micro_bs)
        sampler = LengthGroupedBatchSampler(sft_ds.lengths, batch_size=micro_bs, seed=42)
        loader = DataLoader(sft_ds, batch_sampler=sampler, collate_fn=make_collate_fn(pad_id))

        opt_a = torch.optim.AdamW(
            model.parameters(), lr=args.stage_a_lr, betas=(0.9, 0.95), weight_decay=0.01
        )
        total_a_steps = max(1, (len(loader) + grad_accum - 1) // grad_accum) * args.stage_a_epochs
        warmup_a_steps = max(1, int(0.10 * total_a_steps))

        def _lr_a(step: int) -> float:
            if step < warmup_a_steps:
                return (step + 1) / warmup_a_steps
            prog = (step - warmup_a_steps) / max(1, total_a_steps - warmup_a_steps)
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        sched_a = torch.optim.lr_scheduler.LambdaLR(opt_a, _lr_a)
        print(
            f"[rlcr_grpo] Stage A start: epochs={args.stage_a_epochs}, "
            f"total_steps={total_a_steps}, lr={args.stage_a_lr}, "
            f"micro_bs={micro_bs}, grad_accum={grad_accum}",
            flush=True,
        )
        step_a = 0
        for ep in range(args.stage_a_epochs):
            sampler.set_epoch(ep)
            model.train()
            opt_a.zero_grad(set_to_none=True)
            run_loss = 0.0
            for b_idx, batch in enumerate(loader):
                batch_gpu = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    raw_l = compute_masked_ce_loss(model, batch_gpu)
                    loss = raw_l / grad_accum
                loss.backward()
                run_loss += float(raw_l.item())
                if (b_idx + 1) % grad_accum == 0 or (b_idx + 1) == len(loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt_a.step()
                    sched_a.step()
                    opt_a.zero_grad(set_to_none=True)
                    step_a += 1
                    if step_a % 50 == 0 or step_a == total_a_steps:
                        print(
                            f"[rlcr_grpo] StageA step={step_a}/{total_a_steps} "
                            f"avg_ce={run_loss / max(1, b_idx + 1):.4f}",
                            flush=True,
                        )

        del opt_a, sched_a
        torch.cuda.empty_cache()

        stage_a_val = _evaluate_val(
            model,
            tokenizer,
            val_recs,
            prompts_cfg,
            reward_cfg,
            batch_size=eval_bs,
            max_new_tokens=args.max_new_tokens,
            device=device,
            tag="post_stage_a",
        )
        val_history.append({"tag": "post_stage_a", **stage_a_val})
        pa_pass, pa_score = selection_objective(stage_a_val)
        if (pa_pass and not best_passes) or (pa_pass == best_passes and pa_score > best_score):
            best_passes, best_score = pa_pass, pa_score
            best_tag = "post_stage_a"
            best_val_metrics = stage_a_val
            best_cpu_state = _snapshot_cpu_state(model)
    else:
        print("[rlcr_grpo] Skipping Stage A SFT warmup (stage_a_epochs=0).", flush=True)

    # =========================================================================
    # Stage B: RLCR / GRPO with frozen Stage-A reference & SFT format anchor
    # =========================================================================
    ref_model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.bfloat16)
    ref_model.load_state_dict({k: v.detach() for k, v in model.state_dict().items()})
    ref_model.to(device)
    ref_model.eval()
    ref_model.requires_grad_(False)

    opt_b = torch.optim.AdamW(
        model.parameters(), lr=args.grpo_lr, betas=(0.9, 0.95), weight_decay=0.01
    )
    grpo_steps = args.grpo_steps
    prompts_per_step = args.prompts_per_step
    group_size = args.group_size
    gen_cap = 4 if (left_pad_ok and vram_gb >= 70.0) else (2 if left_pad_ok else 1)
    gen_batch_prompts = min(prompts_per_step, gen_cap)
    bwd_micro_bs = 4 if vram_gb >= 70.0 else 2

    def _lr_b(step: int) -> float:
        if step < max(1, int(0.10 * grpo_steps)):
            return (step + 1) / max(1, int(0.10 * grpo_steps))
        prog = (step - int(0.10 * grpo_steps)) / max(1, int(0.90 * grpo_steps))
        return 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched_b = torch.optim.lr_scheduler.LambdaLR(opt_b, _lr_b)
    rng = random.Random(42)
    rl_pool = list(rl_recs)
    rng.shuffle(rl_pool)
    pool_idx = 0

    print(
        f"[rlcr_grpo] Stage B start: steps={grpo_steps}, G={group_size}, "
        f"prompts_per_step={prompts_per_step}, gen_bs={gen_batch_prompts}, "
        f"kl_beta={args.kl_beta}, sft_anchor={args.sft_anchor_weight}",
        flush=True,
    )

    grpo_log: list[dict[str, Any]] = []
    for gstep in range(1, grpo_steps + 1):
        if (time.monotonic() - t_wall0) / 60.0 >= args.max_mins:
            print(f"[rlcr_grpo] Wall limit {args.max_mins}m reached at step={gstep}.", flush=True)
            break

        batch_recs: list[dict[str, Any]] = []
        for _ in range(prompts_per_step):
            if pool_idx >= len(rl_pool):
                rng.shuffle(rl_pool)
                pool_idx = 0
            batch_recs.append(rl_pool[pool_idx])
            pool_idx += 1

        # Rollout in sub-batches.
        model.eval()
        all_roll_prompts: list[list[int]] = []
        all_roll_comps: list[list[int]] = []
        all_roll_texts: list[str] = []
        all_roll_recs: list[dict[str, Any]] = []
        for s_idx in range(0, len(batch_recs), gen_batch_prompts):
            sub_recs = batch_recs[s_idx : s_idx + gen_batch_prompts]
            sub_ptexts = [
                build_chat_prompt_text(tokenizer, r["prompt"], prompts_cfg) for r in sub_recs
            ]
            texts, exp_pids, comp_lists = _generate_batch(
                model,
                tokenizer,
                sub_ptexts,
                num_return_sequences=group_size,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                max_new_tokens=args.max_new_tokens,
                device=device,
            )
            all_roll_texts.extend(texts)
            all_roll_prompts.extend(exp_pids)
            all_roll_comps.extend(comp_lists)
            for r in sub_recs:
                all_roll_recs.extend([r] * group_size)

        # Compute frozen ref_logprobs and old_policy logprobs (confidence q_hat) cleanly.
        seqs_all, attns_all, cmasks_all = _build_left_padded_sequences(
            all_roll_prompts, all_roll_comps, pad_id, device
        )
        n_total_roll = len(all_roll_recs)
        ref_lp_all = torch.zeros(
            (n_total_roll, seqs_all.shape[1] - 1), dtype=torch.float32, device=device
        )
        old_lp_all = torch.zeros(
            (n_total_roll, seqs_all.shape[1] - 1), dtype=torch.float32, device=device
        )
        tok_mask_all = cmasks_all[:, 1:] > 0

        with torch.no_grad():
            for mb_s in range(0, n_total_roll, bwd_micro_bs):
                mb_e = min(n_total_roll, mb_s + bwd_micro_bs)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    rlp, _ = _extract_completion_token_logprobs(
                        ref_model, seqs_all[mb_s:mb_e], attns_all[mb_s:mb_e], cmasks_all[mb_s:mb_e]
                    )
                    olp, _ = _extract_completion_token_logprobs(
                        model, seqs_all[mb_s:mb_e], attns_all[mb_s:mb_e], cmasks_all[mb_s:mb_e]
                    )
                ref_lp_all[mb_s:mb_e] = rlp
                old_lp_all[mb_s:mb_e] = olp

        # Compute verified outcome + Brier reward per rollout.
        rewards: list[float] = []
        valid_cnt = 0
        for i in range(n_total_roll):
            r = all_roll_recs[i]
            n_t = int(tok_mask_all[i].sum().item())
            if n_t > 0:
                mean_lp = float(old_lp_all[i][tok_mask_all[i]].mean().item())
                conf = max(0.0, min(1.0, math.exp(mean_lp)))
            else:
                conf = 0.0
            bd = compute_patch_reward(
                FunctionInput(**r["fn_input"]),
                all_roll_texts[i],
                r["gt_fn"],
                r["gt_structs"],
                abi=r["abi"],
                bitness=int(r["bitness"]),
                confidence=conf,
                config=reward_cfg,
            )
            if bd.valid:
                valid_cnt += 1
            rewards.append(bd.total_reward)

        advs = compute_grpo_advantages(rewards, group_size)
        adv_tensor = torch.tensor(advs, dtype=torch.float32, device=device)

        # Policy update over microbatches + light SFT CE format anchor.
        model.train()
        opt_b.zero_grad(set_to_none=True)
        n_mbs = max(1, (n_total_roll + bwd_micro_bs - 1) // bwd_micro_bs)
        tot_pg = 0.0
        tot_kl = 0.0
        for mb_s in range(0, n_total_roll, bwd_micro_bs):
            mb_e = min(n_total_roll, mb_s + bwd_micro_bs)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                cur_lp, mb_mask = _extract_completion_token_logprobs(
                    model, seqs_all[mb_s:mb_e], attns_all[mb_s:mb_e], cmasks_all[mb_s:mb_e]
                )
            old_mb = old_lp_all[mb_s:mb_e]
            ref_mb = ref_lp_all[mb_s:mb_e]
            adv_mb = adv_tensor[mb_s:mb_e].unsqueeze(1)
            tok_cnt = mb_mask.sum(dim=1).clamp(min=1).float()

            ratio = torch.exp(torch.clamp(cur_lp - old_mb, -10.0, 10.0))
            kl_diff = torch.clamp(ref_mb - cur_lp, -20.0, 20.0)
            kl_k3 = torch.exp(kl_diff) - kl_diff - 1.0

            per_tok_obj = -(ratio * adv_mb) + args.kl_beta * kl_k3
            seq_loss = ((per_tok_obj * mb_mask.float()).sum(dim=1) / tok_cnt).mean()
            (seq_loss / n_mbs).backward()
            denom_m = max(1.0, float(mb_mask.sum().item()))
            tot_pg += float((-(ratio * adv_mb) * mb_mask.float()).sum().item() / denom_m)
            tot_kl += float((kl_k3 * mb_mask.float()).sum().item() / denom_m)

        if args.sft_anchor_weight > 0.0:
            anc_recs = batch_recs[: min(len(batch_recs), 4)]
            anc_batch = _make_sft_batch(tokenizer, anc_recs, prompts_cfg, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                anc_loss = args.sft_anchor_weight * compute_masked_ce_loss(model, anc_batch)
            anc_loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_b.step()
        sched_b.step()
        opt_b.zero_grad(set_to_none=True)

        mean_rew = sum(rewards) / len(rewards)
        grpo_log.append(
            {
                "step": gstep,
                "mean_reward": round(mean_rew, 4),
                "valid_rate": round(valid_cnt / len(rewards), 4),
                "mean_kl": round(tot_kl / n_mbs, 5),
                "pg_obj": round(tot_pg / n_mbs, 5),
            }
        )
        if gstep % 10 == 0 or gstep == 1:
            print(
                f"[rlcr_grpo] Step {gstep}/{grpo_steps} rew={mean_rew:.4f} "
                f"valid={valid_cnt}/{len(rewards)} kl={tot_kl / n_mbs:.5f}",
                flush=True,
            )

        if gstep % args.eval_every == 0 or gstep == grpo_steps:
            torch.cuda.empty_cache()
            vtag = f"grpo_step_{gstep}"
            vm = _evaluate_val(
                model,
                tokenizer,
                val_recs,
                prompts_cfg,
                reward_cfg,
                batch_size=eval_bs,
                max_new_tokens=args.max_new_tokens,
                device=device,
                tag=vtag,
            )
            val_history.append({"tag": vtag, **vm})
            cand_pass, cand_score = selection_objective(vm)
            if (cand_pass and not best_passes) or (
                cand_pass == best_passes and cand_score > best_score
            ):
                best_passes, best_score = cand_pass, cand_score
                best_tag = vtag
                best_val_metrics = vm
                best_cpu_state = _snapshot_cpu_state(model)
                print(
                    f"[rlcr_grpo] New best checkpoint={best_tag} "
                    f"(passes={best_passes}, score={best_score:.4f})",
                    flush=True,
                )

    # Restore best checkpoint & export GGUF Q8_0 + F16.
    del ref_model, opt_b, sched_b
    torch.cuda.empty_cache()
    _restore_cpu_state(model, best_cpu_state, device)
    model.eval()
    print(
        f"[rlcr_grpo] Restored winning checkpoint={best_tag} (score={best_score:.4f})",
        flush=True,
    )

    out_hf = args.work_dir / "best_rlcr_hf"
    save_bf16_hf(model, tokenizer, out_hf)
    del model
    torch.cuda.empty_cache()

    gguf_q8, gguf_f16 = _export_gguf(out_hf, args.work_dir, args.out_prefix)
    metrics_payload = {
        "model_id": model_id,
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "left_pad_ok": left_pad_ok,
        "selected_checkpoint": best_tag,
        "selection_score": best_score,
        "selected_metrics": best_val_metrics,
        "val_history": val_history,
        "grpo_recent_log": grpo_log[-20:],
        "wall_minutes": round((time.monotonic() - t_wall0) / 60.0, 2),
        "gguf_q8_bytes": gguf_q8.stat().st_size,
        "gguf_f16_bytes": gguf_f16.stat().st_size,
    }
    metrics_path = args.work_dir / "train_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"[rlcr_grpo] DONE in {metrics_payload['wall_minutes']} min", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="TypePatch RLCR/GRPO Colab trainer.")
    parser.add_argument("--work-dir", type=Path, default=Path("/content"))
    parser.add_argument(
        "--resume-gguf", type=Path, default=Path("/content/cooldown_f16.gguf")
    )
    parser.add_argument("--warmup-sft", type=Path, default=Path("/content/warmup_sft.jsonl.gz"))
    parser.add_argument("--rl-prompts", type=Path, default=Path("/content/rl_prompts.jsonl.gz"))
    parser.add_argument("--rl-val", type=Path, default=Path("/content/rl_val.jsonl"))
    parser.add_argument("--prompts-json", type=Path, default=Path("/content/prompts.json"))
    parser.add_argument("--base-model-id", type=str, default="LiquidAI/LFM3-1.7B")
    parser.add_argument("--out-prefix", type=str, default="typepatch-lfm3-1.7b-v1-final")
    parser.add_argument("--stage-a-epochs", type=int, default=1)
    parser.add_argument("--stage-a-lr", type=float, default=1.2e-5)
    parser.add_argument("--grpo-steps", type=int, default=200)
    parser.add_argument("--prompts-per-step", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--grpo-lr", type=float, default=3.0e-6)
    parser.add_argument("--kl-beta", type=float, default=0.03)
    parser.add_argument("--sft-anchor-weight", type=float, default=0.08)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--eval-every", type=int, default=40)
    parser.add_argument("--max-mins", type=float, default=180.0)
    parser.add_argument("--r-correct-ptr-vtbl", type=float, default=None)
    parser.add_argument("--r-wrong-specific", type=float, default=-1.5)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        return _run_smoke_test(args)
    return _run_training(args)


if __name__ == "__main__":
    raise SystemExit(main())
