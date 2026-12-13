"""Full-parameter BF16 SFT for LiquidAI/LFM3-1.7B + Q8_0/F16 GGUF export (runs on Colab GPU VM)."""

from __future__ import annotations

import gzip
import json
import math
import mmap
import os
import struct

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import random
import re
import shutil
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

try:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset, Sampler
except ImportError:  # Allow pure-Python dataset/unit tests without PyTorch installed locally.
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    DataLoader = object  # type: ignore[assignment,misc]
    Dataset = object  # type: ignore[assignment,misc]

    class Sampler:  # type: ignore[no-redef]
        def __class_getitem__(cls, item: Any) -> type:
            return cls


def _run(cmd: list[str], cwd: str | None = None) -> None:
    print(f"[sft_lfm3] $ {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=cwd)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed (exit={res.returncode}): {' '.join(cmd)}")


def ensure_deps() -> None:
    pkgs = [
        "transformers>=4.51",
        "accelerate>=1.0",
        "safetensors",
        "sentencepiece",
        "protobuf",
    ]
    _run(["python3", "-m", "pip", "install", "-q", "--upgrade", *pkgs])


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load records from .jsonl or .jsonl.gz cleanly."""
    opener = gzip.open if path.suffix == ".gz" else open
    records: list[dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if ln:
                records.append(json.loads(ln))
    return records


class SftJsonlDataset(Dataset):
    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer: Any,
        prompts_cfg: dict[str, Any],
        max_len: int = 2560,
        verify_mask: bool = False,
    ) -> None:
        self.samples: list[tuple[list[int], list[int]]] = []
        self.lengths: list[int] = []
        skipped_len = 0
        eos = tokenizer.eos_token or ""
        sys_p = prompts_cfg["SYSTEM_PROMPT"]
        one_u = prompts_cfg.get("ONE_SHOT_USER")
        one_a = prompts_cfg.get("ONE_SHOT_ASSISTANT")
        base_msgs: list[dict[str, str]] = [{"role": "system", "content": sys_p}]
        if one_u and one_a:
            base_msgs.append({"role": "user", "content": str(one_u)})
            base_msgs.append({"role": "assistant", "content": str(one_a)})
        total_prompt_toks = 0
        total_target_toks = 0

        for rec in records:
            msgs = [*base_msgs, {"role": "user", "content": rec["prompt"]}]
            try:
                prompt_text = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                prompt_text = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True
                )

            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            target_ids = tokenizer.encode(rec["target_json"] + eos, add_special_tokens=False)
            full_ids = prompt_ids + target_ids
            if len(full_ids) > max_len:
                skipped_len += 1
                continue
            labels = ([-100] * len(prompt_ids)) + target_ids

            if verify_mask and len(self.samples) == 0:
                unmasked = [lid for lid in labels if lid != -100]
                assert len(unmasked) == len(target_ids), (
                    f"Loss mask mismatch: {len(unmasked)} vs {len(target_ids)}"
                )
                assert labels[: len(prompt_ids)] == [-100] * len(prompt_ids)
                decoded_target = tokenizer.decode(unmasked[:48])
                print(
                    f"[sft_lfm3] Sample 0 prompt_toks={len(prompt_ids)}, "
                    f"target_toks={len(target_ids)}, prompt_tail={prompt_text[-70:]!r}, "
                    f"assistant_loss_head={decoded_target!r}",
                    flush=True,
                )

            self.samples.append((full_ids, labels))
            self.lengths.append(len(full_ids))
            total_prompt_toks += len(prompt_ids)
            total_target_toks += len(target_ids)

        print(
            f"[sft_lfm3] Built dataset: kept={len(self.samples)}, "
            f"skipped_gt_{max_len}={skipped_len}, "
            f"prompt_M={total_prompt_toks / 1e6:.2f}, assistant_M={total_target_toks / 1e6:.2f}",
            flush=True,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        return self.samples[idx]


class LengthGroupedBatchSampler(Sampler[list[int]]):
    """Group samples of similar sequence length into micro-batches without cross-doc bleed."""

    def __init__(self, lengths: list[int], batch_size: int, seed: int = 42) -> None:
        self.lengths = lengths
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        order = sorted(
            range(len(self.lengths)),
            key=lambda i: self.lengths[i] + rng.randint(-16, 16),
        )
        batches = [order[i : i + self.batch_size] for i in range(0, len(order), self.batch_size)]
        rng.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


class CpuEma:
    """Zero-VRAM CPU FP32 shadow EMA updated late in training."""

    def __init__(self, decay: float = 0.985) -> None:
        self.decay = decay
        self.initialized = False
        self.shadow: dict[str, torch.Tensor] = {}

    def update(self, model: torch.nn.Module) -> None:
        with torch.no_grad():
            if not self.initialized:
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        self.shadow[name] = param.detach().to("cpu", dtype=torch.float32).clone()
                self.initialized = True
                return
            for name, param in model.named_parameters():
                if param.requires_grad and name in self.shadow:
                    src = param.detach().to("cpu", dtype=torch.float32)
                    self.shadow[name].mul_(self.decay).add_(src, alpha=1.0 - self.decay)

    def apply_to(self, model: torch.nn.Module) -> None:
        if not self.initialized:
            return
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.requires_grad and name in self.shadow:
                    param.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))


def make_collate_fn(pad_id: int):
    def _collate(batch: list[tuple[list[int], list[int]]]) -> dict[str, torch.Tensor]:
        max_l = max(len(x[0]) for x in batch)
        input_ids = []
        attention_mask = []
        labels = []
        for ids, lbs in batch:
            pad_n = max_l - len(ids)
            input_ids.append(ids + [pad_id] * pad_n)
            attention_mask.append([1] * len(ids) + [0] * pad_n)
            labels.append(lbs + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return _collate


def compute_masked_ce_loss(model: Any, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Compute exact CausalLM CE only on non-(-100) assistant tokens (saves ~2.5 GB VRAM)."""
    out = model.model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        use_cache=False,
    )
    hidden = out[0]
    shift_hidden = hidden[:, :-1, :]
    shift_labels = batch["labels"][:, 1:]
    valid = shift_labels.ne(-100)
    if not valid.any():
        return model.lm_head(shift_hidden[:, :1, :]).sum() * 0.0
    logits = model.lm_head(shift_hidden[valid])
    return F.cross_entropy(logits.float(), shift_labels[valid])


def evaluate_loss(
    model: Any,
    loader: DataLoader,
    device: torch.device,
    dtype: torch.dtype,
    use_masked_ce: bool = False,
) -> float:
    model.eval()
    tot_loss = 0.0
    tot_batches = 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=dtype):
                if use_masked_ce:
                    loss_val = compute_masked_ce_loss(model, batch)
                else:
                    loss_val = model(**batch).loss
            tot_loss += float(loss_val.item())
            tot_batches += 1
    model.train()
    return tot_loss / max(1, tot_batches)


def _gguf_r_str(fh: Any) -> str:
    (n,) = struct.unpack("<Q", fh.read(8))
    return fh.read(n).decode("utf-8")


def _gguf_skip_val(fh: Any, vtype: int) -> Any:
    if vtype in (0, 1, 7):
        return struct.unpack("<B", fh.read(1))[0]
    if vtype in (2, 3):
        return struct.unpack("<H", fh.read(2))[0]
    if vtype in (4, 5, 6):
        return struct.unpack("<I", fh.read(4))[0]
    if vtype == 8:
        return _gguf_r_str(fh)
    if vtype == 9:
        et, n = struct.unpack("<IQ", fh.read(12))
        for _ in range(n):
            _gguf_skip_val(fh, et)
        return None
    if vtype in (10, 11, 12):
        return struct.unpack("<Q", fh.read(8))[0]
    raise ValueError(f"Unsupported GGUF KV value type: {vtype}")


def parse_gguf_tensor_index(
    gguf_path: Path,
) -> tuple[int, dict[str, tuple[tuple[int, ...], int, int]]]:
    """Parse GGUF v3 header and return (data_offset, {name: (torch_shape, ggml_type, rel_off)})."""
    alignment = 32
    tensors: dict[str, tuple[tuple[int, ...], int, int]] = {}
    with gguf_path.open("rb") as fh:
        magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", fh.read(24))
        if magic != b"GGUF" or ver < 2:
            raise ValueError(f"Not a valid GGUF v2/v3 file: {gguf_path}")
        for _ in range(n_kv):
            key = _gguf_r_str(fh)
            (vt,) = struct.unpack("<I", fh.read(4))
            val = _gguf_skip_val(fh, vt)
            if key == "general.alignment" and isinstance(val, int) and val > 0:
                alignment = val
        for _ in range(n_tensors):
            name = _gguf_r_str(fh)
            (ndims,) = struct.unpack("<I", fh.read(4))
            dims = struct.unpack(f"<{ndims}Q", fh.read(8 * ndims))
            ggml_type, rel_off = struct.unpack("<IQ", fh.read(12))
            torch_shape = tuple(int(d) for d in reversed(dims))
            tensors[name] = (torch_shape, int(ggml_type), int(rel_off))
        pos = fh.tell()
    data_offset = ((pos + alignment - 1) // alignment) * alignment
    return data_offset, tensors


def map_hf_param_to_gguf_name(
    hf_name: str,
    param_shape: tuple[int, ...],
    available_gguf: dict[str, Any],
) -> str | None:
    """Map an LFM3 HuggingFace parameter name to its exact GGUF tensor name."""
    if "embed_tokens" in hf_name:
        return "token_embd.weight" if "token_embd.weight" in available_gguf else None
    if "lm_head" in hf_name:
        if "output.weight" in available_gguf:
            return "output.weight"
        return "token_embd.weight" if "token_embd.weight" in available_gguf else None

    m = re.search(r"\.layers\.(\d+)\.(.+)$", hf_name)
    if not m:
        if "norm" in hf_name and "output_norm.weight" in available_gguf:
            return "output_norm.weight"
        return None

    idx = int(m.group(1))
    sub = m.group(2)
    pfx = f"blk.{idx}."

    if sub.endswith("q_proj.weight"):
        return f"{pfx}attn_q.weight"
    if sub.endswith("k_proj.weight"):
        return f"{pfx}attn_k.weight"
    if sub.endswith("v_proj.weight"):
        return f"{pfx}attn_v.weight"
    if sub.endswith(("o_proj.weight", "attn.out_proj.weight", "self_attn.out_proj.weight")):
        return f"{pfx}attn_output.weight"
    if sub.endswith(("self_attn.g_proj.weight", "g_proj.weight")):
        return f"{pfx}attn_gate.weight"
    if "q_layernorm" in sub or "q_norm" in sub:
        return f"{pfx}attn_q_norm.weight"
    if "k_layernorm" in sub or "k_norm" in sub:
        return f"{pfx}attn_k_norm.weight"
    if ("attn" in sub or "attention" in sub) and sub.endswith(("gate.weight", "gate_proj.weight")):
        return f"{pfx}attn_gate.weight"
    if "in_proj" in sub:
        return f"{pfx}shortconv.in_proj.weight"
    if "conv.weight" in sub or sub == "conv.weight":
        return f"{pfx}shortconv.conv.weight"
    if ("conv" in sub) and sub.endswith("out_proj.weight"):
        return f"{pfx}shortconv.out_proj.weight"
    if sub.endswith(("w1.weight", "gate_proj.weight")):
        return f"{pfx}ffn_gate.weight"
    if sub.endswith(("w3.weight", "up_proj.weight")):
        return f"{pfx}ffn_up.weight"
    if sub.endswith(("w2.weight", "down_proj.weight")):
        return f"{pfx}ffn_down.weight"
    if "gate.weight" in sub:
        return f"{pfx}attn_gate.weight" if param_shape[0] <= 64 else f"{pfx}ffn_gate.weight"
    if "post_operator_norm" in sub or "post_attention" in sub:
        return f"{pfx}post_attention_norm.weight"
    if (
        "post_ffn_norm" in sub
        or "post_ffw" in sub
        or "post_feedforward" in sub
        or "post_mlp" in sub
    ):
        return f"{pfx}post_ffw_norm.weight"
    if "ffn_norm" in sub or "feedforward_layernorm" in sub or "mlp_norm" in sub:
        return f"{pfx}ffn_norm.weight"
    if "operator_norm" in sub or "input_layernorm" in sub or "attn_norm" in sub:
        return f"{pfx}attn_norm.weight"
    return None


def load_weights_from_gguf(model: Any, gguf_path: Path) -> int:
    """Losslessly load F16/F32 GGUF checkpoint weights directly into FP32 HF master parameters."""
    data_offset, tensor_idx = parse_gguf_tensor_index(gguf_path)
    missing: list[str] = []
    shape_errs: list[str] = []
    dup_errs: list[str] = []
    used_gguf: dict[str, str] = {}
    loaded = 0

    with (
        gguf_path.open("rb") as fh,
        mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm,
        torch.no_grad(),
    ):
        for pname, param in model.named_parameters():
            gname = map_hf_param_to_gguf_name(pname, tuple(param.shape), tensor_idx)
            if gname is None or gname not in tensor_idx:
                missing.append(f"{pname} -> {gname}")
                continue
            if gname in used_gguf and not (
                gname == "token_embd.weight" and ("embed_tokens" in pname or "lm_head" in pname)
            ):
                dup_errs.append(f"{pname} collides with {used_gguf[gname]} on {gname}")
                continue
            used_gguf[gname] = pname
            gshape, ggml_type, rel_off = tensor_idx[gname]
            numel = 1
            for d in gshape:
                numel *= d
            if ggml_type == 0:
                end_off = data_offset + rel_off + numel * 4
                flat = torch.frombuffer(
                    memoryview(mm)[data_offset + rel_off : end_off],
                    dtype=torch.float32,
                ).clone()
                t = flat.reshape(gshape)
            elif ggml_type == 1:
                end_off = data_offset + rel_off + numel * 2
                flat = torch.frombuffer(
                    memoryview(mm)[data_offset + rel_off : end_off],
                    dtype=torch.float16,
                ).clone()
                t = flat.reshape(gshape)
            elif ggml_type == 8:
                if numel % 32 != 0:
                    raise RuntimeError(f"Q8_0 tensor {gname} numel={numel} not divisible by 32")
                n_blocks = numel // 32
                end_off = data_offset + rel_off + n_blocks * 34
                raw_u8 = (
                    torch.frombuffer(
                        memoryview(mm)[data_offset + rel_off : end_off],
                        dtype=torch.uint8,
                    )
                    .clone()
                    .view(n_blocks, 34)
                )
                scales = raw_u8[:, :2].contiguous().view(torch.float16).to(torch.float32)
                qs = raw_u8[:, 2:].contiguous().view(torch.int8).to(torch.float32)
                t = (scales * qs).reshape(gshape)
            else:
                raise RuntimeError(
                    f"Expected F32/F16/Q8_0 GGUF for resume, got type={ggml_type} at {gname}"
                )
            if t.shape != param.shape and "shortconv.conv" in gname and t.ndim == 2:
                if (
                    param.ndim == 3
                    and t.shape[0] == param.shape[0]
                    and t.shape[1] == param.shape[2]
                ):
                    t = t.unsqueeze(1)
                elif (
                    param.ndim == 3
                    and t.shape[1] == param.shape[0]
                    and t.shape[0] == param.shape[2]
                ):
                    t = t.t().contiguous().unsqueeze(1)
            if t.shape != param.shape:
                shape_errs.append(f"{pname} {tuple(param.shape)} != {gname} {tuple(t.shape)}")
                continue
            param.copy_(t.to(device=param.device, dtype=param.dtype))
            loaded += 1

    if missing or shape_errs or dup_errs:
        sample_names = [n for n, _ in list(model.named_parameters())[:24]]
        raise RuntimeError(
            f"GGUF resume mapping error: missing={missing[:8]} shape_errs={shape_errs[:6]} "
            f"dup_errs={dup_errs[:6]} sample_hf_params={sample_names}"
        )
    print(f"[sft_lfm3] Losslessly loaded {loaded} HF tensors from {gguf_path.name}", flush=True)
    return loaded


def save_bf16_hf(model: Any, tokenizer: Any, dest_dir: Path) -> None:
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    bf16_sd = {k: v.detach().to("cpu", dtype=torch.bfloat16) for k, v in model.state_dict().items()}
    model.save_pretrained(dest_dir, state_dict=bf16_sd, safe_serialization=True)
    tokenizer.save_pretrained(dest_dir)


def main() -> int:
    t_start = time.time()
    ensure_deps()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    work_dir = Path("/content")
    train_path = (
        work_dir / "train.jsonl.gz"
        if (work_dir / "train.jsonl.gz").is_file()
        else work_dir / "train.jsonl"
    )
    val_path = (
        work_dir / "val_calib.jsonl.gz"
        if (work_dir / "val_calib.jsonl.gz").is_file()
        else work_dir / "val_calib.jsonl"
    )
    prompts_path = work_dir / "prompts.json"
    out_prefix = os.environ.get("TYPEPATCH_OUT_PREFIX", "typepatch-lfm3-1.7b-v1")
    mid_dir = work_dir / "ckpt_mid"
    epoch1_dir = work_dir / "ckpt_epoch1"
    out_hf = work_dir / "out_hf"
    gguf_q8_out = work_dir / f"{out_prefix}-Q8_0.gguf"
    gguf_f16_out = work_dir / f"{out_prefix}-F16.gguf"
    metrics_out = work_dir / "train_metrics.json"

    prompts_cfg = json.loads(prompts_path.read_text(encoding="utf-8"))
    train_records = _load_jsonl(train_path)
    val_records = _load_jsonl(val_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU not available on Colab VM!")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if vram_gb < 38.0 and os.environ.get("TYPEPATCH_ALLOW_LORA", "0") != "1":
        raise RuntimeError(
            f"Refusing full-param BF16 SFT on {gpu_name} ({vram_gb:.1f} GB < 38 GB VRAM)"
        )
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError(f"BF16 not supported on {gpu_name}")
    amp_dtype = torch.bfloat16
    print(f"[sft_lfm3] GPU={gpu_name}, VRAM={vram_gb:.1f} GB, amp_dtype=bfloat16", flush=True)

    model_id = os.environ.get("TYPEPATCH_BASE_MODEL", "LiquidAI/LFM3-1.7B")
    max_len = int(os.environ.get("TYPEPATCH_MAX_LEN", "2560"))
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    train_ds = SftJsonlDataset(
        train_records, tokenizer, prompts_cfg, max_len=max_len, verify_mask=True
    )
    val_ds = SftJsonlDataset(val_records, tokenizer, prompts_cfg, max_len=max_len)

    load_kwargs: dict[str, Any] = {
        "dtype": torch.float32,
        "use_kernels": False,
        "trust_remote_code": True,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, attn_implementation="sdpa", **load_kwargs
        ).to(device)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs).to(device)

    model._use_kernels = False
    model.config.use_cache = False
    resume_gguf_str = os.environ.get("TYPEPATCH_RESUME_GGUF", "").strip()
    if resume_gguf_str:
        load_weights_from_gguf(model, Path(resume_gguf_str))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lr = float(os.environ.get("TYPEPATCH_LR", "1.5e-5"))
    if vram_gb >= 70.0:
        micro_bs = int(os.environ.get("TYPEPATCH_MICRO_BS", "8"))
        grad_accum = int(os.environ.get("TYPEPATCH_GRAD_ACCUM", "8"))
        default_mins = 240.0
    else:
        micro_bs = int(os.environ.get("TYPEPATCH_MICRO_BS", "2"))
        grad_accum = int(os.environ.get("TYPEPATCH_GRAD_ACCUM", "32"))
        default_mins = 300.0

    epochs = int(os.environ.get("TYPEPATCH_EPOCHS", "2"))
    max_train_mins = float(os.environ.get("TYPEPATCH_MAX_MINS", str(default_mins)))

    collate = make_collate_fn(tokenizer.pad_token_id)
    batch_sampler = LengthGroupedBatchSampler(train_ds.lengths, batch_size=micro_bs, seed=42)
    train_loader = DataLoader(
        train_ds,
        batch_sampler=batch_sampler,
        collate_fn=collate,
        num_workers=2,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=micro_bs,
        shuffle=False,
        collate_fn=collate,
        num_workers=2,
        pin_memory=True,
    )

    try:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            betas=(0.9, 0.95),
            weight_decay=0.01,
            fused=True,
        )
    except (RuntimeError, TypeError):
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            betas=(0.9, 0.95),
            weight_decay=0.01,
        )

    schedule_mode = os.environ.get("TYPEPATCH_SCHEDULE", "wsd").strip().lower()
    steps_per_epoch = max(1, (len(train_loader) + grad_accum - 1) // grad_accum)
    total_opt_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = max(1, int(0.05 * total_opt_steps))
    decay_start_step = max(warmup_steps + 1, int(0.80 * total_opt_steps))
    ema_start_step = (
        int(0.50 * total_opt_steps)
        if schedule_mode == "linear_cooldown"
        else int(0.70 * total_opt_steps)
    )
    ema = CpuEma(decay=0.985)

    def lr_lambda(step: int) -> float:
        if schedule_mode == "linear_cooldown":
            return max(0.0, 1.0 - float(step) / float(total_opt_steps))
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if step < decay_start_step:
            return 1.0
        denom = float(max(1, total_opt_steps - decay_start_step))
        progress = float(step - decay_start_step) / denom
        return max(0.1, 0.1 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    print(
        f"[sft_lfm3] Config: schedule={schedule_mode}, micro_bs={micro_bs}, "
        f"grad_accum={grad_accum}, lr={lr:.2e}, epochs={epochs}, "
        f"total_opt_steps={total_opt_steps}, ema_start={ema_start_step}, "
        f"max_train_mins={max_train_mins:.0f}",
        flush=True,
    )

    # Verify masked CE matches HuggingFace CausalLM forward on a tiny slice before enabling it.
    use_masked_ce = False
    if hasattr(model, "model") and hasattr(model, "lm_head"):
        try:
            probe_item = collate([val_ds[0]])
            probe_batch = {k: v[:, :128].to(device) for k, v in probe_item.items()}
            # Ensure at least one valid target token in probe slice.
            if probe_batch["labels"][:, 1:].ne(-100).any().item():
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                    ref_l = float(model(**probe_batch).loss.item())
                    fast_l = float(compute_masked_ce_loss(model, probe_batch).item())
                use_masked_ce = abs(ref_l - fast_l) < 1e-3
                print(
                    f"[sft_lfm3] Masked CE probe: ref={ref_l:.5f}, fast={fast_l:.5f}, "
                    f"enabled={use_masked_ce}",
                    flush=True,
                )
            else:
                # Probe tail slice if target starts past 128 tokens.
                probe_full = {k: v.to(device) for k, v in probe_item.items()}
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                    ref_l = float(model(**probe_full).loss.item())
                    fast_l = float(compute_masked_ce_loss(model, probe_full).item())
                use_masked_ce = abs(ref_l - fast_l) < 1e-3
                print(
                    f"[sft_lfm3] Masked CE full probe: ref={ref_l:.5f}, fast={fast_l:.5f}, "
                    f"enabled={use_masked_ce}",
                    flush=True,
                )
        except Exception as exc:
            print(
                f"[sft_lfm3] Masked CE probe skipped ({exc}); using standard forward.",
                flush=True,
            )
            use_masked_ce = False
        torch.cuda.empty_cache()

    init_val_loss = evaluate_loss(
        model, val_loader, device, amp_dtype, use_masked_ce=use_masked_ce
    )
    print(f"[sft_lfm3] Initial val_loss = {init_val_loss:.4f}", flush=True)
    if resume_gguf_str:
        max_init_val = float(os.environ.get("TYPEPATCH_MAX_INIT_VAL_LOSS", "0.14"))
        if init_val_loss > max_init_val:
            raise RuntimeError(
                f"Resume GGUF gate failed: init_val_loss={init_val_loss:.4f} > {max_init_val}"
            )

    history: list[dict[str, Any]] = []
    mid_val_loss: float | None = None
    mid_eval_done = False
    epoch1_val_loss: float | None = None
    epoch2_raw_val_loss: float | None = None
    epoch2_ema_val_loss: float | None = None
    global_step = 0
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, epochs + 1):
        batch_sampler.set_epoch(epoch)
        model.train()
        running_loss = 0.0
        running_n = 0
        total_seq_toks = 0
        nonpad_toks = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            total_seq_toks += int(batch["input_ids"].numel())
            nonpad_toks += int(batch["attention_mask"].sum().item())
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                raw_loss = (
                    compute_masked_ce_loss(model, batch) if use_masked_ce else model(**batch).loss
                )
                loss = raw_loss / grad_accum
            loss.backward()
            running_loss += float(raw_loss.item())
            running_n += 1

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step >= ema_start_step and (
                    not ema.initialized or global_step % 4 == 0 or step_idx == len(train_loader)
                ):
                    ema.update(model)

                if global_step % 25 == 0:
                    avg_l = running_loss / max(1, running_n)
                    pad_eff = 100.0 * nonpad_toks / max(1, total_seq_toks)
                    elapsed_m = (time.time() - t_start) / 60.0
                    print(
                        f"[sft_lfm3] epoch={epoch} opt_step={global_step}/{total_opt_steps} "
                        f"train_loss={avg_l:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                        f"tok_eff={pad_eff:.1f}% elapsed={elapsed_m:.1f}m",
                        flush=True,
                    )

                if (
                    schedule_mode == "linear_cooldown"
                    and not mid_eval_done
                    and global_step >= max(1, total_opt_steps // 2)
                ):
                    mid_eval_done = True
                    mid_val_loss = evaluate_loss(
                        model, val_loader, device, amp_dtype, use_masked_ce=use_masked_ce
                    )
                    print(
                        f"[sft_lfm3] Mid-cooldown step={global_step} val_loss={mid_val_loss:.4f}",
                        flush=True,
                    )
                    save_bf16_hf(model, tokenizer, mid_dir)
                    model.train()
                elif (
                    epochs == 1
                    and not mid_eval_done
                    and global_step >= max(1, total_opt_steps // 2)
                ):
                    mid_eval_done = True
                    mid_val_loss = evaluate_loss(
                        model, val_loader, device, amp_dtype, use_masked_ce=use_masked_ce
                    )
                    print(
                        f"[sft_lfm3] Mid-epoch1 step={global_step} val_loss={mid_val_loss:.4f}",
                        flush=True,
                    )
                    model.train()

            if (time.time() - t_start) / 60.0 >= max_train_mins:
                print(
                    f"[sft_lfm3] Reached time budget ({max_train_mins}m); stopping epoch loop.",
                    flush=True,
                )
                break

        val_loss = evaluate_loss(model, val_loader, device, amp_dtype, use_masked_ce=use_masked_ce)
        avg_train_loss = running_loss / max(1, running_n)
        pad_eff = 100.0 * nonpad_toks / max(1, total_seq_toks)
        print(
            f"[sft_lfm3] End epoch {epoch}: train_loss={avg_train_loss:.4f}, "
            f"val_loss={val_loss:.4f}, tok_eff={pad_eff:.1f}%",
            flush=True,
        )
        history.append(
            {
                "epoch": epoch,
                "opt_step": global_step,
                "train_loss": round(avg_train_loss, 4),
                "val_loss": round(val_loss, 4),
                "token_efficiency_pct": round(pad_eff, 2),
            }
        )

        if epoch == 1:
            epoch1_val_loss = val_loss
            print(f"[sft_lfm3] Saving Epoch 1 checkpoint to {epoch1_dir}...", flush=True)
            save_bf16_hf(model, tokenizer, epoch1_dir)
        else:
            epoch2_raw_val_loss = val_loss

        if (time.time() - t_start) / 60.0 >= max_train_mins:
            break

    # Select lowest val_loss checkpoint among {mid, epoch1, epoch2_raw, epoch2_ema}.
    best_val_loss = epoch1_val_loss if epoch1_val_loss is not None else init_val_loss
    selected_ckpt = "epoch1"
    if (
        epochs == 1
        and mid_val_loss is not None
        and mid_val_loss < best_val_loss
        and mid_dir.exists()
    ):
        best_val_loss = mid_val_loss
        selected_ckpt = "mid_cooldown"
        if out_hf.exists():
            shutil.rmtree(out_hf)
        shutil.copytree(mid_dir, out_hf)
    elif epoch2_raw_val_loss is not None and epoch2_raw_val_loss <= best_val_loss:
        best_val_loss = epoch2_raw_val_loss
        selected_ckpt = "epoch2_raw"
        save_bf16_hf(model, tokenizer, out_hf)
    elif epochs > 1 and epoch1_dir.exists():
        if out_hf.exists():
            shutil.rmtree(out_hf)
        shutil.copytree(epoch1_dir, out_hf)
    else:
        save_bf16_hf(model, tokenizer, out_hf)

    if ema.initialized:
        ema.apply_to(model)
        epoch2_ema_val_loss = evaluate_loss(
            model, val_loader, device, amp_dtype, use_masked_ce=use_masked_ce
        )
        print(f"[sft_lfm3] Final EMA val_loss = {epoch2_ema_val_loss:.4f}", flush=True)
        if epoch2_ema_val_loss <= best_val_loss:
            best_val_loss = epoch2_ema_val_loss
            selected_ckpt = "final_ema"
            save_bf16_hf(model, tokenizer, out_hf)

    print(
        f"[sft_lfm3] Selected checkpoint={selected_ckpt} (best_val_loss={best_val_loss:.4f})",
        flush=True,
    )

    del model, optimizer, ema
    torch.cuda.empty_cache()

    # Export GGUF Q8_0 and F16 via official llama.cpp converter.
    llama_dir = work_dir / "llama.cpp"
    if not (llama_dir / "convert_hf_to_gguf.py").is_file():
        _run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/ggml-org/llama.cpp.git",
                str(llama_dir),
            ]
        )
    _run(["python3", "-m", "pip", "install", "-q", str(llama_dir / "gguf-py")])
    _run(
        [
            "python3",
            str(llama_dir / "convert_hf_to_gguf.py"),
            str(out_hf),
            "--outfile",
            str(gguf_q8_out),
            "--outtype",
            "q8_0",
        ]
    )
    _run(
        [
            "python3",
            str(llama_dir / "convert_hf_to_gguf.py"),
            str(out_hf),
            "--outfile",
            str(gguf_f16_out),
            "--outtype",
            "f16",
        ]
    )

    metrics = {
        "model_id": model_id,
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "mode": "full_bf16_fp32_master_wsd_ema",
        "lr": lr,
        "micro_bs": micro_bs,
        "grad_accum": grad_accum,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "init_val_loss": round(init_val_loss, 4),
        "epoch1_val_loss": round(epoch1_val_loss, 4) if epoch1_val_loss is not None else None,
        "epoch2_raw_val_loss": (
            round(epoch2_raw_val_loss, 4) if epoch2_raw_val_loss is not None else None
        ),
        "epoch2_ema_val_loss": (
            round(epoch2_ema_val_loss, 4) if epoch2_ema_val_loss is not None else None
        ),
        "selected_checkpoint": selected_ckpt,
        "best_val_loss": round(best_val_loss, 4),
        "history": history,
        "wall_minutes": round((time.time() - t_start) / 60.0, 2),
        "gguf_q8_bytes": gguf_q8_out.stat().st_size,
        "gguf_f16_bytes": gguf_f16_out.stat().st_size,
    }
    metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[sft_lfm3] DONE! Metrics: {json.dumps(metrics)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
