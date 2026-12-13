"""Inference backends for TypePatch: LlamaServerBackend (LFM3-1.7B) & HeuristicBaselineBackend."""

from __future__ import annotations

import json
import math
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Protocol

import jsonschema
import requests
from pydantic import BaseModel, Field
from requests.adapters import HTTPAdapter

from serving.schema import (
    ONE_SHOT_ASSISTANT,
    ONE_SHOT_USER,
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_V2,
    AccessEntry,
    FunctionInput,
    FunctionSignature,
    GraphContext,
    LocalType,
    NameEntry,
    ParamType,
    StructField,
    StructPatch,
    TypePatchOutput,
    auto_struct_name,
    build_dynamic_json_schema,
    format_function_prompt,
    has_semantic_clues,
    validate_patch,
)

THINK_BLOCK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)

RAW_TYPE_TO_C: dict[str, str] = {
    "f32": "float",
    "float": "float",
    "f64": "double",
    "double": "double",
    "bool": "bool",
    "u8": "uint8_t",
    "uint8_t": "uint8_t",
    "byte": "uint8_t",
    "i8": "int8_t",
    "int8_t": "int8_t",
    "char": "char",
    "u16": "uint16_t",
    "uint16_t": "uint16_t",
    "ushort": "uint16_t",
    "i16": "int16_t",
    "int16_t": "int16_t",
    "short": "int16_t",
    "u32": "uint32_t",
    "uint32_t": "uint32_t",
    "uint": "uint32_t",
    "i32": "int32_t",
    "int32_t": "int32_t",
    "int": "int32_t",
    "u64": "uint64_t",
    "uint64_t": "uint64_t",
    "ulong": "uint64_t",
    "ulonglong": "uint64_t",
    "i64": "int64_t",
    "int64_t": "int64_t",
    "long": "int64_t",
    "longlong": "int64_t",
    "void*": "void*",
    "ptr": "void*",
}


class FieldConfidence(BaseModel):
    """Confidence summary aggregated strictly over free-choice value tokens."""

    key: str
    mean_logprob: float
    min_logprob: float
    min_top1_top2_margin: float
    n_tokens: int


class InferenceResult(BaseModel):
    """Per-function inference result including validation & logprob metadata."""

    patch: TypePatchOutput
    raw_json: str
    mean_logprob: float | None = None
    free_choice_mean_logprob: float | None = None
    free_choice_min_margin: float | None = None
    field_confidences: dict[str, FieldConfidence] = Field(default_factory=dict)
    propagated_fields: list[str] = Field(default_factory=list)
    latency_s: float = 0.0
    validation_errors: list[str] = Field(default_factory=list)


class TypePatchBackend(Protocol):
    """Protocol implemented by all TypePatch inference backends."""

    def infer_one(self, fn: FunctionInput) -> InferenceResult: ...

    def infer_batch(
        self, fns: list[FunctionInput], max_workers: int = 8
    ) -> list[InferenceResult]: ...

    def run_canary(self) -> dict[str, Any]: ...


def _strip_think_prefix(text: str) -> str:
    stripped = THINK_BLOCK_RE.sub("", text).strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    return stripped


def _extract_mean_logprob(choice: dict[str, Any]) -> float | None:
    logprobs = choice.get("logprobs")
    if not isinstance(logprobs, dict):
        return None
    content = logprobs.get("content")
    if not isinstance(content, list) or not content:
        return None
    vals: list[float] = []
    for item in content:
        if isinstance(item, dict) and isinstance(item.get("logprob"), (int, float)):
            vals.append(float(item["logprob"]))
    return sum(vals) / len(vals) if vals else None


def _collect_free_choice_value_spans(raw_json: str) -> dict[str, list[tuple[int, int]]]:
    """Parse raw_json with exact char spans for free-choice values only.

    Tracks `sig.has_this` and each struct field's `(kind, ty, ptr_to)` mapped under
    `f"{base}:{off}"`. Excludes JSON keys, punctuation, whitespace, and grammar-locked fields.
    """
    n = len(raw_json)
    pos = 0

    def _skip_ws() -> None:
        nonlocal pos
        while pos < n and raw_json[pos] in " \t\r\n":
            pos += 1

    def _parse_string() -> tuple[str, tuple[int, int], tuple[int, int]]:
        nonlocal pos
        start = pos
        if pos >= n or raw_json[pos] != '"':
            raise ValueError(f"Expected string at {pos}")
        pos += 1
        chars: list[str] = []
        inner_start = pos
        while pos < n:
            ch = raw_json[pos]
            if ch == '"':
                inner_end = pos
                pos += 1
                return "".join(chars), (start, pos), (inner_start, inner_end)
            if ch == "\\":
                pos += 1
                if pos >= n:
                    raise ValueError("Unterminated escape")
                esc = raw_json[pos]
                pos += 1
                escapes = {
                    '"': '"',
                    "\\": "\\",
                    "/": "/",
                    "b": "\b",
                    "f": "\f",
                    "n": "\n",
                    "r": "\r",
                    "t": "\t",
                }
                if esc in escapes:
                    chars.append(escapes[esc])
                elif esc == "u" and pos + 4 <= n:
                    chars.append(chr(int(raw_json[pos : pos + 4], 16)))
                    pos += 4
                else:
                    chars.append(esc)
            else:
                chars.append(ch)
                pos += 1
        raise ValueError("Unterminated JSON string")

    def _parse_value(path: tuple[Any, ...], collector: dict[str, Any]) -> Any:
        nonlocal pos
        _skip_ws()
        if pos >= n:
            raise ValueError("Unexpected EOF")
        ch = raw_json[pos]
        if ch == '"':
            val, full_span, inner_span = _parse_string()
            span = inner_span if inner_span[1] > inner_span[0] else full_span
            collector["leaves"].append((path, val, span))
            return val
        if ch == "{":
            pos += 1
            obj: dict[str, Any] = {}
            _skip_ws()
            if pos < n and raw_json[pos] == "}":
                pos += 1
                return obj
            while pos < n:
                _skip_ws()
                key, _, _ = _parse_string()
                _skip_ws()
                if pos >= n or raw_json[pos] != ":":
                    raise ValueError(f"Expected ':' at {pos}")
                pos += 1
                obj[key] = _parse_value((*path, key), collector)
                _skip_ws()
                if pos < n and raw_json[pos] == ",":
                    pos += 1
                    continue
                if pos < n and raw_json[pos] == "}":
                    pos += 1
                    break
                raise ValueError(f"Expected ',' or '}}' at {pos}")
            return obj
        if ch == "[":
            pos += 1
            arr: list[Any] = []
            _skip_ws()
            if pos < n and raw_json[pos] == "]":
                pos += 1
                return arr
            idx = 0
            while pos < n:
                arr.append(_parse_value((*path, idx), collector))
                idx += 1
                _skip_ws()
                if pos < n and raw_json[pos] == ",":
                    pos += 1
                    continue
                if pos < n and raw_json[pos] == "]":
                    pos += 1
                    break
                raise ValueError(f"Expected ',' or ']' at {pos}")
            return arr

        start = pos
        while pos < n and raw_json[pos] not in ",}] \t\r\n":
            pos += 1
        token = raw_json[start:pos]
        span = (start, pos)
        if token == "true":
            collector["leaves"].append((path, True, span))
            return True
        if token == "false":
            collector["leaves"].append((path, False, span))
            return False
        if token == "null":
            collector["leaves"].append((path, None, span))
            return None
        val: Any = float(token) if ("." in token or "e" in token or "E" in token) else int(token)
        collector["leaves"].append((path, val, span))
        return val

    collector: dict[str, Any] = {"leaves": []}
    parsed = _parse_value((), collector)
    if not isinstance(parsed, dict):
        return {}

    spans_by_key: dict[str, list[tuple[int, int]]] = defaultdict(list)
    struct_bases: dict[int, str] = {}
    field_offs: dict[tuple[int, int], str] = {}

    structs = parsed.get("structs")
    if isinstance(structs, list):
        for s_idx, st in enumerate(structs):
            if isinstance(st, dict) and isinstance(st.get("base"), str):
                struct_bases[s_idx] = st["base"]
                flds = st.get("fields")
                if isinstance(flds, list):
                    for f_idx, fld in enumerate(flds):
                        if isinstance(fld, dict) and isinstance(fld.get("off"), str):
                            field_offs[(s_idx, f_idx)] = fld["off"]

    for path, _val, span in collector["leaves"]:
        if span[1] <= span[0]:
            continue
        if path == ("sig", "has_this"):
            spans_by_key["sig.has_this"].append(span)
        elif (
            len(path) == 5
            and path[0] == "structs"
            and path[2] == "fields"
            and path[4] in ("kind", "ty", "ptr_to")
            and isinstance(path[1], int)
            and isinstance(path[3], int)
        ):
            base = struct_bases.get(path[1])
            off = field_offs.get((path[1], path[3]))
            if base and off:
                spans_by_key[f"{base}:{off}"].append(span)

    return dict(spans_by_key)


def extract_free_choice_logprobs(
    raw_json: str,
    logprobs_content: list[dict[str, Any]] | None,
) -> tuple[float | None, float | None, dict[str, FieldConfidence]]:
    """Compute per-field and global logprob stats strictly over free-choice value tokens."""
    if not raw_json or not logprobs_content:
        return None, None, {}

    try:
        spans_by_key = _collect_free_choice_value_spans(raw_json)
    except Exception:
        return None, None, {}
    if not spans_by_key:
        return None, None, {}

    concat_parts: list[str] = []
    raw_tokens: list[tuple[int, int, float, float]] = []
    cursor = 0
    for item in logprobs_content:
        if not isinstance(item, dict) or not isinstance(item.get("logprob"), (int, float)):
            continue
        tok = str(item.get("token") or "")
        lp = float(item["logprob"])
        top = item.get("top_logprobs")
        margin: float
        if isinstance(top, list) and len(top) >= 2:
            top_lps = sorted(
                (float(x["logprob"]) for x in top if isinstance(x, dict) and "logprob" in x),
                reverse=True,
            )
            margin = max(0.0, top_lps[0] - top_lps[1]) if len(top_lps) >= 2 else max(0.0, -lp)
        elif lp > -0.693147:
            margin = max(0.0, lp - math.log(max(1e-9, 1.0 - math.exp(lp))))
        else:
            margin = 0.0
        end = cursor + len(tok)
        concat_parts.append(tok)
        raw_tokens.append((cursor, end, lp, margin))
        cursor = end

    if not raw_tokens:
        return None, None, {}

    concat = "".join(concat_parts)
    base_offset = concat.find(raw_json)
    if base_offset < 0:
        base_offset = 0

    tok_spans = [
        (s - base_offset, e - base_offset, lp, mg)
        for (s, e, lp, mg) in raw_tokens
        if e - base_offset > s - base_offset
    ]

    field_confs: dict[str, FieldConfidence] = {}
    seen_global: set[int] = set()
    global_lps: list[float] = []
    global_margins: list[float] = []

    for key, val_spans in spans_by_key.items():
        matched_indices: list[int] = []
        seen_key: set[int] = set()
        for t_idx, (ts, te, _, _) in enumerate(tok_spans):
            for vs, ve in val_spans:
                if min(te, ve) > max(ts, vs):
                    if t_idx not in seen_key:
                        seen_key.add(t_idx)
                        matched_indices.append(t_idx)
                    break
        if not matched_indices:
            continue
        lps = [tok_spans[i][2] for i in matched_indices]
        mgs = [tok_spans[i][3] for i in matched_indices]
        field_confs[key] = FieldConfidence(
            key=key,
            mean_logprob=round(sum(lps) / len(lps), 6),
            min_logprob=round(min(lps), 6),
            min_top1_top2_margin=round(min(mgs), 6),
            n_tokens=len(matched_indices),
        )
        for idx in matched_indices:
            if idx not in seen_global:
                seen_global.add(idx)
                global_lps.append(tok_spans[idx][2])
                global_margins.append(tok_spans[idx][3])

    if not global_lps:
        return None, None, field_confs
    return (
        round(sum(global_lps) / len(global_lps), 6),
        round(min(global_margins), 6),
        field_confs,
    )


def make_canary_function() -> FunctionInput:
    """Canonical 1-function canary input matching the README contract."""
    return FunctionInput(
        addr="0x1400a210",
        name="fn_1400a210",
        arch="x64",
        abi="msvc",
        bitness=64,
        code=(
            "void fn_1400a210(u64 p0, f32 p1) {\n"
            "    f32 v0 = *(f32 *)(p0 + 0x18) - p1;\n"
            "    *(f32 *)(p0 + 0x18) = v0;\n"
            "    if (v0 <= 0.0f) { *(u8 *)(p0 + 0x20) = 1; }\n"
            "}"
        ),
        params=["p0", "p1"],
        locals=["v0"],
        accesses=[
            AccessEntry(base="p0", offset=0x18, size=4, raw_type="f32", mode="RW"),
            AccessEntry(base="p0", offset=0x20, size=1, raw_type="u8", mode="W"),
        ],
        flags=[],
        graph=GraphContext(
            callers=["main_loop(p0->arg0)"],
            callees=["play_sound(u32)"],
            strings=["player_death_sfx"],
        ),
    )


def _truncate_function_for_ctx(fn: FunctionInput, max_code_chars: int) -> FunctionInput:
    """Trim decompiled function code head+tail while keeping accesses and graph metadata."""
    if len(fn.code) <= max_code_chars:
        return fn
    if max_code_chars <= 0:
        return fn.model_copy(update={"code": "/* truncated for context budget */"})
    head_len = int(max_code_chars * 0.65)
    tail_len = max(0, max_code_chars - head_len)
    trimmed = fn.code[:head_len] + "\n/* ... truncated middle for context budget ... */\n"
    if tail_len:
        trimmed += fn.code[-tail_len:]
    return fn.model_copy(update={"code": trimmed})


class LlamaServerBackend:
    """HTTP client targeting llama-server (/v1/chat/completions) with LFM3 + llguidance."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        model: str = "LFM3-1.7B",
        timeout_s: float = 300.0,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        max_code_chars: int = 12000,
        prompt_version: str = "auto",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_code_chars = max_code_chars
        self.prompt_version = prompt_version
        self.session = requests.Session()
        adapter = HTTPAdapter(pool_connections=64, pool_maxsize=64)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

    def _effective_prompt_version(self) -> str:
        if self.prompt_version == "v2":
            return "v2"
        if self.prompt_version == "v1":
            return "v1"
        return "v2" if "v2" in self.model.lower() else "v1"

    def infer_one(self, fn: FunctionInput) -> InferenceResult:
        t0 = time.perf_counter()
        dynamic_schema = build_dynamic_json_schema(fn)
        est_max_tok = max(self.max_tokens, min(12288, 512 + len(fn.accesses) * 40))
        init_code = min(self.max_code_chars, 4000) if len(fn.accesses) > 80 else self.max_code_chars
        mid_code = min(init_code, 1500)
        attempts: list[tuple[int, int]] = [(init_code, est_max_tok)]
        for pair in ((mid_code, max(est_max_tok, 6144)), (0, max(est_max_tok, 10240))):
            if pair not in attempts:
                attempts.append(pair)

        use_v2 = self._effective_prompt_version() == "v2"
        data: dict[str, Any] | None = None
        for idx, (budget, req_max_tokens) in enumerate(attempts):
            prompt_fn = _truncate_function_for_ctx(fn, budget)
            if use_v2:
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT_V2},
                    {
                        "role": "user",
                        "content": format_function_prompt(prompt_fn, include_hints=True),
                    },
                ]
            else:
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": ONE_SHOT_USER},
                    {"role": "assistant", "content": ONE_SHOT_ASSISTANT},
                    {"role": "user", "content": format_function_prompt(prompt_fn)},
                ]
            payload = {
                "model": self.model,
                "messages": messages,
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "typepatch",
                        "strict": True,
                        "schema": dynamic_schema,
                    },
                },
                "cache_prompt": True,
                "temperature": self.temperature,
                "max_tokens": req_max_tokens,
                "logprobs": True,
                "top_logprobs": 5,
            }

            resp = self.session.post(
                f"{self.base_url}/v1/chat/completions",
                json=payload,
                timeout=self.timeout_s,
            )
            if (
                resp.status_code == 400
                and idx + 1 < len(attempts)
                and "context" in resp.text.lower()
            ):
                continue
            resp.raise_for_status()
            cand = resp.json()
            choices = cand.get("choices") or []
            if choices and choices[0].get("finish_reason") == "length" and idx + 1 < len(attempts):
                continue
            data = cand
            break
        assert data is not None
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"llama-server returned no choices for {fn.addr}: {data}")

        choice = choices[0]
        raw_content = choice.get("message", {}).get("content", "")
        raw_json = _strip_think_prefix(raw_content)
        mean_logprob = _extract_mean_logprob(choice)
        logprobs_dict = choice.get("logprobs")
        logprobs_content = (
            logprobs_dict.get("content") if isinstance(logprobs_dict, dict) else None
        )
        fc_mean_lp, fc_min_mg, field_confs = extract_free_choice_logprobs(
            raw_json, logprobs_content
        )
        latency_s = time.perf_counter() - t0

        errors: list[str] = []
        try:
            parsed_obj = json.loads(raw_json)
            jsonschema.validate(instance=parsed_obj, schema=dynamic_schema)
            patch = TypePatchOutput.model_validate(parsed_obj)
            errors.extend(validate_patch(fn, patch))
        except Exception as exc:
            errors.append(f"Parse/schema failure: {exc}")
            # Return a minimal schema-compliant fallback patch so downstream stitching stays safe,
            # while preserving validation_errors for auditing.
            patch = HeuristicBaselineBackend().infer_one(fn).patch

        return InferenceResult(
            patch=patch,
            raw_json=raw_json,
            mean_logprob=mean_logprob,
            free_choice_mean_logprob=fc_mean_lp,
            free_choice_min_margin=fc_min_mg,
            field_confidences=field_confs,
            latency_s=latency_s,
            validation_errors=errors,
        )

    def infer_batch(self, fns: list[FunctionInput], max_workers: int = 8) -> list[InferenceResult]:
        if not fns:
            return []
        workers = max(1, min(max_workers, len(fns)))
        if workers == 1:
            return [self.infer_one(fn) for fn in fns]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(self.infer_one, fns))

    def run_canary(self) -> dict[str, Any]:
        canary_fn = make_canary_function()
        try:
            res = self.infer_one(canary_fn)
        except Exception as exc:
            return {
                "ok": False,
                "server": self.base_url,
                "model": self.model,
                "error": str(exc),
                "hint": (
                    "Ensure llama-server is running with --jinja. On Intel Arc B580 Vulkan, "
                    "if cooperative matrix causes crashes or garbled JSON, restart with "
                    "GGML_VK_DISABLE_COOPMAT=1."
                ),
            }

        has_non_ascii_garbage = any(ord(ch) > 127 for ch in res.raw_json)
        ok = (
            len(res.validation_errors) == 0
            and len(res.patch.structs) > 0
            and not has_non_ascii_garbage
        )
        report: dict[str, Any] = {
            "ok": ok,
            "server": self.base_url,
            "model": self.model,
            "latency_s": round(res.latency_s, 3),
            "mean_logprob": res.mean_logprob,
            "validation_errors": res.validation_errors,
            "structs_recovered": [sp.name for sp in res.patch.structs],
            "raw_json": res.raw_json,
        }
        if not ok:
            report["hint"] = (
                "Canary output failed validation or looked garbled. On Intel Arc B580 "
                "(anv Vulkan), restart llama-server with GGML_VK_DISABLE_COOPMAT=1 or "
                "switch to OpenVINO GenAI."
            )
        return report


def _default_cc(abi: str, arch: str, bitness: int = 64, has_this: bool = False) -> str:
    low_abi = abi.lower()
    if "msvc" in low_abi:
        if bitness == 32:
            return "__thiscall" if has_this else "__cdecl"
        return "__fastcall"
    if "arm64" in arch.lower() or "aarch64" in arch.lower() or "aapcs64" in low_abi:
        return "__aapcs64"
    if "arm32" in arch.lower() or "eabi" in low_abi or "aapcs" in low_abi:
        return "__aapcs"
    if "mips32" in arch.lower() or "o32" in low_abi:
        return "__o32"
    if "mips64" in arch.lower() or "n64" in low_abi:
        return "__n64"
    return "__sysv"


def _map_raw_type(raw_type: str, size: int) -> str:
    low = raw_type.strip().lower()
    if low in RAW_TYPE_TO_C:
        return RAW_TYPE_TO_C[low]
    if "*" in low:
        return "void*"
    if size == 1:
        return "uint8_t"
    if size == 2:
        return "uint16_t"
    if size == 4:
        return "uint32_t"
    if size == 8:
        return "uint64_t"
    return "uint8_t"


def _infer_struct_hint(fn: FunctionInput, base: str) -> str:
    corpus = " ".join([*fn.graph.strings, *fn.graph.callees, fn.name]).lower()
    if any(k in corpus for k in ("player", "health", "damage", "heal", "death")):
        return "Player"
    if any(k in corpus for k in ("inventory", "bag", "backpack", "slot")):
        return "Inventory"
    if any(k in corpus for k in ("weapon", "ammo", "equip", "sword", "gun")):
        return "Weapon"
    if any(k in corpus for k in ("entity", "actor", "tick", "spawn")):
        return "Entity"
    if any(k in corpus for k in ("node", "next", "list")):
        return "Node"
    if any(k in corpus for k in ("vec3", "position", "pos")):
        return "Vec3"
    if "vtable_slot_call" in fn.flags and base == (fn.params[0] if fn.params else ""):
        return "Object"
    return "unknown"


class HeuristicBaselineBackend:
    """Offline deterministic baseline backend for 0-GPU CI, testing, and fallback."""

    def infer_one(self, fn: FunctionInput) -> InferenceResult:
        t0 = time.perf_counter()
        ptr_bytes = fn.bitness // 8
        by_base: dict[str, list[AccessEntry]] = defaultdict(list)
        for acc in fn.accesses:
            by_base[acc.base].append(acc)

        # Detect simple pointer-chasing in code like `v0 = *(u64 *)(p0 + 0x28)`
        # followed by accesses on `v0` -> treat p0 + 0x28 as `kind="ptr"`.
        ptr_deref_re = re.compile(
            r"\b([pv]\d+)\s*=\s*(?:\([^)]+\)\s*)?\*\([^)]+\*\)\(\s*([pv]\d+)\s*\+\s*(0x[0-9a-fA-F]+|\d+)\s*\)"
        )
        linked_targets: dict[tuple[str, int], str] = {}
        for m in ptr_deref_re.finditer(fn.code):
            dst_var, src_base, raw_off = m.group(1), m.group(2), m.group(3)
            off_val = int(raw_off, 16) if raw_off.lower().startswith("0x") else int(raw_off, 10)
            if dst_var in by_base:
                target_hint = _infer_struct_hint(fn, dst_var)
                linked_targets[(src_base, off_val)] = (
                    f"{dst_var}_Target" if target_hint == "unknown" else target_hint
                )

        clue_bearing = has_semantic_clues(fn)
        struct_patches: list[StructPatch] = []
        base_to_struct_name: dict[str, str] = {}
        used_hints: set[str] = set()
        for idx, base in enumerate(sorted(by_base)):
            raw_hint = _infer_struct_hint(fn, base) if clue_bearing else "unknown"
            if raw_hint != "unknown" and raw_hint not in used_hints:
                struct_name = raw_hint
                used_hints.add(raw_hint)
            else:
                struct_name = auto_struct_name(fn.addr, idx)

            # Deduplicate per offset; allow observed -O2 overlaps through so
            # stitcher/union_find.py resolves interval conflicts deterministically.
            by_off: dict[int, AccessEntry] = {}
            for acc in by_base[base]:
                prev = by_off.get(acc.offset)
                if prev is None or acc.size > prev.size:
                    by_off[acc.offset] = acc

            fields: list[StructField] = []
            for off in sorted(by_off):
                acc = by_off[off]
                if (
                    off == 0
                    and acc.size == ptr_bytes
                    and "vtable_slot_call" in fn.flags
                    and (not fn.params or base == fn.params[0])
                ):
                    fields.append(
                        StructField(
                            off="0x0",
                            sz=ptr_bytes,
                            kind="vtbl",
                            ty="void**",
                            ptr_to=None,
                            arr=1,
                        )
                    )
                elif (base, off) in linked_targets and acc.size == ptr_bytes:
                    target = linked_targets[(base, off)]
                    if target == struct_name or target in used_hints:
                        target = f"{base}_{off:x}_Target"
                    fields.append(
                        StructField(
                            off=acc.hex_offset,
                            sz=ptr_bytes,
                            kind="ptr",
                            ty=f"{target}*",
                            ptr_to=target,
                            arr=1,
                        )
                    )
                else:
                    c_ty = _map_raw_type(acc.raw_type, acc.size)
                    fields.append(
                        StructField(
                            off=acc.hex_offset,
                            sz=acc.size,
                            kind="data",
                            ty=c_ty,
                            ptr_to=None,
                            arr=1,
                        )
                    )

            base_to_struct_name[base] = struct_name
            struct_patches.append(StructPatch(base=base, name=struct_name, fields=fields))

        param_types: list[ParamType] = []
        has_fmt_str = any("%s" in s for s in fn.graph.strings) or bool(
            re.search(r'"[^"]*%s[^"]*"', fn.code)
        )
        has_print_callee = any(
            k in " ".join(fn.graph.callees).lower()
            for k in ("printf", "puts", "fputs", "snprintf", "vprintf")
        )
        for p in fn.params:
            if p in base_to_struct_name:
                param_types.append(ParamType(id=p, ty=f"{base_to_struct_name[p]}*"))
            else:
                # Infer simple type from function signature header in fn.code
                m = re.search(
                    rf"\b(f32|f64|float|double|u64|u32|u16|u8|i64|i32|i16|i8|int|void\*)\s+{re.escape(p)}\b",
                    fn.code,
                )
                raw_p_ty = m.group(1) if m else ""
                if (
                    has_fmt_str
                    and has_print_callee
                    and raw_p_ty in {"u64", "void*", "long", ""}
                    and re.search(
                        rf"(?:printf|puts|fputs|snprintf)[^\n;]*\b{re.escape(p)}\b", fn.code
                    )
                ):
                    ty = "char*"
                else:
                    ty = (
                        _map_raw_type(raw_p_ty, 4)
                        if raw_p_ty
                        else ("uint64_t" if fn.bitness == 64 else "uint32_t")
                    )
                param_types.append(ParamType(id=p, ty=ty))

        local_types: list[LocalType] = []
        for loc in fn.locals_:
            if loc in base_to_struct_name:
                local_types.append(LocalType(id=loc, ty=f"{base_to_struct_name[loc]}*"))

        has_this = bool(fn.params and fn.params[0] in base_to_struct_name)
        names: list[NameEntry] = []
        if clue_bearing:
            names.append(NameEntry(id="fn", name="unknown"))
            for p in fn.params:
                names.append(
                    NameEntry(id=p, name="this" if (has_this and p == fn.params[0]) else "unknown")
                )
            for loc in fn.locals_:
                if loc in base_to_struct_name:
                    names.append(NameEntry(id=loc, name="unknown"))
            seen_offs: set[str] = set()
            for acc in sorted(fn.accesses, key=lambda a: (a.offset, a.base)):
                hx = acc.hex_offset
                if hx not in seen_offs:
                    seen_offs.add(hx)
                    names.append(
                        NameEntry(
                            id=hx,
                            name="vptr"
                            if (hx == "0x0" and "vtable_slot_call" in fn.flags)
                            else "unknown",
                        )
                    )

        ret_match = re.match(
            r"^\s*([A-Za-z_][A-Za-z0-9_\s\*]*?)\s+[A-Za-z_][A-Za-z0-9_]*\s*\(", fn.code
        )
        ret_raw = ret_match.group(1).strip() if ret_match else "void"
        ret_ty = "void" if ret_raw == "void" else _map_raw_type(ret_raw, 4)

        patch = TypePatchOutput(
            sig=FunctionSignature(
                ret=ret_ty,
                cc=_default_cc(fn.abi, fn.arch, bitness=fn.bitness, has_this=has_this),
                has_this=has_this,
                params=param_types,
            ),
            locals=local_types,
            structs=struct_patches,
            names=names,
        )
        raw_json = patch.model_dump_json()
        schema = build_dynamic_json_schema(fn)
        jsonschema.validate(instance=json.loads(raw_json), schema=schema)
        errors = validate_patch(fn, patch)

        return InferenceResult(
            patch=patch,
            raw_json=raw_json,
            mean_logprob=None,
            latency_s=time.perf_counter() - t0,
            validation_errors=errors,
        )

    def infer_batch(self, fns: list[FunctionInput], max_workers: int = 8) -> list[InferenceResult]:
        return [self.infer_one(fn) for fn in fns]

    def run_canary(self) -> dict[str, Any]:
        canary_fn = make_canary_function()
        res = self.infer_one(canary_fn)
        return {
            "ok": len(res.validation_errors) == 0 and len(res.patch.structs) > 0,
            "backend": "heuristic",
            "latency_s": round(res.latency_s, 4),
            "validation_errors": res.validation_errors,
            "structs_recovered": [sp.name for sp in res.patch.structs],
            "raw_json": res.raw_json,
        }
