"""Fair multi-model head-to-head bake-off runner, telemetry collector, and scorer."""

from __future__ import annotations

import hashlib
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import jsonschema
import requests
from pydantic import BaseModel, Field
from requests.adapters import HTTPAdapter

from eval.benchmark import _strip_internal_counts, aggregate_split_scores
from eval.scorer import _validate_patch_c_syntax, score_benchmark_split
from serving.client import (
    _extract_mean_logprob,
    _strip_think_prefix,
    _truncate_function_for_ctx,
    extract_free_choice_logprobs,
)
from serving.schema import (
    ONE_SHOT_ASSISTANT,
    ONE_SHOT_USER,
    SYSTEM_PROMPT,
    FunctionInput,
    FunctionSignature,
    TypePatchOutput,
    build_dynamic_json_schema,
    format_function_prompt,
    validate_patch,
)
from stitcher.interprocedural import propagate_interprocedural
from stitcher.union_find import stitch_binary

# Fair baseline system prompt for general-purpose models (no TypePatch fine-tuning).
BASELINE_SYSTEM_PROMPT = (
    "You are a C/C++ reverse-engineering static-analysis engine.\n"
    "Given one stripped decompiled function (<|meta|>, <|code|>, <|access|>, <|graph|>) ended "
    "by <|json|>, infer its function signature, recovered local pointer types, recovered struct "
    "layouts, and semantic symbol names.\n"
    "Output ONLY one compact single-line JSON object matching this exact contract "
    "(no markdown, no prose):\n\n"
    "Top-level JSON keys (required, exact):\n"
    '- "sig": {"ret": "<C type>", "cc": "<ABI calling conv>", "has_this": <bool>, '
    '"params": [{"id": "<param>", "ty": "<C type>"}]}\n'
    '- "locals": [{"id": "<local_var>", "ty": "<StructName>*"}]\n'
    '- "structs": [{"base": "<var>", "name": "<StructName>", "fields": ['
    '{"off": "0x...", "sz": <int>, "kind": "data"|"ptr"|"vtbl", '
    '"ty": "<C type>", "ptr_to": "<StructName>"|null, "arr": <int>=1}]}]\n'
    '- "names": [{"id": "fn"|"<var>"|"0x<hex>", "name": "<identifier>"}]\n\n'
    "Strict invariants:\n"
    "1. Coverage: Every base pointer listed in <|access|> MUST appear once in structs[] with "
    "all observed lowercase hex offsets (and ONLY offsets present in <|access|> for that base). "
    'Each struct base param needs ty="<StructName>*" in sig.params; each struct base local '
    'must appear in locals[] as ty="<StructName>*" (never emit locals absent from <|access|>).\n'
    "2. C types: Use standard C spellings (void, bool, char*, int32_t, uint32_t, int64_t, "
    "uint64_t, float, double, void*, void**). Never output Ghidra raw spellings "
    "(f32, u64*, undefined8, code **).\n"
    "3. Field kinds:\n"
    '   - kind="vtbl": ONLY for vtable pointer slots (typically +0x0) used in indirect calls '
    'like (**(code **)(*p0 + ...))(), with sz=<ptr_bytes> (8 on 64-bit), ty="void**", '
    "ptr_to=null.\n"
    '   - kind="ptr": ONLY when an 8-byte (4-byte on 32-bit) field is clearly dereferenced '
    'as a pointer or passed/returned as a struct/data pointer; set sz=<ptr_bytes>, '
    'ty="<Target>*" (or "void*"), ptr_to="<Target>" (or null if unknown/void*).\n'
    '   - kind="data": for scalars (int32_t, float, double, bool, uint64_t, ...) and '
    "unobservable 8-byte fields, with ptr_to=null.\n"
    '4. Calling convention sig.cc: "__sysv" for x64 SysV ELF, "__fastcall" for x64 MSVC PE, '
    '"__aapcs64" for arm64.\n'
    "5. Conservative naming: Only assign descriptive domain struct/function names when strings "
    'or informative callees justify them. When clue-free, use AutoStruct_<addr>_<idx> '
    '(or "unknown") and names: []; never invent offsets or overlap field byte ranges.'
)

# Verified non-overlapping 1-shot example drawn from tools/sft_dataset_cooldown/train.jsonl
# (repo=recast, abi=msvc, opt=O2, addr=0x14005ad70, sha256=64843efcfd22dcba...)
BASELINE_ONE_SHOT_USER = (
    "<|meta|> arch=x64 abi=msvc bitness=64\n"
    "<|code|>\n"
    "void fn_14005ad70(longlong *p0,longlong p1)\n"
    "\n"
    "{\n"
    "  longlong v2;\n"
    "  longlong v3;\n"
    "  longlong v4;\n"
    "  int v1;\n"
    "  f32 v0;\n"
    "  \n"
    "  v0 = *(f32 *)(*(longlong *)(p1 + 8) + 0x60);\n"
    "  (**(code **)(*p0 + 0x18))(p0,1,0x3f800000);\n"
    "  v3 = *(longlong *)(p1 + 8);\n"
    "  if (0 < *(int *)(v3 + 0x30)) {\n"
    "    v1 = 0;\n"
    "    v0 = 1.0 / v0;\n"
    "    do {\n"
    "      v2 = *(longlong *)(p1 + 0x40);\n"
    "      v4 = (longlong)v1;\n"
    "      if (-1 < *(int *)(v2 + 0xc + v4 * 0x10)) {\n"
    "        thunk_FUN_140057ad0(p0,(f32)*(u16 *)(v2 + v4 * 0x10) * v0 +\n"
    "                                    *(f32 *)(v3 + 0x48),\n"
    "                            (f32)*(u16 *)(v2 + 2 + v4 * 0x10) * v0 +\n"
    "                            *(f32 *)(v3 + 0x4c),\n"
    "                            (f32)*(u16 *)(v2 + 4 + v4 * 0x10) * v0 +\n"
    "                            *(f32 *)(v3 + 0x50),\n"
    "                            (f32)*(u16 *)(v2 + 6 + v4 * 0x10) * v0 +\n"
    "                            *(f32 *)(v3 + 0x48),\n"
    "                            (f32)*(u16 *)(v2 + 8 + v4 * 0x10) * v0 +\n"
    "                            *(f32 *)(v3 + 0x4c),\n"
    "                            (f32)*(u16 *)(v2 + 10 + v4 * 0x10) * v0 +\n"
    "                            *(f32 *)(v3 + 0x50),0x80ffffff);\n"
    "      }\n"
    "      v3 = *(longlong *)(p1 + 8);\n"
    "      v1 = v1 + 1;\n"
    "    } while (v1 < *(int *)(v3 + 0x30));\n"
    "  }\n"
    "  (**(code **)(*p0 + 0x40))(p0);\n"
    "  return;\n"
    "}\n"
    "<|access|>\n"
    "p0: +0x0 (8B u64, R)\n"
    "p1: +0x8 (8B u64, R), +0x40 (8B u64, R)\n"
    "v3: +0x30 (4B u32, R), +0x48 (4B f32, R), +0x4c (4B f32, R), +0x50 (4B f32, R)\n"
    "flags: vtable_slot_call, has_loop, uses_float\n"
    "<|graph|>\n"
    "callers: none\n"
    "callees: FUN_140057ad0\n"
    "strings: none\n"
    "<|json|>"
)

BASELINE_ONE_SHOT_ASSISTANT = (
    '{"sig":{"ret":"void","cc":"__fastcall","has_this":false,'
    '"params":[{"id":"p0","ty":"AutoStruct_14005ad70_0*"},{"id":"p1","ty":"AutoStruct_14005ad70_1*"}]},'
    '"locals":[{"id":"v3","ty":"AutoStruct_14005ad70_2*"}],'
    '"structs":['
    '{"base":"p0","name":"AutoStruct_14005ad70_0","fields":['
    '{"off":"0x0","sz":8,"kind":"vtbl","ty":"void**","ptr_to":null,"arr":1}]},'
    '{"base":"p1","name":"AutoStruct_14005ad70_1","fields":['
    '{"off":"0x8","sz":8,"kind":"ptr","ty":"AutoStruct_14005ad70_2*","ptr_to":"AutoStruct_14005ad70_2","arr":1},'
    '{"off":"0x40","sz":8,"kind":"ptr","ty":"void*","ptr_to":null,"arr":1}]},'
    '{"base":"v3","name":"AutoStruct_14005ad70_2","fields":['
    '{"off":"0x30","sz":4,"kind":"data","ty":"int32_t","ptr_to":null,"arr":1},'
    '{"off":"0x48","sz":4,"kind":"data","ty":"float","ptr_to":null,"arr":1},'
    '{"off":"0x4c","sz":4,"kind":"data","ty":"float","ptr_to":null,"arr":1},'
    '{"off":"0x50","sz":4,"kind":"data","ty":"float","ptr_to":null,"arr":1}]}'
    '],"names":[]}'
)


class BakeoffCallRecord(BaseModel):
    """Per-function call & token telemetry for a bake-off run."""

    addr: str
    split: str = ""
    latency_s: float = 0.0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    finish_reason: str = ""
    raw_json_valid: bool = False
    schema_valid: bool = False
    clean_apply: bool = False
    validation_errors: list[str] = Field(default_factory=list)
    reasoning_excerpt: str = ""
    raw_content_len: int = 0
    attempts: int = 1


def verify_one_shot_zero_overlap(bench_dir: Path) -> str:
    """Hash the 1-shot example code and assert zero overlap with heldout benchmark functions."""
    manifest = json.loads((bench_dir / "manifest.json").read_text(encoding="utf-8"))
    held_hashes: set[str] = set()
    for sp in manifest.get("splits") or []:
        ext = json.loads((bench_dir / sp["extracted"]).read_text(encoding="utf-8"))
        for fn in ext.get("functions") or []:
            code = str(fn.get("code") or "").strip()
            held_hashes.add(hashlib.sha256(code.encode("utf-8")).hexdigest())

    demo_code = BASELINE_ONE_SHOT_USER.split("<|code|>\n", 1)[1].split("\n<|access|>", 1)[0].strip()
    demo_hash = hashlib.sha256(demo_code.encode("utf-8")).hexdigest()
    if demo_hash in held_hashes:
        raise AssertionError(f"BASELINE_ONE_SHOT_USER overlaps with {bench_dir}: {demo_hash}")
    return demo_hash


def extract_think_segment(text: str) -> tuple[str, str]:
    """Separate `<think>...</think>` or prompt-opened `</think>` reasoning from visible output."""
    s = text.strip()
    if "<think>" in s and "</think>" in s:
        start = s.find("<think>") + len("<think>")
        end = s.find("</think>", start)
        if end >= 0:
            reasoning = s[start:end].strip()
            rest = (s[: s.find("<think>")] + "\n" + s[end + len("</think>") :]).strip()
            return reasoning, rest
    if "<think>" not in s and "</think>" in s:
        end = s.find("</think>")
        return s[:end].strip(), s[end + len("</think>") :].strip()
    if s.startswith("<think>") and "</think>" not in s:
        # Truncated thinking block with no closing tag.
        return s[len("<think>") :].strip(), ""
    return "", s


def extract_json_object(text: str) -> str:
    """Extract the most likely top-level TypePatch JSON object from model content."""
    _, visible = extract_think_segment(text)
    stripped = _strip_think_prefix(visible)
    if not stripped:
        return ""

    # Fast path: already a clean single JSON object.
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return stripped
    except Exception:
        pass

    # Balanced brace scanner respecting strings and escapes.
    candidates: list[str] = []
    n = len(stripped)
    i = 0
    while i < n:
        if stripped[i] == "{":
            depth = 0
            in_str = False
            esc = False
            j = i
            while j < n:
                ch = stripped[j]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            candidates.append(stripped[i : j + 1])
                            i = j
                            break
                j += 1
        i += 1

    # Prefer the last valid dict containing "structs" or "sig".
    best_any: str | None = None
    for cand in reversed(candidates):
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if isinstance(obj, dict):
            if "structs" in obj and "sig" in obj:
                return cand
            if best_any is None:
                best_any = cand
    return best_any if best_any is not None else stripped


def _empty_fallback_patch(fn: FunctionInput) -> TypePatchOutput:
    """Return an empty no-credit patch on parse failure (never heuristic inference)."""
    return TypePatchOutput(
        sig=FunctionSignature(ret="void", cc="unknown", has_this=False, params=[]),
        locals=[],
        structs=[],
        names=[],
    )


class BakeoffLlamaBackend:
    """Configurable OpenAI-compatible llama-server client with full telemetry tracking."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        model: str = "model",
        prompt_mode: str = "baseline",
        use_grammar: bool = True,
        temperature: float = 0.0,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        presence_penalty: float | None = None,
        max_tokens: int = 4096,
        timeout_s: float = 300.0,
        max_code_chars: int = 12000,
        chat_template_kwargs: dict[str, Any] | None = None,
        top_level_reasoning_effort: str | None = None,
        request_logprobs: bool = True,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.prompt_mode = prompt_mode
        self.use_grammar = use_grammar
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.min_p = min_p
        self.presence_penalty = presence_penalty
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.max_code_chars = max_code_chars
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        self.top_level_reasoning_effort = top_level_reasoning_effort
        self.request_logprobs = request_logprobs
        self.session = requests.Session()
        adapter = HTTPAdapter(pool_connections=64, pool_maxsize=64)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)
        self.telemetry_by_addr: dict[str, BakeoffCallRecord] = {}

    def _count_tokens_fallback(self, text: str) -> int:
        if not text:
            return 0
        try:
            resp = self.session.post(
                f"{self.base_url}/tokenize",
                json={"content": text},
                timeout=15.0,
            )
            if resp.status_code == 200:
                toks = resp.json().get("tokens")
                if isinstance(toks, list):
                    return len(toks)
        except Exception:
            pass
        return max(1, len(text) // 4)

    def _build_messages(self, fn: FunctionInput) -> list[dict[str, str]]:
        if self.prompt_mode == "typepatch":
            return [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": ONE_SHOT_USER},
                {"role": "assistant", "content": ONE_SHOT_ASSISTANT},
                {"role": "user", "content": format_function_prompt(fn)},
            ]
        return [
            {"role": "system", "content": BASELINE_SYSTEM_PROMPT},
            {"role": "user", "content": BASELINE_ONE_SHOT_USER},
            {"role": "assistant", "content": BASELINE_ONE_SHOT_ASSISTANT},
            {"role": "user", "content": format_function_prompt(fn)},
        ]

    def infer_one(self, fn: FunctionInput) -> Any:
        from serving.client import InferenceResult

        t0 = time.perf_counter()
        dynamic_schema = build_dynamic_json_schema(fn)
        est_max_tok = max(self.max_tokens, min(12288, 512 + len(fn.accesses) * 40))
        init_code = min(self.max_code_chars, 4000) if len(fn.accesses) > 80 else self.max_code_chars
        mid_code = min(init_code, 1500)
        attempts: list[tuple[int, int]] = [(init_code, est_max_tok)]
        for pair in ((mid_code, max(est_max_tok, 6144)), (0, max(est_max_tok, 10240))):
            if pair not in attempts:
                attempts.append(pair)

        data: dict[str, Any] | None = None
        total_completion_toks = 0
        total_reasoning_toks = 0
        n_attempts = 0
        for idx, (budget, req_max_tokens) in enumerate(attempts):
            n_attempts = idx + 1
            prompt_fn = _truncate_function_for_ctx(fn, budget)
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": self._build_messages(prompt_fn),
                "temperature": self.temperature,
                "max_tokens": req_max_tokens,
            }
            if self.top_p is not None:
                payload["top_p"] = self.top_p
            if self.top_k is not None:
                payload["top_k"] = self.top_k
            if self.min_p is not None:
                payload["min_p"] = self.min_p
            if self.presence_penalty is not None:
                payload["presence_penalty"] = self.presence_penalty
            if self.chat_template_kwargs:
                payload["chat_template_kwargs"] = dict(self.chat_template_kwargs)
            if self.top_level_reasoning_effort is not None:
                payload["reasoning_effort"] = self.top_level_reasoning_effort
            if self.use_grammar:
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "typepatch",
                        "strict": True,
                        "schema": dynamic_schema,
                    },
                }
            if self.request_logprobs:
                payload["logprobs"] = True
                payload["top_logprobs"] = 5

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
            usage = cand.get("usage") or {}
            comp_t = int(usage.get("completion_tokens") or 0)
            details = usage.get("completion_tokens_details") or {}
            reas_t = int(details.get("reasoning_tokens") or 0) if isinstance(details, dict) else 0
            total_completion_toks += comp_t
            total_reasoning_toks += reas_t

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
        msg = choice.get("message") or {}
        raw_content = str(msg.get("content") or "")
        reasoning_field = str(msg.get("reasoning_content") or "")
        think_inline, visible_after_think = extract_think_segment(raw_content)
        reasoning_text = reasoning_field or think_inline

        if total_reasoning_toks == 0 and reasoning_text:
            total_reasoning_toks = self._count_tokens_fallback(reasoning_text)
        visible_toks: int | None = None
        if total_completion_toks == 0:
            if think_inline and not reasoning_field:
                total_completion_toks = self._count_tokens_fallback(raw_content)
            else:
                visible_toks = self._count_tokens_fallback(visible_after_think)
                total_completion_toks = total_reasoning_toks + visible_toks
        if total_reasoning_toks > total_completion_toks:
            if visible_toks is None:
                visible_toks = self._count_tokens_fallback(visible_after_think)
            total_completion_toks = total_reasoning_toks + visible_toks

        raw_json = extract_json_object(raw_content)
        mean_logprob = _extract_mean_logprob(choice) if self.request_logprobs else None
        logprobs_dict = choice.get("logprobs") if self.request_logprobs else None
        logprobs_content = (
            logprobs_dict.get("content") if isinstance(logprobs_dict, dict) else None
        )
        if logprobs_content and raw_json:
            fc_mean_lp, fc_min_mg, field_confs = extract_free_choice_logprobs(
                raw_json, logprobs_content
            )
        else:
            fc_mean_lp, fc_min_mg, field_confs = None, None, {}
        latency_s = time.perf_counter() - t0

        raw_json_valid = False
        schema_valid = False
        errors: list[str] = []
        patch: TypePatchOutput | None = None
        try:
            parsed_obj = json.loads(raw_json)
            if not isinstance(parsed_obj, dict):
                raise ValueError("Top-level JSON is not an object")
            raw_json_valid = True
            if self.use_grammar:
                jsonschema.validate(instance=parsed_obj, schema=dynamic_schema)
            patch = TypePatchOutput.model_validate(parsed_obj)
            schema_valid = True
            errors.extend(validate_patch(fn, patch))
            errors.extend(_validate_patch_c_syntax(patch))
        except Exception as exc:
            errors.append(f"Parse/schema failure: {exc}")
            patch = _empty_fallback_patch(fn)

        clean_apply = raw_json_valid and schema_valid and len(errors) == 0
        rec = BakeoffCallRecord(
            addr=fn.addr,
            latency_s=round(latency_s, 4),
            completion_tokens=int(total_completion_toks),
            reasoning_tokens=int(total_reasoning_toks),
            finish_reason=str(choice.get("finish_reason") or ""),
            raw_json_valid=raw_json_valid,
            schema_valid=schema_valid,
            clean_apply=clean_apply,
            validation_errors=errors,
            reasoning_excerpt=reasoning_text[:300],
            raw_content_len=len(raw_content),
            attempts=n_attempts,
        )
        self.telemetry_by_addr[fn.addr] = rec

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

    def infer_batch(self, fns: list[FunctionInput], max_workers: int = 4) -> list[Any]:
        if not fns:
            return []
        workers = max(1, min(max_workers, len(fns)))
        if workers == 1:
            return [self.infer_one(fn) for fn in fns]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(self.infer_one, fns))

    def run_canary(self) -> dict[str, Any]:
        from serving.client import make_canary_function

        res = self.infer_one(make_canary_function())
        rec = self.telemetry_by_addr.get(make_canary_function().addr)
        return {
            "ok": len(res.validation_errors) == 0,
            "latency_s": round(res.latency_s, 3),
            "validation_errors": res.validation_errors,
            "raw_json": res.raw_json,
            "completion_tokens": rec.completion_tokens if rec else 0,
            "reasoning_tokens": rec.reasoning_tokens if rec else 0,
            "raw_json_valid": rec.raw_json_valid if rec else False,
        }


def score_bakeoff_run(
    *,
    run_id: str,
    label: str,
    bench_dir: Path,
    out_dir: Path,
    results_by_split: dict[str, dict[str, Any]],
    call_records_by_split: dict[str, dict[str, BakeoffCallRecord]],
    wall_clock_s: float,
    gguf_disk_gib: float,
    peak_vram_gib: float,
    peak_ram_gib: float,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score both 1-Pass and 2-Pass over collected per-split inference results & save telemetry."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((bench_dir / "manifest.json").read_text(encoding="utf-8"))

    all_records: list[BakeoffCallRecord] = []
    for sp_map in call_records_by_split.values():
        all_records.extend(sp_map.values())

    latencies = [r.latency_s for r in all_records]
    n_fns = len(all_records)
    med_lat = statistics.median(latencies) if latencies else 0.0
    avg_comp = sum(r.completion_tokens for r in all_records) / n_fns if n_fns else 0.0
    avg_reas = sum(r.reasoning_tokens for r in all_records) / n_fns if n_fns else 0.0
    raw_json_rate = sum(1 for r in all_records if r.raw_json_valid) / n_fns if n_fns else 0.0
    schema_rate = sum(1 for r in all_records if r.schema_valid) / n_fns if n_fns else 0.0
    throughput = n_fns / max(wall_clock_s, 1e-6)

    pass_summaries: dict[str, dict[str, Any]] = {}
    for pass_name, two_pass in (("pass1", False), ("pass2", True)):
        pass_dir = out_dir / pass_name
        pass_dir.mkdir(parents=True, exist_ok=True)
        raw_split_scores: dict[str, dict[str, Any]] = {}
        clean_split_scores: dict[str, dict[str, Any]] = {}
        per_fn_all: dict[str, list[dict[str, Any]]] = {}
        per_field_all: dict[str, list[dict[str, Any]]] = {}

        for sp in manifest.get("splits") or []:
            sp_name = str(sp["name"])
            if sp_name not in results_by_split or not results_by_split[sp_name]:
                continue
            ext = json.loads((bench_dir / sp["extracted"]).read_text(encoding="utf-8"))
            gt_payload = json.loads((bench_dir / sp["ground_truth"]).read_text(encoding="utf-8"))
            rva_map = dict(sp.get("rva_map") or {})
            raw_funcs = ext.get("functions") or []
            functions_all = [FunctionInput.model_validate(item) for item in raw_funcs]
            sp_results = dict(results_by_split[sp_name])
            functions = [fn for fn in functions_all if fn.addr in sp_results]
            if not functions:
                continue

            arch = str(ext.get("arch") or functions[0].arch)
            abi = str(ext.get("abi") or functions[0].abi)
            bitness = int(ext.get("bitness") or functions[0].bitness)

            plan = stitch_binary(
                functions=functions,
                results=sp_results,
                arch=arch,
                abi=abi,
                bitness=bitness,
                confidence_threshold=0.0,
            )
            if two_pass and len(functions) > 1:
                plan, sp_results = propagate_interprocedural(
                    functions=functions,
                    results_by_addr=sp_results,
                    plan=plan,
                    arch=arch,
                    abi=abi,
                    bitness=bitness,
                    confidence_threshold=0.0,
                )

            sp_out = pass_dir / sp_name
            sp_out.mkdir(parents=True, exist_ok=True)
            (sp_out / "plan.json").write_text(
                json.dumps(plan.model_dump(mode="json"), indent=2), encoding="utf-8"
            )
            (sp_out / "raw_results.json").write_text(
                json.dumps(
                    {addr: res.model_dump(mode="json") for addr, res in sp_results.items()},
                    indent=2,
                ),
                encoding="utf-8",
            )

            sc = score_benchmark_split(
                functions=functions,
                results_by_addr=sp_results,
                gt_payload=gt_payload,
                plan=plan,
                rva_map=rva_map,
            )
            sc["throughput_fn_per_s"] = round(throughput, 2)
            raw_split_scores[sp_name] = sc
            clean_split_scores[sp_name] = _strip_internal_counts(sc)
            per_fn_all[sp_name] = sc.get("per_function") or []
            per_field_all[sp_name] = sc.get("per_field") or []

        overall = aggregate_split_scores(raw_split_scores)
        overall["inference_wall_s"] = round(wall_clock_s, 4)
        overall["throughput_fn_per_s"] = round(throughput, 2)
        payload = {
            "benchmark": manifest.get("name", bench_dir.name),
            "backend": f"{label} ({'2-Pass' if two_pass else '1-Pass'})",
            "overall": overall,
            "splits": clean_split_scores,
        }
        (pass_dir / "scores.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        (pass_dir / "per_function_scores.json").write_text(
            json.dumps(per_fn_all, indent=2), encoding="utf-8"
        )
        (pass_dir / "per_field_scores.json").write_text(
            json.dumps(per_field_all, indent=2), encoding="utf-8"
        )
        pass_summaries[pass_name] = payload

    telemetry = {
        "run_id": run_id,
        "label": label,
        "n_functions": n_fns,
        "gguf_disk_gib": round(gguf_disk_gib, 3),
        "peak_vram_gib": round(peak_vram_gib, 3),
        "peak_ram_gib": round(peak_ram_gib, 3),
        "wall_clock_s": round(wall_clock_s, 2),
        "median_latency_s": round(med_lat, 3),
        "throughput_fn_per_s": round(throughput, 2),
        "avg_completion_tokens": round(avg_comp, 1),
        "avg_reasoning_tokens": round(avg_reas, 1),
        "raw_json_validity_rate": round(raw_json_rate, 4),
        "schema_validity_rate": round(schema_rate, 4),
        "clean_apply_rate_pass1": pass_summaries["pass1"]["overall"].get("clean_apply_rate", 0.0),
        "clean_apply_rate_pass2": pass_summaries["pass2"]["overall"].get("clean_apply_rate", 0.0),
        "meta": dict(extra_meta or {}),
    }
    (out_dir / "run_telemetry.json").write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
    dumped_records = {
        sp: {a: r.model_dump(mode="json") for a, r in m.items()}
        for sp, m in call_records_by_split.items()
    }
    (out_dir / "call_records.json").write_text(
        json.dumps(dumped_records, indent=2),
        encoding="utf-8",
    )
    return {
        "telemetry": telemetry,
        "pass1": pass_summaries["pass1"],
        "pass2": pass_summaries["pass2"],
    }


def render_h100_comparison_md(
    results_root: Path,
    run_order: list[str] | None = None,
    cu_summary: dict[str, Any] | None = None,
) -> str:
    """Render one unified H100 comparison Markdown table across all runs (1-Pass & 2-Pass)."""
    order = run_order or [
        "typepatch_v1_q4_km",
        "base_lfm3_1_7b_q4_km",
        "qwen4_35b_a3b_off",
        "qwen4_35b_a3b_high",
    ]
    loaded: list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for rid in order:
        rdir = results_root / rid
        tel_p = rdir / "run_telemetry.json"
        p1_p = rdir / "pass1" / "scores.json"
        p2_p = rdir / "pass2" / "scores.json"
        if tel_p.is_file() and p1_p.is_file() and p2_p.is_file():
            loaded.append(
                (
                    rid,
                    json.loads(tel_p.read_text(encoding="utf-8")),
                    json.loads(p1_p.read_text(encoding="utf-8"))["overall"],
                    json.loads(p2_p.read_text(encoding="utf-8"))["overall"],
                )
            )

    lines = [
        "# Phase 6 — Single-Hardware Colab H100 (80 GB) 4-Way Bake-Off (`heldout_o2_cpp_200`)",
        "",
    ]
    if cu_summary:
        lines.append(
            f"- **Colab GPU:** `{cu_summary.get('gpu_name', 'NVIDIA H100 80GB')}` | "
            f"**llama.cpp:** `{cu_summary.get('llama_version', 'mainline')}` | "
            f"**Colab CUs Spent:** `{cu_summary.get('cu_spent', 'n/a')}` "
            f"(`{cu_summary.get('cu_start', 'n/a')} -> {cu_summary.get('cu_end', 'n/a')}`)"
        )
        lines.append("")

    if not loaded:
        lines.append("_No completed runs found._")
        return "\n".join(lines)

    cols: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for _, tel, o1, o2 in loaded:
        lbl = str(tel["label"])
        cols.append((f"{lbl} (1-Pass)", tel, o1))
        cols.append((f"{lbl} (2-Pass)", tel, o2))

    header = "| Metric | " + " | ".join(c[0] for c in cols) + " |"
    sep = "| --- | " + " | ".join("---:" for _ in cols) + " |"
    lines.extend([header, sep])

    def _pct(v: Any) -> str:
        return f"{float(v) * 100:.1f}%" if isinstance(v, (int, float)) else "n/a"

    def _f2(v: Any) -> str:
        return f"{float(v):.2f}" if isinstance(v, (int, float)) else "n/a"

    def _f1(v: Any) -> str:
        return f"{float(v):.1f}" if isinstance(v, (int, float)) else "n/a"

    rows: list[tuple[str, Any]] = [
        ("Evaluated Functions", lambda t, o: f"{t.get('n_functions', 0)}"),
        ("GGUF Disk Size (GiB)", lambda t, o: _f2(t.get("gguf_disk_gib"))),
        ("Peak VRAM (GiB)", lambda t, o: _f2(t.get("peak_vram_gib"))),
        ("Peak Host RAM (GiB)", lambda t, o: _f2(t.get("peak_ram_gib"))),
        ("Wall-Clock Time (s)", lambda t, o: _f1(t.get("wall_clock_s"))),
        ("Median Latency (s/fn)", lambda t, o: _f2(t.get("median_latency_s"))),
        ("Throughput (fn/s @ -np 4)", lambda t, o: _f2(t.get("throughput_fn_per_s"))),
        ("Avg Completion Tokens/fn", lambda t, o: _f1(t.get("avg_completion_tokens"))),
        ("Avg Reasoning Tokens/fn", lambda t, o: _f1(t.get("avg_reasoning_tokens"))),
        ("Raw JSON Validity Rate", lambda t, o: _pct(t.get("raw_json_validity_rate"))),
        ("Clean Apply Rate", lambda t, o: _pct(o.get("clean_apply_rate"))),
        ("Byte-Offset F1", lambda t, o: _pct(o.get("offset_f1"))),
        ("Field Kind Acc (All)", lambda t, o: _pct(o.get("kind_acc_all"))),
        ("Field Kind Acc (Ptr-Sized)", lambda t, o: _pct(o.get("kind_acc_ptr_sized"))),
        ("Pointer Precision", lambda t, o: _pct(o.get("ptr_precision"))),
        ("Pointer Recall", lambda t, o: _pct(o.get("ptr_recall"))),
        ("Pointer F1", lambda t, o: _pct(o.get("ptr_f1"))),
        ("Vtable (+0x0) Recall", lambda t, o: _pct(o.get("vtbl_recall"))),
        ("Calling-Conv Acc", lambda t, o: _pct(o.get("sig_cc_acc"))),
        ("Field C-Type Acc (Matched)", lambda t, o: _pct(o.get("field_type_acc"))),
        ("Scalar C-Type Acc", lambda t, o: _pct(o.get("scalar_type_acc"))),
        ("Stitcher Merge F1", lambda t, o: _pct(o.get("stitch_merge_f1"))),
    ]
    for title, fn in rows:
        lines.append("| " + title + " | " + " | ".join(fn(t, o) for _, t, o in cols) + " |")
    lines.append("")
    return "\n".join(lines)
