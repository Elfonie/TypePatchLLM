"""Inference backends for TypePatch: LlamaServerBackend (LFM3-1.7B) & HeuristicBaselineBackend."""

from __future__ import annotations

import json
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
    build_dynamic_json_schema,
    format_function_prompt,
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


class InferenceResult(BaseModel):
    """Per-function inference result including validation & logprob metadata."""

    patch: TypePatchOutput
    raw_json: str
    mean_logprob: float | None = None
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


class LlamaServerBackend:
    """HTTP client targeting llama-server (/v1/chat/completions) with LFM3 + llguidance."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        model: str = "LFM3-1.7B",
        timeout_s: float = 120.0,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.session = requests.Session()
        adapter = HTTPAdapter(pool_connections=64, pool_maxsize=64)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

    def infer_one(self, fn: FunctionInput) -> InferenceResult:
        t0 = time.perf_counter()
        dynamic_schema = build_dynamic_json_schema(fn)
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": ONE_SHOT_USER},
                {"role": "assistant", "content": ONE_SHOT_ASSISTANT},
                {"role": "user", "content": format_function_prompt(fn)},
            ],
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "typepatch",
                    "strict": True,
                    "schema": dynamic_schema,
                },
            },
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "logprobs": True,
        }

        resp = self.session.post(
            f"{self.base_url}/v1/chat/completions",
            json=payload,
            timeout=self.timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"llama-server returned no choices for {fn.addr}: {data}")

        choice = choices[0]
        raw_content = choice.get("message", {}).get("content", "")
        raw_json = _strip_think_prefix(raw_content)
        mean_logprob = _extract_mean_logprob(choice)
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


def _default_cc(abi: str, arch: str) -> str:
    low_abi = abi.lower()
    if "msvc" in low_abi:
        return "__fastcall"
    if "arm64" in arch.lower() or "aarch64" in arch.lower() or "aapcs" in low_abi:
        return "__aapcs64"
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

        struct_patches: list[StructPatch] = []
        base_to_struct_name: dict[str, str] = {}
        used_hints: set[str] = set()
        for idx, base in enumerate(sorted(by_base)):
            raw_hint = _infer_struct_hint(fn, base)
            if raw_hint != "unknown" and raw_hint not in used_hints:
                struct_name = raw_hint
                used_hints.add(raw_hint)
            else:
                struct_name = f"AutoStruct_{fn.addr}_{idx}"

            # Deduplicate per offset & prevent byte-range overlaps.
            by_off: dict[int, AccessEntry] = {}
            for acc in by_base[base]:
                prev = by_off.get(acc.offset)
                if prev is None or acc.size > prev.size:
                    by_off[acc.offset] = acc

            fields: list[StructField] = []
            occupied_end = 0
            for off in sorted(by_off):
                acc = by_off[off]
                if off < occupied_end:
                    continue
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
                occupied_end = off + acc.size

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
            else:
                m = re.search(
                    rf"\b(f32|f64|float|double|u64|u32|u16|u8|i64|i32|i16|i8|int)\s+{re.escape(loc)}\b",
                    fn.code,
                )
                ty = (
                    _map_raw_type(m.group(1), 4)
                    if m
                    else ("uint64_t" if fn.bitness == 64 else "uint32_t")
                )
                local_types.append(LocalType(id=loc, ty=ty))

        has_this = bool(fn.params and fn.params[0] in base_to_struct_name)
        names: list[NameEntry] = [NameEntry(id="fn", name="unknown")]
        for p in fn.params:
            names.append(
                NameEntry(id=p, name="this" if (has_this and p == fn.params[0]) else "unknown")
            )
        for loc in fn.locals_:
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
                cc=_default_cc(fn.abi, fn.arch),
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
