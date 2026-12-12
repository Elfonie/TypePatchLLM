"""Local HTTP daemon exposing /health and /analyze_binary for Ghidra TypePatchLive."""

from __future__ import annotations

import json
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from serving.client import InferenceResult, TypePatchBackend
from serving.go_guard import detect_go_in_payload
from serving.schema import BinaryPatchPlan, FunctionInput
from stitcher.interprocedural import propagate_interprocedural
from stitcher.union_find import stitch_binary


def analyze_extracted_payload(
    payload: dict[str, Any],
    backend: TypePatchBackend,
    max_workers: int = 8,
    confidence_threshold: float = 0.0,
    two_pass: bool = True,
) -> tuple[BinaryPatchPlan, dict[str, InferenceResult]]:
    """Run per-function inference and cross-function Union-Find stitching."""
    raw_funcs = payload.get("functions") or []
    functions = [FunctionInput.model_validate(item) for item in raw_funcs]

    t0 = time.perf_counter()
    results_list = backend.infer_batch(functions, max_workers=max_workers)
    wall_s = max(time.perf_counter() - t0, 1e-6)

    results_by_addr: dict[str, InferenceResult] = {}
    for fn, res in zip(functions, results_list, strict=True):
        results_by_addr[fn.addr] = res

    arch = str(payload.get("arch") or (functions[0].arch if functions else "x64"))
    abi = str(payload.get("abi") or (functions[0].abi if functions else "sysv"))
    bitness = int(payload.get("bitness") or (functions[0].bitness if functions else 64))

    plan = stitch_binary(
        functions=functions,
        results=results_by_addr,
        arch=arch,
        abi=abi,
        bitness=bitness,
        confidence_threshold=confidence_threshold,
    )
    if two_pass and len(functions) > 1:
        plan, results_by_addr = propagate_interprocedural(
            functions=functions,
            results_by_addr=results_by_addr,
            plan=plan,
            arch=arch,
            abi=abi,
            bitness=bitness,
            confidence_threshold=confidence_threshold,
        )
    plan.diagnostics["inference_wall_s"] = round(wall_s, 4)
    plan.diagnostics["throughput_fn_per_s"] = (
        round(len(functions) / wall_s, 2) if functions else 0.0
    )
    return plan, results_by_addr


def analyze_single_function_payload(
    payload: dict[str, Any],
    backend: TypePatchBackend,
    confidence_threshold: float = 0.0,
) -> tuple[BinaryPatchPlan, InferenceResult]:
    """Run fast single-function inference + stitch plan for /analyze_function."""
    fn_raw = payload.get("function") if "function" in payload else payload
    fn = FunctionInput.model_validate(fn_raw)
    t0 = time.perf_counter()
    res = backend.infer_one(fn)
    wall_s = max(time.perf_counter() - t0, 1e-6)

    arch = str(payload.get("arch") or fn.arch)
    abi = str(payload.get("abi") or fn.abi)
    bitness = int(payload.get("bitness") or fn.bitness)
    plan = stitch_binary(
        functions=[fn],
        results={fn.addr: res},
        arch=arch,
        abi=abi,
        bitness=bitness,
        confidence_threshold=confidence_threshold,
    )
    plan.diagnostics["inference_wall_s"] = round(wall_s, 4)
    plan.diagnostics["throughput_fn_per_s"] = round(1.0 / wall_s, 2)
    return plan, res


def make_daemon_server(
    host: str,
    port: int,
    backend: TypePatchBackend,
    max_workers: int = 8,
    confidence_threshold: float = 0.0,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to host:port."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/") == "/health":
                canary = backend.run_canary()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok" if canary.get("ok") else "degraded",
                        "backend": type(backend).__name__,
                        "canary": canary,
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            endpoint = self.path.rstrip("/")
            if endpoint not in {"/analyze_binary", "/analyze_function"}:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint {self.path}"})
                return
            try:
                content_len = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(content_len)
                payload = json.loads(raw_body.decode("utf-8"))
                if endpoint == "/analyze_function":
                    plan, _ = analyze_single_function_payload(
                        payload=payload,
                        backend=backend,
                        confidence_threshold=confidence_threshold,
                    )
                else:
                    if not payload.get("force"):
                        go_check = detect_go_in_payload(payload)
                        if go_check.is_go:
                            self._send_json(
                                HTTPStatus.UNPROCESSABLE_ENTITY,
                                {
                                    "error": go_check.message,
                                    "is_go": True,
                                    "indicators": go_check.indicators,
                                },
                            )
                            return
                    plan, _ = analyze_extracted_payload(
                        payload=payload,
                        backend=backend,
                        max_workers=max_workers,
                        confidence_threshold=confidence_threshold,
                    )
                self._send_json(HTTPStatus.OK, plan.model_dump(mode="json"))
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    return ThreadingHTTPServer((host, port), Handler)
