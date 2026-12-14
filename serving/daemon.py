"""Local HTTP daemon exposing /health and /analyze_binary for Ghidra TypePatchLive."""

from __future__ import annotations

import inspect
import json
import threading
import time
import uuid
from collections.abc import Callable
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
    progress_callback: Callable[[int, int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[BinaryPatchPlan, dict[str, InferenceResult]]:
    """Run per-function inference and cross-function Union-Find stitching."""
    raw_funcs = payload.get("functions") or []
    functions = [FunctionInput.model_validate(item) for item in raw_funcs]

    t0 = time.perf_counter()
    sig = inspect.signature(backend.infer_batch)
    batch_kwargs: dict[str, Any] = {"max_workers": max_workers}
    if "progress_callback" in sig.parameters:
        batch_kwargs["progress_callback"] = progress_callback
    if "cancel_event" in sig.parameters:
        batch_kwargs["cancel_event"] = cancel_event
    results_list = backend.infer_batch(functions, **batch_kwargs)
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Analysis cancelled by user")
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
    skipped_addrs = [
        fn.addr
        for fn, res in zip(functions, results_list, strict=True)
        if any("Inference skipped" in err for err in res.validation_errors)
    ]
    plan.diagnostics["inference_wall_s"] = round(wall_s, 4)
    plan.diagnostics["throughput_fn_per_s"] = (
        round(len(functions) / wall_s, 2) if functions else 0.0
    )
    plan.diagnostics["skipped_functions"] = len(skipped_addrs)
    if skipped_addrs:
        plan.diagnostics["skipped_function_addrs"] = skipped_addrs[:20]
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
        addr_scoped_anon_names=True,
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
    jobs: dict[str, dict[str, Any]] = {}
    jobs_lock = threading.Lock()
    job_ttl_s = 3600.0
    max_jobs = 32

    def _prune_jobs_locked(now: float) -> None:
        finished_states = {"done", "error", "cancelled"}
        expired = [
            jid
            for jid, j in jobs.items()
            if j["status"] in finished_states and (now - j["updated_at"]) > job_ttl_s
        ]
        for jid in expired:
            jobs.pop(jid, None)
        if len(jobs) >= max_jobs:
            finished = sorted(
                (j["updated_at"], jid)
                for jid, j in jobs.items()
                if j["status"] in finished_states
            )
            for _, jid in finished[: max(0, len(jobs) - max_jobs + 1)]:
                jobs.pop(jid, None)

    def _start_async_job(payload: dict[str, Any]) -> dict[str, Any]:
        job_id = uuid.uuid4().hex[:12]
        cancel_event = threading.Event()
        raw_funcs = payload.get("functions") or []
        total = len(raw_funcs)
        now = time.monotonic()
        with jobs_lock:
            _prune_jobs_locked(now)
            jobs[job_id] = {
                "job_id": job_id,
                "status": "running",
                "phase": "inferring",
                "completed": 0,
                "total": total,
                "skipped": 0,
                "started_at": now,
                "updated_at": now,
                "elapsed_s": 0.0,
                "plan": None,
                "error": None,
                "cancel_event": cancel_event,
            }

        def _on_progress(done: int, tot: int, skipped: int) -> None:
            ts = time.monotonic()
            with jobs_lock:
                rec = jobs.get(job_id)
                if rec is None:
                    return
                rec["completed"] = done
                rec["total"] = tot
                rec["skipped"] = skipped
                rec["updated_at"] = ts
                rec["elapsed_s"] = round(ts - rec["started_at"], 2)
                if done >= tot and rec["status"] == "running":
                    rec["phase"] = "stitching"

        def _worker() -> None:
            try:
                plan, _ = analyze_extracted_payload(
                    payload=payload,
                    backend=backend,
                    max_workers=max_workers,
                    confidence_threshold=confidence_threshold,
                    progress_callback=_on_progress,
                    cancel_event=cancel_event,
                )
                ts = time.monotonic()
                plan_json = plan.model_dump(mode="json")
                with jobs_lock:
                    rec = jobs.get(job_id)
                    if rec is not None:
                        rec["status"] = "done"
                        rec["phase"] = "done"
                        rec["completed"] = rec["total"]
                        rec["skipped"] = int(plan.diagnostics.get("skipped_functions", 0))
                        rec["updated_at"] = ts
                        rec["elapsed_s"] = round(ts - rec["started_at"], 2)
                        rec["plan"] = plan_json
            except InterruptedError:
                ts = time.monotonic()
                with jobs_lock:
                    rec = jobs.get(job_id)
                    if rec is not None:
                        rec["status"] = "cancelled"
                        rec["phase"] = "cancelled"
                        rec["updated_at"] = ts
                        rec["elapsed_s"] = round(ts - rec["started_at"], 2)
            except Exception as exc:
                ts = time.monotonic()
                with jobs_lock:
                    rec = jobs.get(job_id)
                    if rec is not None:
                        rec["status"] = "error"
                        rec["phase"] = "error"
                        rec["updated_at"] = ts
                        rec["elapsed_s"] = round(ts - rec["started_at"], 2)
                        rec["error"] = str(exc)

        threading.Thread(target=_worker, daemon=True, name=f"typepatch-job-{job_id}").start()
        return {"job_id": job_id, "status": "running", "total": total}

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

        def _read_request_body(self) -> bytes:
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in te:
                chunks: list[bytes] = []
                while True:
                    size_line = self.rfile.readline().split(b";", 1)[0].strip()
                    chunk_sz = int(size_line, 16) if size_line else 0
                    if chunk_sz == 0:
                        while True:
                            trailer = self.rfile.readline()
                            if trailer in (b"", b"\r\n", b"\n"):
                                break
                        break
                    chunks.append(self.rfile.read(chunk_sz))
                    self.rfile.readline()
                return b"".join(chunks)
            content_len = int(self.headers.get("Content-Length", "0"))
            return self.rfile.read(content_len)

        def do_GET(self) -> None:  # noqa: N802
            path_part, _, query_part = self.path.partition("?")
            endpoint = path_part.rstrip("/")
            if endpoint == "/health":
                if "canary=1" in query_part:
                    canary = backend.run_canary()
                    status_str = "ok" if canary.get("ok") else "degraded"
                else:
                    canary = {"ok": True, "skipped": True}
                    status_str = "ok"
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": status_str,
                        "backend": type(backend).__name__,
                        "canary": canary,
                    },
                )
                return
            if endpoint.startswith("/jobs/"):
                job_id = endpoint[len("/jobs/") :]
                if "/" not in job_id:
                    with jobs_lock:
                        rec = jobs.get(job_id)
                        if rec is None:
                            self._send_json(
                                HTTPStatus.NOT_FOUND, {"error": f"Unknown job {job_id}"}
                            )
                            return
                        elapsed = (
                            round(time.monotonic() - rec["started_at"], 2)
                            if rec["status"] in {"running", "cancelling"}
                            else rec["elapsed_s"]
                        )
                        out: dict[str, Any] = {
                            "job_id": rec["job_id"],
                            "status": rec["status"],
                            "phase": rec["phase"],
                            "completed": rec["completed"],
                            "total": rec["total"],
                            "skipped": rec["skipped"],
                            "elapsed_s": elapsed,
                        }
                        if rec["status"] == "done":
                            out["plan"] = rec["plan"]
                        elif rec["status"] == "error":
                            out["error"] = rec["error"]
                    self._send_json(HTTPStatus.OK, out)
                    return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            endpoint = self.path.split("?", 1)[0].rstrip("/")
            if endpoint.startswith("/jobs/") and endpoint.endswith("/cancel"):
                job_id = endpoint[len("/jobs/") : -len("/cancel")].strip("/")
                with jobs_lock:
                    rec = jobs.get(job_id)
                    if rec is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown job {job_id}"})
                        return
                    rec["cancel_event"].set()
                    if rec["status"] == "running":
                        rec["status"] = "cancelling"
                    status_val = rec["status"]
                self._send_json(HTTPStatus.OK, {"job_id": job_id, "status": status_val})
                return

            if endpoint not in {"/analyze_binary", "/analyze_binary_async", "/analyze_function"}:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint {self.path}"})
                return
            try:
                raw_body = self._read_request_body()
                payload = json.loads(raw_body.decode("utf-8"))
                if endpoint == "/analyze_function":
                    plan, _ = analyze_single_function_payload(
                        payload=payload,
                        backend=backend,
                        confidence_threshold=confidence_threshold,
                    )
                    self._send_json(HTTPStatus.OK, plan.model_dump(mode="json"))
                    return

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

                if endpoint == "/analyze_binary_async":
                    job_info = _start_async_job(payload)
                    self._send_json(HTTPStatus.ACCEPTED, job_info)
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
