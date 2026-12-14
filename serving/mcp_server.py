"""Pure-Python MCP Server (stdio + Streamable HTTP) for TypePatch v1.0."""

from __future__ import annotations

import json
import sys
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from serving.c_export import export_plan_to_c_header, write_c_header
from serving.client import TypePatchBackend
from serving.daemon import analyze_single_function_payload
from serving.go_guard import detect_go_binary, detect_go_in_payload
from serving.schema import BinaryPatchPlan

MCP_PROTOCOL_VERSION = "2025-03-26"


def _tool_definitions() -> list[dict[str, Any]]:
    return [
        {
            "name": "sweep_binary",
            "description": (
                "Recover types in a temporary Ghidra project from a local binary (or "
                "pre-extracted JSON), stitch them via Union-Find, and export plan.json "
                "plus recovered_types.h. Use absolute paths and a fresh output directory. "
                "Check report_path for warnings."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "binary_path": {
                        "type": "string",
                        "description": "Path to target ELF/PE/Mach-O binary.",
                    },
                    "extracted_json": {
                        "type": "string",
                        "description": (
                            "Optional pre-extracted JSON path (skips headless Ghidra)."
                        ),
                    },
                    "out_dir": {
                        "type": "string",
                        "description": "Fresh folder. Existing files may be replaced.",
                    },
                    "workers": {"type": "integer", "default": 4},
                    "min_confidence": {"type": "number", "default": 0.0},
                    "max_functions": {"type": "integer"},
                    "export_c_header": {"type": "boolean", "default": True},
                },
                "anyOf": [{"required": ["binary_path"]}, {"required": ["extracted_json"]}],
            },
        },
        {
            "name": "recover_function",
            "description": (
                "Fast single-function type/struct recovery from either a raw FunctionInput JSON "
                "object or an address in the last swept payload."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "function_input": {
                        "type": "object",
                        "description": "TypePatch FunctionInput JSON payload.",
                    },
                    "extracted_json": {
                        "type": "string",
                        "description": "Optional extracted JSON to look up func_addr.",
                    },
                    "func_addr": {
                        "type": "string",
                        "description": "Hex address of function to look up (e.g. 0x401000).",
                    },
                    "min_confidence": {"type": "number", "default": 0.0},
                },
            },
        },
        {
            "name": "get_struct",
            "description": (
                "Inspect a recovered stitched struct from the most recent sweep or plan.json, "
                "returning its fields, C typedef, and member functions."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "struct_name": {"type": "string"},
                    "plan_path": {"type": "string"},
                },
                "required": ["struct_name"],
            },
        },
        {
            "name": "apply_plan",
            "description": (
                "Re-run an approved plan in a separate headless Ghidra project "
                "and write after.json + report.md."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "binary_path": {"type": "string"},
                    "plan_path": {"type": "string"},
                    "out_dir": {"type": "string"},
                    "min_confidence": {"type": "number", "default": 0.0},
                    "ghidra_home": {"type": "string"},
                },
                "required": ["binary_path", "plan_path"],
            },
        },
    ]


class McpHandler:
    """Stateful JSON-RPC 2.0 handler shared by stdio and Streamable HTTP transports."""

    def __init__(
        self,
        backend: TypePatchBackend,
        default_workers: int = 4,
    ) -> None:
        self.backend = backend
        self.default_workers = default_workers
        self.last_plan: BinaryPatchPlan | None = None
        self.last_extracted: dict[str, Any] | None = None
        self.last_plan_path: Path | None = None

    def handle_request(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        """Process one JSON-RPC 2.0 message; return response dict or None for notifications."""
        method = msg.get("method")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        if req_id is None:
            # Notification (e.g. notifications/initialized): no response per JSON-RPC 2.0.
            return None

        try:
            if method == "initialize":
                result = {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "typepatch", "version": "2.1.0"},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": _tool_definitions()}
            elif method == "tools/call":
                name = str(params.get("name") or "")
                args = params.get("arguments") or {}
                result = self._call_tool(name, args)
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": str(exc)},
            }

    def _ok_text(self, payload: dict[str, Any], is_error: bool = False) -> dict[str, Any]:
        return {
            "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
            "isError": is_error,
        }

    def _call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "sweep_binary":
            return self._tool_sweep_binary(args)
        if name == "recover_function":
            return self._tool_recover_function(args)
        if name == "get_struct":
            return self._tool_get_struct(args)
        if name == "apply_plan":
            return self._tool_apply_plan(args)
        return self._ok_text({"error": f"Unknown tool: {name}"}, is_error=True)

    def _tool_sweep_binary(self, args: dict[str, Any]) -> dict[str, Any]:
        from serving.cli import run_binary_pipeline, run_extracted_pipeline

        ext_arg = args.get("extracted_json")
        bin_arg = args.get("binary_path")
        if not ext_arg and not bin_arg:
            return self._ok_text(
                {"error": "Provide binary_path or extracted_json."}, is_error=True
            )
        workers = int(args.get("workers", self.default_workers))
        min_conf = float(args.get("min_confidence", 0.0))
        max_funcs = args.get("max_functions")
        export_hdr = bool(args.get("export_c_header", True))

        if bin_arg:
            bpath = Path(str(bin_arg))
            if not bpath.is_file():
                return self._ok_text({"error": f"Binary not found: {bpath}"}, is_error=True)
            go_chk = detect_go_binary(bpath)
            if go_chk.is_go:
                return self._ok_text(
                    {
                        "error": go_chk.message,
                        "is_go": True,
                        "indicators": go_chk.indicators,
                    },
                    is_error=True,
                )

        if ext_arg:
            ext_path = Path(str(ext_arg))
            if not ext_path.is_file():
                return self._ok_text(
                    {"error": f"Extracted JSON not found: {ext_path}"}, is_error=True
                )
            payload = json.loads(ext_path.read_text(encoding="utf-8"))
            go_chk = detect_go_in_payload(payload)
            if go_chk.is_go:
                return self._ok_text(
                    {"error": go_chk.message, "is_go": True, "indicators": go_chk.indicators},
                    is_error=True,
                )
            out_dir = Path(str(args.get("out_dir") or (ext_path.parent / "typepatch_out")))
            summary = run_extracted_pipeline(
                extracted_path=ext_path,
                out_dir=out_dir,
                backend=self.backend,
                workers=workers,
                min_confidence=min_conf,
            )
            plan_path = Path(summary["plan_path"])
            plan = BinaryPatchPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
            self.last_extracted = payload
            label = ext_path.stem
        else:
            bpath = Path(str(bin_arg))
            out_dir = Path(str(args.get("out_dir") or (bpath.parent / f"{bpath.stem}_typepatch")))
            summary = run_binary_pipeline(
                binary_path=bpath,
                out_dir=out_dir,
                backend=self.backend,
                workers=workers,
                min_confidence=min_conf,
                max_functions=int(max_funcs) if max_funcs is not None else None,
            )
            plan_path = Path(summary["plan_path"])
            plan = BinaryPatchPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
            ext_p = Path(summary["extracted_path"])
            if ext_p.is_file():
                self.last_extracted = json.loads(ext_p.read_text(encoding="utf-8"))
            label = bpath.name

        self.last_plan = plan
        self.last_plan_path = plan_path
        header_path: str | None = None
        if export_hdr:
            hp = write_c_header(plan, out_dir / "recovered_types.h", binary_name=label)
            header_path = str(hp)

        return self._ok_text(
            {
                "status": "ok",
                "plan_path": str(plan_path),
                "header_path": header_path,
                "report_path": summary["report_path"],
                "extracted_path": summary["extracted_path"],
                "after_path": summary.get("after_path"),
                "apply_errors": summary.get("apply_stats", {}).get("errors", []),
                "diagnostics": plan.diagnostics,
                "structs": [
                    {
                        "name": st.name,
                        "size": st.size,
                        "num_fields": len(st.fields),
                        "source_bases": st.source_bases,
                    }
                    for st in plan.structs
                ],
            }
        )

    def _tool_recover_function(self, args: dict[str, Any]) -> dict[str, Any]:
        min_conf = float(args.get("min_confidence", 0.0))
        fn_obj = args.get("function_input")
        if fn_obj is None:
            addr = str(args.get("func_addr") or "").strip().lower()
            ext_path = args.get("extracted_json")
            if ext_path:
                ep = Path(str(ext_path))
                if not ep.is_file():
                    return self._ok_text(
                        {"error": f"Extracted JSON not found: {ep}"}, is_error=True
                    )
                payload = json.loads(ep.read_text(encoding="utf-8"))
            else:
                payload = self.last_extracted
            if not payload or not addr:
                return self._ok_text(
                    {
                        "error": (
                            "Provide either function_input OR (func_addr + extracted_json / "
                            "prior sweep)."
                        )
                    },
                    is_error=True,
                )
            for item in payload.get("functions") or []:
                if str(item.get("addr", "")).lower() == addr:
                    fn_obj = item
                    break
            if fn_obj is None:
                return self._ok_text(
                    {"error": f"Function address {addr} not found in extracted payload."},
                    is_error=True,
                )
            fn_payload = {
                "function": fn_obj,
                **{k: payload[k] for k in ("arch", "abi", "bitness") if k in payload},
            }
            plan, res = analyze_single_function_payload(
                fn_payload,
                backend=self.backend,
                confidence_threshold=min_conf,
            )
        else:
            plan, res = analyze_single_function_payload(
                fn_obj,
                backend=self.backend,
                confidence_threshold=min_conf,
            )

        return self._ok_text(
            {
                "status": "ok" if not res.validation_errors else "warning",
                "validation_errors": res.validation_errors,
                "plan": plan.model_dump(mode="json"),
                "c_header": export_plan_to_c_header(plan, binary_name="single_function"),
            }
        )

    def _tool_get_struct(self, args: dict[str, Any]) -> dict[str, Any]:
        struct_name = str(args.get("struct_name") or "").strip()
        plan_path = args.get("plan_path")
        plan: BinaryPatchPlan | None = None
        if plan_path:
            pp = Path(str(plan_path))
            if not pp.is_file():
                return self._ok_text({"error": f"Plan JSON not found: {pp}"}, is_error=True)
            plan = BinaryPatchPlan.model_validate_json(pp.read_text(encoding="utf-8"))
        elif self.last_plan is not None:
            plan = self.last_plan
        elif self.last_plan_path and self.last_plan_path.is_file():
            plan = BinaryPatchPlan.model_validate_json(
                self.last_plan_path.read_text(encoding="utf-8")
            )

        if plan is None:
            return self._ok_text(
                {"error": "No plan loaded; run sweep_binary first or pass plan_path."},
                is_error=True,
            )

        for st in plan.structs:
            if st.name == struct_name:
                sub_plan = plan.model_copy(update={"structs": [st]})
                return self._ok_text(
                    {
                        "struct": st.model_dump(mode="json"),
                        "c_typedef": export_plan_to_c_header(sub_plan, binary_name=st.name),
                    }
                )
        return self._ok_text(
            {
                "error": f"Struct '{struct_name}' not found.",
                "available_structs": [s.name for s in plan.structs],
            },
            is_error=True,
        )

    def _tool_apply_plan(self, args: dict[str, Any]) -> dict[str, Any]:
        from serving.cli import apply_plan_pipeline

        bpath = Path(str(args["binary_path"]))
        ppath = Path(str(args["plan_path"]))
        out_dir = Path(str(args.get("out_dir") or ppath.parent))
        min_conf = float(args.get("min_confidence", 0.0))
        ghidra_home = args.get("ghidra_home")
        if not bpath.is_file():
            return self._ok_text({"error": f"Binary not found: {bpath}"}, is_error=True)
        if not ppath.is_file():
            return self._ok_text({"error": f"Plan JSON not found: {ppath}"}, is_error=True)

        go_chk = detect_go_binary(bpath)
        if go_chk.is_go:
            return self._ok_text(
                {"error": go_chk.message, "is_go": True, "indicators": go_chk.indicators},
                is_error=True,
            )

        res = apply_plan_pipeline(
            binary_path=bpath,
            plan_path=ppath,
            out_dir=out_dir,
            min_confidence=min_conf,
            ghidra_home=str(ghidra_home) if ghidra_home else None,
        )
        return self._ok_text({"status": "ok", **res})


def serve_mcp_stdio(handler: McpHandler) -> int:
    """Run MCP server over stdin/stdout newline-delimited JSON-RPC 2.0."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            sys.stdout.write(json.dumps(err) + "\n")
            sys.stdout.flush()
            continue

        if not isinstance(msg, dict):
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request: expected JSON object"},
            }
            sys.stdout.write(json.dumps(err) + "\n")
            sys.stdout.flush()
            continue

        resp = handler.handle_request(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    return 0


def make_mcp_http_server(host: str, port: int, handler: McpHandler) -> ThreadingHTTPServer:
    """Create a Streamable HTTP MCP server exposing /mcp and /health."""
    sessions: set[str] = set()

    class HttpMcpHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(
            self,
            status: int,
            body: Any,
            session_id: str | None = None,
        ) -> None:
            raw = json.dumps(body).encode("utf-8") if body is not None else b""
            self.send_response(status)
            if session_id:
                self.send_header("Mcp-Session-Id", session_id)
            if body is not None:
                self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            if raw:
                self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0].rstrip("/")
            if path == "/health":
                self._send_json(HTTPStatus.OK, {"status": "ok", "transport": "streamable-http"})
                return
            if path == "/mcp":
                self._send_json(
                    HTTPStatus.METHOD_NOT_ALLOWED,
                    {"error": "Use POST /mcp for JSON-RPC requests."},
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path {self.path}"})

        def do_DELETE(self) -> None:  # noqa: N802
            sid = self.headers.get("Mcp-Session-Id")
            if sid:
                sessions.discard(sid)
            self._send_json(HTTPStatus.NO_CONTENT, None)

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

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0].rstrip("/")
            if path != "/mcp":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path {self.path}"})
                return
            try:
                raw_body = self._read_request_body()
                msg = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}},
                )
                return

            if not isinstance(msg, dict):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {
                            "code": -32600,
                            "message": "Invalid Request: expected JSON object",
                        },
                    },
                )
                return

            sid = self.headers.get("Mcp-Session-Id")
            if msg.get("method") == "initialize" and not sid:
                sid = uuid.uuid4().hex
                sessions.add(sid)

            resp = handler.handle_request(msg)
            if resp is None:
                self._send_json(HTTPStatus.ACCEPTED, None, session_id=sid)
                return
            self._send_json(HTTPStatus.OK, resp, session_id=sid)

    return ThreadingHTTPServer((host, port), HttpMcpHandler)
