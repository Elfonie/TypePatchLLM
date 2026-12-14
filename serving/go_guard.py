"""Pre-flight binary/payload detectors (Go rejection + Rust comment-only detection)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

_GO_SECTION_MARKERS: tuple[bytes, ...] = (
    b".gopclntab",
    b"__gopclntab",
    b".go.buildinfo",
    b"__go_buildinfo",
    b".typelink",
    b".itablink",
    b".gosymtab",
)

_GO_BUILDINFO_MAGIC = b"\xff Go buildinfo:"
_GO_RUNTIME_MARKERS: tuple[bytes, ...] = (
    b"runtime.gopanic",
    b"runtime.schedinit",
    b"runtime.morestack",
    b"runtime.newobject",
)

_RUST_BINARY_MARKERS: tuple[bytes, ...] = (
    b".rustc",
    b"rust_eh_personality",
    b"core::panicking",
    b"alloc::vec",
    b"/rustc/",
)


@dataclass(frozen=True)
class GoCheckResult:
    is_go: bool
    indicators: list[str]
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_go": self.is_go,
            "indicators": list(self.indicators),
            "message": self.message,
        }


def _scan_binary_buf(binary_path: Path, max_scan_bytes: int = 32 * 1024 * 1024) -> bytes:
    path = Path(binary_path)
    if not path.is_file():
        return b""
    size = path.stat().st_size
    with path.open("rb") as fh:
        data = fh.read(max_scan_bytes)
        tail = b""
        if size > max_scan_bytes:
            fh.seek(max(0, size - 8 * 1024 * 1024))
            tail = fh.read()
    return data + (b"\n" + tail if tail else b"")


def detect_go_binary(binary_path: Path, max_scan_bytes: int = 32 * 1024 * 1024) -> GoCheckResult:
    """Inspect binary sections/markers for Go toolchain artifacts before Ghidra/LLM work."""
    buf = _scan_binary_buf(binary_path, max_scan_bytes=max_scan_bytes)
    if not buf:
        return GoCheckResult(is_go=False, indicators=[], message="")

    indicators: list[str] = []
    for marker in _GO_SECTION_MARKERS:
        if marker in buf:
            indicators.append(marker.decode("ascii", errors="ignore"))

    if _GO_BUILDINFO_MAGIC in buf:
        indicators.append("Go buildinfo magic")

    rt_hits = [m.decode("ascii") for m in _GO_RUNTIME_MARKERS if m in buf]
    if len(rt_hits) >= 2:
        indicators.extend(rt_hits)

    is_go = any(
        ind
        in {".gopclntab", "__gopclntab", ".go.buildinfo", "__go_buildinfo", "Go buildinfo magic"}
        for ind in indicators
    ) or (len(indicators) >= 2)

    if not is_go:
        return GoCheckResult(is_go=False, indicators=[], message="")

    uniq = sorted(set(indicators))
    msg = (
        f"Go binary detected ({', '.join(uniq[:5])}). "
        "Go uses segmented/growable stacks, register-based internal ABI, and custom "
        "itab/type metadata that are unsupported in TypePatch v1.0+."
    )
    return GoCheckResult(is_go=True, indicators=uniq, message=msg)


def detect_go_in_payload(payload: dict[str, Any]) -> GoCheckResult:
    """Detect Go runtime signatures from an already-extracted Ghidra payload."""
    indicators: list[str] = []
    funcs = payload.get("functions") or []
    names: list[str] = []
    for fn in funcs:
        name = str(fn.get("name") or "")
        if name:
            names.append(name)
        graph = fn.get("graph") if isinstance(fn.get("graph"), dict) else {}
        strings = list(fn.get("strings") or []) + list(graph.get("strings") or [])
        calls = list(fn.get("calls") or []) + list(graph.get("callees") or [])
        for s in strings:
            if "Go build" in str(s) or "runtime.gopanic" in str(s):
                indicators.append(str(s)[:48])
        for call in calls:
            cstr = str(call)
            if cstr.startswith("runtime.") or "runtime_morestack" in cstr:
                indicators.append(cstr)

    if any(n.startswith("runtime.") for n in names):
        indicators.append("runtime.* functions")
    if any(n == "main.main" for n in names) and indicators:
        indicators.append("main.main")

    uniq = sorted(set(indicators))
    if len(uniq) >= 2:
        return GoCheckResult(
            is_go=True,
            indicators=uniq,
            message=(
                f"Go binary signatures detected in extracted payload ({', '.join(uniq[:5])}). "
                "Go binaries are unsupported in TypePatch v1.0+."
            ),
        )
    return GoCheckResult(is_go=False, indicators=[], message="")


def detect_rust_binary(binary_path: Path, max_scan_bytes: int = 32 * 1024 * 1024) -> list[str]:
    """Return Rust toolchain markers found in an executable binary (empty list if none)."""
    buf = _scan_binary_buf(binary_path, max_scan_bytes=max_scan_bytes)
    if not buf:
        return []
    return sorted(m.decode("ascii", errors="ignore") for m in _RUST_BINARY_MARKERS if m in buf)


def detect_rust_in_payload(payload: dict[str, Any]) -> bool:
    """Return True if an extracted Ghidra payload contains Rust symbol/metadata clues."""
    if str(payload.get("lang") or "").lower() == "rust":
        return True
    for fn in payload.get("functions") or []:
        if str(fn.get("lang") or "").lower() == "rust":
            return True
        name = str(fn.get("name") or "")
        if "rust_eh_personality" in name or "_RNv" in name or "core::panicking" in name:
            return True
        graph = fn.get("graph") if isinstance(fn.get("graph"), dict) else {}
        calls = list(fn.get("calls") or []) + list(graph.get("callees") or [])
        strings = list(fn.get("strings") or []) + list(graph.get("strings") or [])
        for c in calls:
            cs = str(c)
            if "core::" in cs or "alloc::" in cs or "rust_eh_personality" in cs:
                return True
        for s in strings:
            ss = str(s)
            if "/rustc/" in ss or "library\\core\\src" in ss or "library/core/src" in ss:
                return True
    return False
