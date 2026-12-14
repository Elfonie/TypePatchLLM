"""Environment & client configuration diagnostics for `typepatch doctor`."""

from __future__ import annotations

import contextlib
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import requests

from serving.model_hub import (
    find_best_gguf,
    find_calibration_file,
    find_llama_server,
    llama_install_one_liner,
)


@dataclass(frozen=True)
class DoctorCheck:
    name: str
    status: Literal["pass", "warn", "fail"]
    detail: str
    fix: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _mcp_client_paths(
    home_dir: Path | None = None,
    appdata_dir: Path | None = None,
) -> dict[str, Path]:
    home = home_dir or Path.home()
    if appdata_dir is not None:
        claude_desktop = appdata_dir / "Claude" / "claude_desktop_config.json"
    elif os.name == "nt":
        app = Path(os.environ.get("APPDATA", str(home / "AppData" / "Roaming")))
        claude_desktop = app / "Claude" / "claude_desktop_config.json"
    elif sys.platform == "darwin":
        claude_desktop = (
            home / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
        )
    else:
        claude_desktop = home / ".config" / "Claude" / "claude_desktop_config.json"

    return {
        "Claude Desktop": claude_desktop,
        "Claude Code": home / ".claude.json",
        "Cursor": home / ".cursor" / "mcp.json",
        "Codex CLI": home / ".codex" / "config.toml",
        "Gemini CLI": home / ".gemini" / "settings.json",
    }


def _is_mcp_client_detected(
    client_name: str,
    cfg_path: Path,
    home_dir: Path | None = None,
) -> bool:
    if cfg_path.is_file():
        return True
    if client_name == "Claude Code":
        home = home_dir or Path.home()
        return (home / ".claude").is_dir()
    return cfg_path.parent.is_dir()


def _has_typepatch_mcp(client_name: str, cfg_path: Path) -> bool:
    if not cfg_path.is_file():
        return False
    txt = cfg_path.read_text(encoding="utf-8", errors="replace")
    if cfg_path.suffix == ".toml":
        return "mcp_servers.typepatch" in txt or "[mcp_servers.typepatch]" in txt
    try:
        data = json.loads(txt)
        return isinstance(data, dict) and "typepatch" in (data.get("mcpServers") or {})
    except Exception:
        return False


def _probe_ghidra_install(repo_root: Path, explicit: str | None = None) -> Path | None:
    if explicit and Path(explicit).is_dir():
        return Path(explicit)
    for env_key in ("GHIDRA_INSTALL_DIR", "GHIDRA_HOME"):
        val = os.environ.get(env_key)
        if val and Path(val).is_dir():
            return Path(val)
    local = repo_root / "tools" / "ghidra"
    return local if local.is_dir() else None


def run_doctor(
    *,
    daemon_url: str = "http://127.0.0.1:8765",
    llama_url: str = "http://127.0.0.1:8080",
    search_dirs: list[Path] | None = None,
    home_dir: Path | None = None,
    appdata_dir: Path | None = None,
    ghidra_home: str | None = None,
) -> list[DoctorCheck]:
    """Run all TypePatch environment and integration checks."""
    checks: list[DoctorCheck] = []
    repo_root = Path(__file__).resolve().parent.parent

    # 1. Python + dependencies
    try:
        pkg_ver = importlib.metadata.version("typepatch")
    except importlib.metadata.PackageNotFoundError:
        pkg_ver = "editable/uninstalled"
    missing = [
        mod
        for mod in ("pydantic", "jsonschema", "llguidance", "requests", "huggingface_hub")
        if importlib.util.find_spec(mod) is None
    ]
    if sys.version_info >= (3, 12) and not missing:
        checks.append(
            DoctorCheck(
                name="python_env",
                status="pass",
                detail=f"Python {sys.version.split()[0]}, typepatch={pkg_ver}",
            )
        )
    else:
        checks.append(
            DoctorCheck(
                name="python_env",
                status="fail",
                detail=f"Python {sys.version.split()[0]}, missing={missing}",
                fix="pip install -e .",
            )
        )

    # 2. llama-server & backend devices
    llama_bin = find_llama_server()
    if llama_bin is not None:
        gpu_note = "CPU"
        try:
            proc = subprocess.run(
                [str(llama_bin), "--list-devices"],
                text=True,
                capture_output=True,
                timeout=8,
            )
            devs = [
                ln.strip()
                for ln in (proc.stdout + "\n" + proc.stderr).splitlines()
                if ":" in ln and not ln.strip().lower().startswith("available devices")
            ]
            if devs:
                gpu_note = devs[0][:80]
        except Exception:
            gpu_note = "present"
        checks.append(
            DoctorCheck(
                name="llama_server",
                status="pass",
                detail=f"{llama_bin} ({gpu_note})",
            )
        )
    else:
        checks.append(
            DoctorCheck(
                name="llama_server",
                status="fail",
                detail="llama-server binary not found",
                fix=llama_install_one_liner(),
            )
        )

    # 3. GGUF weights & calibration bundle
    gguf = find_best_gguf(search_dirs=search_dirs)
    cal = find_calibration_file(search_dirs=search_dirs)
    if gguf is not None and cal is not None:
        gib = gguf.stat().st_size / (1024**3)
        tau = "?"
        try:
            cobj = json.loads(cal.read_text(encoding="utf-8"))
            tau = f"{float(cobj['split_conformal']['tau_apply']):.4f}"
        except Exception:
            pass
        checks.append(
            DoctorCheck(
                name="model_and_calibration",
                status="pass",
                detail=f"{gguf.name} ({gib:.2f} GiB), calibration tau={tau}",
            )
        )
    elif gguf is not None:
        gib = gguf.stat().st_size / (1024**3)
        checks.append(
            DoctorCheck(
                name="model_and_calibration",
                status="warn",
                detail=f"{gguf.name} ({gib:.2f} GiB), calibration bundle missing",
                fix="typepatch download",
            )
        )
    else:
        checks.append(
            DoctorCheck(
                name="model_and_calibration",
                status="warn",
                detail="No TypePatch GGUF found in ./models or ~/.cache/typepatch",
                fix="typepatch download",
            )
        )

    # 4. Daemon & llama-server HTTP health
    daemon_ok = False
    daemon_status = "unknown"
    llama_ok = False
    with contextlib.suppress(Exception):
        d_resp = requests.get(f"{daemon_url.rstrip('/')}/health", timeout=1.5)
        if d_resp.status_code == 200:
            daemon_ok = True
            with contextlib.suppress(Exception):
                daemon_status = str(d_resp.json().get("status") or "ok")
    with contextlib.suppress(Exception):
        llama_ok = requests.get(f"{llama_url.rstrip('/')}/health", timeout=1.5).status_code == 200
    if daemon_ok and daemon_status == "ok" and llama_ok:
        checks.append(
            DoctorCheck(
                name="daemon_health",
                status="pass",
                detail=f"daemon ok ({daemon_url}), llama-server ok ({llama_url})",
            )
        )
    elif daemon_ok:
        checks.append(
            DoctorCheck(
                name="daemon_health",
                status="warn",
                detail=(
                    f"daemon {daemon_status} ({daemon_url}); "
                    + (
                        f"llama-server ok ({llama_url})"
                        if llama_ok
                        else f"llama-server not reachable ({llama_url})"
                    )
                ),
                fix="typepatch serve",
            )
        )
    elif llama_ok:
        checks.append(
            DoctorCheck(
                name="daemon_health",
                status="warn",
                detail=f"llama-server ok ({llama_url}); TypePatch daemon idle",
                fix="typepatch serve",
            )
        )
    else:
        checks.append(
            DoctorCheck(
                name="daemon_health",
                status="warn",
                detail="Local TypePatch daemon not running",
                fix="typepatch serve",
            )
        )

    # 5. Ghidra 12.2 + Java
    ghidra_dir = _probe_ghidra_install(repo_root, explicit=ghidra_home)
    java_ok = bool(os.environ.get("JAVA_HOME")) or (repo_root / "tools" / "jdk-25").is_dir()
    if ghidra_dir is not None:
        ext_installed = any(
            any((ghidra_dir / sub).glob("*TypePatch*"))
            for sub in ("Extensions/Ghidra", "Ghidra/Extensions")
        )
        ext_note = "extension installed" if ext_installed else "extension not copied yet"
        checks.append(
            DoctorCheck(
                name="ghidra_and_java",
                status="pass" if ext_installed else "warn",
                detail=f"Ghidra: {ghidra_dir} (java_env={java_ok}, {ext_note})",
                fix="" if ext_installed else "typepatch setup",
            )
        )
    else:
        checks.append(
            DoctorCheck(
                name="ghidra_and_java",
                status="warn",
                detail="GHIDRA_INSTALL_DIR not set and ./tools/ghidra absent",
                fix=(
                    "Set GHIDRA_INSTALL_DIR to your Ghidra 12.2 dir or pass "
                    "--ghidra to typepatch setup"
                ),
            )
        )

    # 6. Detected MCP clients
    client_paths = _mcp_client_paths(home_dir=home_dir, appdata_dir=appdata_dir)
    detected: list[str] = []
    configured: list[str] = []
    for cname, cpath in client_paths.items():
        if _is_mcp_client_detected(cname, cpath, home_dir=home_dir):
            detected.append(cname)
            if _has_typepatch_mcp(cname, cpath):
                configured.append(cname)

    if configured:
        checks.append(
            DoctorCheck(
                name="mcp_clients",
                status="pass",
                detail=(
                    f"Configured: {', '.join(configured)} "
                    f"(detected dirs: {', '.join(detected)})"
                ),
            )
        )
    elif detected:
        checks.append(
            DoctorCheck(
                name="mcp_clients",
                status="warn",
                detail=f"Detected {', '.join(detected)}; TypePatch MCP not configured yet",
                fix="typepatch setup",
            )
        )
    else:
        checks.append(
            DoctorCheck(
                name="mcp_clients",
                status="warn",
                detail="No Claude Desktop / Claude Code / Cursor / Codex / Gemini dirs found",
                fix="typepatch setup",
            )
        )

    return checks


def format_doctor_report(checks: list[DoctorCheck]) -> str:
    lines = ["TypePatch Doctor"]
    for chk in checks:
        tag = f"[{chk.status.upper():4s}]"
        lines.append(f"  {tag} {chk.name:22s} {chk.detail}")
        if chk.fix:
            lines.append(f"         fix: {chk.fix}")
    return "\n".join(lines)
