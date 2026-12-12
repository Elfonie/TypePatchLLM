"""One-command setup wizard for Claude Desktop, Claude Code, Cursor, Codex, Gemini & Ghidra."""

from __future__ import annotations

import difflib
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from serving.doctor import _mcp_client_paths


@dataclass(frozen=True)
class PlannedChange:
    target: str
    path: Path
    diff: str
    new_content: str | None = None
    copy_from: Path | None = None


def resolve_mcp_command() -> tuple[str, list[str]]:
    """Return an explicit launcher (command, args) safe for GUI apps like Claude Desktop."""
    exe = shutil.which("typepatch") or shutil.which("typepatch.exe")
    if exe:
        return (str(Path(exe).resolve()), ["mcp", "--transport", "stdio"])
    venv_exe = Path(sys.executable).parent / ("typepatch.exe" if os.name == "nt" else "typepatch")
    if venv_exe.is_file():
        return (str(venv_exe.resolve()), ["mcp", "--transport", "stdio"])
    return (sys.executable, ["-m", "serving.cli", "mcp", "--transport", "stdio"])


def _merge_json_mcp_config(
    path: Path,
    command: str,
    args: list[str],
) -> tuple[str, str]:
    old_text = path.read_text(encoding="utf-8") if path.is_file() else ""
    data: dict[str, Any] = json.loads(old_text) if old_text.strip() else {}
    if not isinstance(data, dict):
        data = {}
    servers = data.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        servers = {}
        data["mcpServers"] = servers
    servers["typepatch"] = {"command": command, "args": list(args)}
    new_text = json.dumps(data, indent=2) + "\n"
    return old_text, new_text


def _merge_codex_toml(path: Path, command: str, args: list[str]) -> tuple[str, str]:
    old_text = path.read_text(encoding="utf-8") if path.is_file() else ""
    args_lit = ", ".join(json.dumps(a) for a in args)
    cmd_lit = json.dumps(command)
    block = (
        "[mcp_servers.typepatch]\n"
        f"command = {cmd_lit}\n"
        f"args = [{args_lit}]\n"
    )
    if "[mcp_servers.typepatch]" in old_text:
        lines = old_text.splitlines(keepends=True)
        out: list[str] = []
        skipping = False
        inserted = False
        for ln in lines:
            stripped = ln.strip()
            if stripped.startswith("[") and stripped.endswith("]"):
                if stripped == "[mcp_servers.typepatch]":
                    skipping = True
                    if not inserted:
                        out.append(block)
                        inserted = True
                    continue
                skipping = False
            if not skipping:
                out.append(ln)
        new_text = "".join(out)
        if not new_text.endswith("\n"):
            new_text += "\n"
        return old_text, new_text

    sep = "\n" if old_text and not old_text.endswith("\n") else ""
    prefix = (old_text + sep + ("\n" if old_text.strip() else "")) if old_text else ""
    return old_text, prefix + block


def _unified_diff(path: Path, old_text: str, new_text: str) -> str:
    return "".join(
        difflib.unified_diff(
            old_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=f"a/{path.name}",
            tofile=f"b/{path.name}",
        )
    )


def _find_extension_zip(repo_root: Path) -> Path | None:
    dist_dir = repo_root / "plugins" / "ghidra_extension" / "dist"
    if not dist_dir.is_dir():
        return None
    zips = sorted(dist_dir.glob("*TypePatch*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    return zips[0] if zips else None


def plan_setup(
    *,
    home_dir: Path | None = None,
    appdata_dir: Path | None = None,
    ghidra_dir: Path | None = None,
    include_clients: list[str] | None = None,
) -> tuple[list[PlannedChange], Path | None]:
    """Build exact file edits & copies needed for MCP clients, skills, and Ghidra."""
    repo_root = Path(__file__).resolve().parent.parent
    home = home_dir or Path.home()
    cmd, args = resolve_mcp_command()
    changes: list[PlannedChange] = []

    client_paths = _mcp_client_paths(home_dir=home, appdata_dir=appdata_dir)
    for cname, cfg_path in client_paths.items():
        exists = cfg_path.is_file() or cfg_path.parent.is_dir()
        if not exists and not (include_clients and cname in include_clients):
            continue
        if cfg_path.suffix == ".toml":
            old_t, new_t = _merge_codex_toml(cfg_path, cmd, args)
        else:
            old_t, new_t = _merge_json_mcp_config(cfg_path, cmd, args)
        if old_t != new_t:
            changes.append(
                PlannedChange(
                    target=f"MCP config ({cname})",
                    path=cfg_path,
                    diff=_unified_diff(cfg_path, old_t, new_t),
                    new_content=new_t,
                )
            )

    skill_src = repo_root / "skills" / "typepatch" / "SKILL.md"
    if skill_src.is_file():
        skill_text = skill_src.read_text(encoding="utf-8")
        for agent_dir in (home / ".claude", home / ".codex", home / ".gemini"):
            if not agent_dir.is_dir():
                continue
            dst = agent_dir / "skills" / "typepatch" / "SKILL.md"
            old_t = dst.read_text(encoding="utf-8") if dst.is_file() else ""
            if old_t != skill_text:
                changes.append(
                    PlannedChange(
                        target=f"Agent skill ({agent_dir.name})",
                        path=dst,
                        diff=_unified_diff(dst, old_t, skill_text),
                        new_content=skill_text,
                    )
                )

    resolved_ghidra = ghidra_dir
    if resolved_ghidra is None:
        for env_key in ("GHIDRA_INSTALL_DIR", "GHIDRA_HOME"):
            val = os.environ.get(env_key)
            if val and Path(val).is_dir():
                resolved_ghidra = Path(val)
                break
        if resolved_ghidra is None and (repo_root / "tools" / "ghidra").is_dir():
            resolved_ghidra = repo_root / "tools" / "ghidra"

    ext_zip = _find_extension_zip(repo_root)
    ghidra_dest: Path | None = None
    if resolved_ghidra is not None and resolved_ghidra.is_dir() and ext_zip is not None:
        ghidra_ext_dir = resolved_ghidra / "Extensions" / "Ghidra"
        alt_ext_dir = resolved_ghidra / "Ghidra" / "Extensions"
        if not ghidra_ext_dir.parent.is_dir() and alt_ext_dir.is_dir():
            ghidra_ext_dir = alt_ext_dir
        ghidra_dest = ghidra_ext_dir / ext_zip.name
        if not ghidra_dest.is_file() or ghidra_dest.stat().st_size != ext_zip.stat().st_size:
            changes.append(
                PlannedChange(
                    target="Ghidra 12.2 extension zip",
                    path=ghidra_dest,
                    diff=f"--- a/{ext_zip.name}\n+++ b/{ghidra_dest}\n@@ copy extension zip @@\n",
                    copy_from=ext_zip,
                )
            )

    return changes, resolved_ghidra


def apply_setup_changes(changes: list[PlannedChange], backup_tag: str | None = None) -> list[str]:
    """Write planned config/skill/extension updates, creating .bak backups of existing files."""
    tag = backup_tag or time.strftime("%Y%m%d_%H%M%S")
    applied: list[str] = []
    for ch in changes:
        ch.path.parent.mkdir(parents=True, exist_ok=True)
        if ch.path.is_file():
            bak = ch.path.with_name(f"{ch.path.name}.{tag}.bak")
            shutil.copy2(ch.path, bak)
        if ch.copy_from is not None:
            shutil.copy2(ch.copy_from, ch.path)
        elif ch.new_content is not None:
            ch.path.write_text(ch.new_content, encoding="utf-8")
        applied.append(str(ch.path))
    return applied


def format_setup_plan(changes: list[PlannedChange], resolved_ghidra: Path | None = None) -> str:
    """Format planned MCP, skill, and Ghidra extension edits with unified diffs."""
    if not changes:
        gh_note = f" (Ghidra: {resolved_ghidra})" if resolved_ghidra else ""
        return f"[typepatch] Everything is already configured{gh_note}."
    parts = [f"TypePatch Setup Plan ({len(changes)} change(s)):"]
    if resolved_ghidra:
        parts.append(f"Detected Ghidra 12.2: {resolved_ghidra}")
    for idx, ch in enumerate(changes, 1):
        parts.append(f"\n[{idx}] {ch.target} -> {ch.path}")
        if ch.diff:
            parts.append(ch.diff.rstrip())
    return "\n".join(parts)
