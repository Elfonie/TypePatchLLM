"""One-command setup wizard for Claude Desktop, Claude Code, Cursor, Codex, Gemini & Ghidra."""

from __future__ import annotations

import contextlib
import difflib
import json
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from serving.doctor import _is_mcp_client_detected, _mcp_client_paths
from serving.model_hub import download_ghidra_extension, find_cached_ghidra_extension


@dataclass(frozen=True)
class PlannedChange:
    target: str
    path: Path
    diff: str
    new_content: str | None = None
    copy_from: Path | None = None
    remove_paths: tuple[Path, ...] = ()


def resolve_mcp_command(server_url: str | None = None) -> tuple[str, list[str]]:
    """Return an explicit launcher (command, args) safe for GUI apps like Claude Desktop."""
    args = ["mcp", "--transport", "stdio"]
    if server_url and server_url.rstrip("/") != "http://127.0.0.1:8080":
        args.extend(["--server", server_url])
    exe = shutil.which("typepatch") or shutil.which("typepatch.exe")
    if exe:
        return (str(Path(exe).resolve()), args)
    venv_exe = Path(sys.executable).parent / ("typepatch.exe" if os.name == "nt" else "typepatch")
    if venv_exe.is_file():
        return (str(venv_exe.resolve()), args)
    return (sys.executable, ["-m", "serving.cli", *args])


def _strip_jsonc(raw: str) -> str:
    """Strip // and /* */ comments and trailing commas from JSONC while preserving strings."""
    out: list[str] = []
    i = 0
    n = len(raw)
    in_str = False
    while i < n:
        ch = raw[i]
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                i += 1
                out.append(raw[i])
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and raw[i + 1] == "/":
            i += 2
            while i < n and raw[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and raw[i + 1] == "*":
            i += 2
            while i + 1 < n and not (raw[i] == "*" and raw[i + 1] == "/"):
                i += 1
            i = min(n, i + 2)
            continue
        out.append(ch)
        i += 1

    cleaned = "".join(out)
    # Remove trailing commas outside strings via another small scan.
    res: list[str] = []
    in_str = False
    j = 0
    m = len(cleaned)
    while j < m:
        ch = cleaned[j]
        if in_str:
            res.append(ch)
            if ch == "\\" and j + 1 < m:
                j += 1
                res.append(cleaned[j])
            elif ch == '"':
                in_str = False
            j += 1
            continue
        if ch == '"':
            in_str = True
            res.append(ch)
            j += 1
            continue
        if ch == ",":
            k = j + 1
            while k < m and cleaned[k] in " \t\r\n":
                k += 1
            if k < m and cleaned[k] in "}]":
                j += 1
                continue
        res.append(ch)
        j += 1
    return "".join(res)


def _merge_json_mcp_config(
    path: Path,
    command: str,
    args: list[str],
) -> tuple[str, str]:
    old_text = path.read_text(encoding="utf-8") if path.is_file() else ""
    if old_text.strip():
        try:
            data = json.loads(old_text)
        except json.JSONDecodeError:
            data = json.loads(_strip_jsonc(old_text))
    else:
        data = {}
    if not isinstance(data, dict):
        data = {}
    servers = data.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        servers = {}
        data["mcpServers"] = servers
    servers["typepatch"] = {"command": command, "args": list(args)}
    new_text = json.dumps(data, indent=2) + "\n"
    return old_text, new_text


_CODEX_SECTION_RE = re.compile(r"^\[mcp_servers\.typepatch\]\s*(?:#.*)?$")


def _merge_codex_toml(path: Path, command: str, args: list[str]) -> tuple[str, str]:
    old_text = path.read_text(encoding="utf-8") if path.is_file() else ""
    args_lit = ", ".join(json.dumps(a) for a in args)
    cmd_lit = json.dumps(command)
    block = (
        "[mcp_servers.typepatch]\n"
        f"command = {cmd_lit}\n"
        f"args = [{args_lit}]\n"
    )
    lines = old_text.splitlines(keepends=True)
    has_section = any(_CODEX_SECTION_RE.match(ln.strip()) for ln in lines)
    if has_section:
        out: list[str] = []
        skipping = False
        inserted = False
        for ln in lines:
            stripped = ln.strip()
            if _CODEX_SECTION_RE.match(stripped):
                skipping = True
                if not inserted:
                    out.append(block)
                    inserted = True
                continue
            if re.match(r"^\[[^\]]+\]\s*(?:#.*)?$", stripped):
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


def _find_extension_zip(repo_root: Path, *, allow_download: bool = False) -> Path | None:
    dist_dir = repo_root / "plugins" / "ghidra_extension" / "dist"
    if dist_dir.is_dir():
        zips = sorted(
            dist_dir.glob("*TypePatch*.zip"),
            key=lambda p: (p.name, p.stat().st_mtime),
            reverse=True,
        )
        if zips:
            return zips[0]
    cached = find_cached_ghidra_extension()
    if cached is not None:
        return cached
    if allow_download:
        with contextlib.suppress(Exception):
            return download_ghidra_extension()
    return None


def plan_setup(
    *,
    home_dir: Path | None = None,
    appdata_dir: Path | None = None,
    ghidra_dir: Path | None = None,
    include_clients: list[str] | None = None,
    server_url: str | None = None,
    allow_download: bool = False,
) -> tuple[list[PlannedChange], Path | None]:
    """Build exact file edits & copies needed for MCP clients, skills, and Ghidra."""
    repo_root = Path(__file__).resolve().parent.parent
    home = home_dir or Path.home()
    cmd, args = resolve_mcp_command(server_url=server_url)
    changes: list[PlannedChange] = []

    client_paths = _mcp_client_paths(home_dir=home, appdata_dir=appdata_dir)
    for cname, cfg_path in client_paths.items():
        exists = _is_mcp_client_detected(cname, cfg_path, home_dir=home)
        if not exists and not (include_clients and cname in include_clients):
            continue
        if cfg_path.suffix == ".toml":
            old_t, new_t = _merge_codex_toml(cfg_path, cmd, args)
        else:
            try:
                old_t, new_t = _merge_json_mcp_config(cfg_path, cmd, args)
            except json.JSONDecodeError as exc:
                print(
                    f"[typepatch] Skipping {cname} ({cfg_path}): invalid JSON ({exc})",
                    file=sys.stderr,
                )
                continue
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

    ext_zip = _find_extension_zip(repo_root, allow_download=allow_download)
    ghidra_dest: Path | None = None
    if resolved_ghidra is not None and resolved_ghidra.is_dir() and ext_zip is not None:
        ghidra_ext_dir = resolved_ghidra / "Extensions" / "Ghidra"
        alt_ext_dir = resolved_ghidra / "Ghidra" / "Extensions"
        if not ghidra_ext_dir.parent.is_dir() and alt_ext_dir.is_dir():
            ghidra_ext_dir = alt_ext_dir
        ghidra_dest = ghidra_ext_dir / ext_zip.name
        stale_zips: list[Path] = []
        if ghidra_ext_dir.is_dir():
            stale_zips = sorted(
                p
                for p in ghidra_ext_dir.glob("*TypePatch*")
                if p.is_file()
                and p.name.endswith((".zip", ".bak"))
                and p.resolve() != ghidra_dest.resolve()
            )
        needs_copy = (
            not ghidra_dest.is_file()
            or ghidra_dest.stat().st_size != ext_zip.stat().st_size
            or bool(stale_zips)
        )
        if needs_copy:
            remove_note = "".join(f"- old extension: {p.name}\n" for p in stale_zips)
            changes.append(
                PlannedChange(
                    target="Ghidra 12.2 extension zip",
                    path=ghidra_dest,
                    diff=(
                        f"{remove_note}--- a/{ext_zip.name}\n+++ b/{ghidra_dest}\n"
                        "@@ copy extension zip @@\n"
                    ),
                    copy_from=ext_zip,
                    remove_paths=tuple(stale_zips),
                )
            )

    return changes, resolved_ghidra


def apply_setup_changes(changes: list[PlannedChange], backup_tag: str | None = None) -> list[str]:
    """Write planned config/skill/extension updates, creating .bak backups of JSON/TOML configs."""
    tag = backup_tag or time.strftime("%Y%m%d_%H%M%S")
    applied: list[str] = []
    for ch in changes:
        ch.path.parent.mkdir(parents=True, exist_ok=True)
        for old_p in ch.remove_paths:
            with contextlib.suppress(OSError):
                old_p.unlink()
        if ch.copy_from is not None:
            if ch.copy_from.resolve() != ch.path.resolve():
                shutil.copy2(ch.copy_from, ch.path)
        elif ch.new_content is not None:
            if ch.path.is_file():
                bak = ch.path.with_name(f"{ch.path.name}.{tag}.bak")
                shutil.copy2(ch.path, bak)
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
