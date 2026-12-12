"""Unit tests for zero-friction v1.0 setup, doctor, model_hub, and Rust safety."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from serving import cli
from serving.doctor import run_doctor
from serving.go_guard import detect_rust_binary, detect_rust_in_payload
from serving.model_hub import (
    CALIBRATION_FILENAME,
    QUANT_FILENAMES,
    SHA256_FILENAME,
    download_v1_artifacts,
    find_best_gguf,
    find_calibration_file,
    find_llama_server,
    sha256_file,
)
from serving.setup_wizard import apply_setup_changes, format_setup_plan, plan_setup


def test_find_llama_server_respects_empty_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv("TYPEPATCH_LLAMA_SERVER", raising=False)
    assert find_llama_server() is None

    fake_bin = tmp_path / "custom" / "llama-server.exe"
    fake_bin.parent.mkdir(parents=True)
    fake_bin.write_bytes(b"MZ")
    found = find_llama_server(extra_dirs=[fake_bin.parent])
    assert found == fake_bin


def test_find_best_gguf_and_calibration_priority(tmp_path: Path) -> None:
    q8 = tmp_path / "typepatch-lfm3-1.7b-v1-Q8_0.gguf"
    q4 = tmp_path / "typepatch-lfm3-1.7b-v1-Q4_K_M.gguf"
    imatrix = tmp_path / "typepatch-imatrix.gguf"
    cal = tmp_path / CALIBRATION_FILENAME
    for p in (q8, q4, imatrix, cal):
        p.write_text("stub", encoding="utf-8")

    best = find_best_gguf(search_dirs=[tmp_path])
    assert best == q4
    assert find_calibration_file(search_dirs=[tmp_path]) == cal


def test_download_v1_artifacts_verifies_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload_bytes = b"GGUF_TEST_PAYLOAD"
    gguf_name = QUANT_FILENAMES["Q4_K_M"]
    tmp_src = tmp_path / "src"
    tmp_src.mkdir()
    src_gguf = tmp_src / gguf_name
    src_gguf.write_bytes(payload_bytes)
    good_sha = sha256_file(src_gguf)

    manifest_good = {gguf_name: {"sha256": good_sha}}

    def _fake_download(
        repo_id: str,
        filename: str,
        local_dir: str,
        force_download: bool = False,
        token: str | None = None,
    ) -> str:
        dst = Path(local_dir) / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        if filename == SHA256_FILENAME:
            dst.write_text(json.dumps(manifest_good), encoding="utf-8")
        elif filename == CALIBRATION_FILENAME:
            dst.write_text(json.dumps({"split_conformal": {"tau_apply": 0.45}}), encoding="utf-8")
        else:
            dst.write_bytes(payload_bytes)
        return str(dst)

    fake_hf = types.SimpleNamespace(hf_hub_download=_fake_download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    dest = tmp_path / "cache"
    arts = download_v1_artifacts(dest_dir=dest, verify_sha=True)
    assert arts["gguf"].is_file()
    assert arts["calibration"].is_file()
    assert arts["sha256"].is_file()

    manifest_good[gguf_name]["sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        download_v1_artifacts(dest_dir=dest, verify_sha=True)


def test_doctor_checks_and_cli_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    checks = run_doctor(
        daemon_url="http://127.0.0.1:9",
        llama_url="http://127.0.0.1:9",
        search_dirs=[tmp_path],
        home_dir=tmp_path,
        appdata_dir=tmp_path,
    )
    names = [c.name for c in checks]
    assert names == [
        "python_env",
        "llama_server",
        "model_and_calibration",
        "daemon_health",
        "ghidra_and_java",
        "mcp_clients",
    ]

    rc = cli.main(
        [
            "doctor",
            "--daemon-url",
            "http://127.0.0.1:9",
            "--server",
            "http://127.0.0.1:9",
            "--json",
        ]
    )
    assert rc in (0, 1)
    out = json.loads(capsys.readouterr().out)
    assert "checks" in out and len(out["checks"]) == 6


def test_setup_plan_and_apply_preserves_backups_and_claude_desktop(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    appdata = tmp_path / "appdata"
    fake_ghidra = tmp_path / "ghidra_12_2"
    (fake_ghidra / "Extensions" / "Ghidra").mkdir(parents=True)

    claude_desktop = appdata / "Claude" / "claude_desktop_config.json"
    claude_desktop.parent.mkdir(parents=True)
    claude_desktop.write_text(
        json.dumps({"mcpServers": {"other": {"command": "echo"}}}, indent=2),
        encoding="utf-8",
    )

    claude_code = home / ".claude.json"
    claude_code.parent.mkdir(parents=True)
    claude_code.write_text("{}", encoding="utf-8")
    (home / ".claude").mkdir(parents=True)

    cursor_cfg = home / ".cursor" / "mcp.json"
    cursor_cfg.parent.mkdir(parents=True)
    cursor_cfg.write_text("{}", encoding="utf-8")

    codex_cfg = home / ".codex" / "config.toml"
    codex_cfg.parent.mkdir(parents=True)
    codex_cfg.write_text('[projects."/tmp"]\ntrust_level = "trusted"\n', encoding="utf-8")

    gemini_cfg = home / ".gemini" / "settings.json"
    gemini_cfg.parent.mkdir(parents=True)
    gemini_cfg.write_text("{}", encoding="utf-8")

    changes, resolved = plan_setup(
        home_dir=home,
        appdata_dir=appdata,
        ghidra_dir=fake_ghidra,
    )
    assert resolved == fake_ghidra
    targets = [c.target for c in changes]
    assert "MCP config (Claude Desktop)" in targets
    assert "MCP config (Claude Code)" in targets
    assert "MCP config (Cursor)" in targets
    assert "MCP config (Codex CLI)" in targets
    assert "MCP config (Gemini CLI)" in targets
    assert "Agent skill (.claude)" in targets
    assert "Ghidra 12.2 extension zip" in targets

    summary_txt = format_setup_plan(changes, resolved_ghidra=resolved)
    assert "Claude Desktop" in summary_txt
    # Nothing modified during planning
    assert "typepatch" not in claude_desktop.read_text(encoding="utf-8")

    applied = apply_setup_changes(changes, backup_tag="unit")
    assert len(applied) == len(changes)

    bak = claude_desktop.with_name("claude_desktop_config.json.unit.bak")
    assert bak.is_file()
    assert "other" in bak.read_text(encoding="utf-8")

    desktop_after = json.loads(claude_desktop.read_text(encoding="utf-8"))
    assert "other" in desktop_after["mcpServers"]
    assert "typepatch" in desktop_after["mcpServers"]
    assert "[mcp_servers.typepatch]" in codex_cfg.read_text(encoding="utf-8")
    assert (home / ".claude" / "skills" / "typepatch" / "SKILL.md").is_file()
    copied_zips = list((fake_ghidra / "Extensions" / "Ghidra").glob("*TypePatch*.zip"))
    assert len(copied_zips) == 1

    # CLI dry-run exits cleanly
    rc = cli.main(["setup", "--dry-run"])
    assert rc == 0
    assert "Dry-run mode" in capsys.readouterr().out


def test_rust_detection_and_cli_rust_comment_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rust_bin = tmp_path / "hello_rs.bin"
    rust_bin.write_bytes(b"\x7fELF...__rust_alloc...rust_eh_personality...")
    assert bool(detect_rust_binary(rust_bin)) is True

    cpp_bin = tmp_path / "hello_cpp.bin"
    cpp_bin.write_bytes(b"\x7fELF..._Znwm...__cxa_atexit...")
    assert not detect_rust_binary(cpp_bin)

    assert detect_rust_in_payload(
        {"functions": [{"name": "core::panicking::panic", "code": "rust_begin_unwind();"}]}
    )
    assert not detect_rust_in_payload(
        {"functions": [{"name": "FUN_00401000", "code": "*(int *)(param_1 + 4) = 1;"}]}
    )

    seen_flags: list[bool] = []

    def _fake_apply(**kwargs: object) -> dict[str, object]:
        seen_flags.append(bool(kwargs.get("rust_comment_only")))
        return {"ok": True}

    monkeypatch.setattr(cli, "apply_plan_pipeline", _fake_apply)
    plan_p = tmp_path / "plan.json"
    plan_p.write_text("{}", encoding="utf-8")
    assert cli.main(["apply-plan", str(rust_bin), str(plan_p), "--out", str(tmp_path)]) == 0
    assert cli.main(
        [
            "apply-plan",
            str(rust_bin),
            str(plan_p),
            "--out",
            str(tmp_path),
            "--no-rust-comment-only",
        ]
    ) == 0
    assert seen_flags == [True, False]
