---
name: typepatch
description: Recover C, C++, and Rust composite structs, vtable pointers, parameter/local types, and semantic names from stripped binaries using TypePatch's neuro-symbolic pipeline (Ghidra 12.2 + LFM3-1.7B + Union-Find stitcher).
---

# TypePatch v1.0 Agent & CLI Workflow

Use TypePatch whenever an AI agent or analyst needs recovered composite `struct` definitions, class layouts, pointer graphs, or decompiler cleanups for a compiled **C, C++, or Rust** binary (`ELF`, `PE`, or `Mach-O` across `x86`, `x64`, `ARM32`, `ARM64`).

> **Scope & Safety Guards:**
> - **Go binaries:** `.gopclntab` / `.go.buildinfo` binaries are rejected pre-flight with exit code `4` (or `isError: true` in MCP) unless `--force-go` is passed.
> - **Rust comment-only default:** `--rust-comment-only` defaults to `True` in v1.0 (`--no-rust-comment-only` overrides) so Rust struct fields emit as harmless `[TypePatch Rust]` EOL comments without mutating Ghidra's DataTypeManager structs.

---

## 1. Zero-Friction Setup & Model Download

- **`typepatch download`:** Pulls the default `1.16 GiB` `typepatch-lfm3-1.7b-v1-Q4_K_M.gguf` and `typepatch_v1_calibration.json` from Hugging Face (`Elfonie/typepatch-lfm3-1.7b-v1`) into `~/.cache/typepatch/` with SHA-256 verification.
- **`typepatch doctor [--json]`:** Verifies Python env, `llama-server` + GPU backend, GGUF + calibration integrity, daemon/inference health, `GHIDRA_INSTALL_DIR` / Java 25, and MCP configs (Claude Desktop, Claude Code, Cursor, Codex CLI, Gemini CLI).
- **`typepatch setup [--dry-run] [--yes] [--ghidra DIR]`:** Previews unified diffs, backs up existing configs with `.bak`, writes `typepatch mcp --transport stdio` (including Claude Desktop `%APPDATA%/Claude/claude_desktop_config.json` on Windows and macOS/Linux equivalents), installs `SKILL.md`, and copies `ghidra_12.2_PUBLIC_20261211_TypePatch.zip` into Ghidra's `Extensions/Ghidra/` folder.
- **`typepatch serve`:** Auto-discovers `llama-server`, auto-downloads `typepatch-lfm3-1.7b-v1-Q4_K_M.gguf` + `typepatch_v1_calibration.json` on first run (`--no-download` disables auto-pull), launches `llama-server` with `-c 65536 -cb -np 4 -fa on --jinja`, and serves the Ghidra HTTP daemon on `127.0.0.1:8765`. Exits with code `3` and a single copy-paste install command if `llama-server` is missing.

---

## 2. CLI Quick Reference

### `typepatch sweep <binary_path> --json`
One-command headless extraction, constrained LLM inference (`Q4_K_M` + `llguidance`), 2-pass cross-function Union-Find stitching, and C header export (`recovered_types.h` + `plan.json` + `report.md`).

- **Strict stdout/stderr contract:** Under `--json`, `stdout` emits **exactly one JSON object**; progress/logs go strictly to `stderr`.
- **Optional headless apply:** Pass `--apply` to write recovered structs and signatures directly into Ghidra (`after.json`) with `SourceType.USER_DEFINED` preservation (`--rust-comment-only` default on Rust).
- **Fast pre-extracted mode:** Pass `--extracted <extracted.json>` alongside `<binary_path>` to skip Ghidra extraction.

#### Deterministic Exit Codes
| Code | Meaning | Agent Next Action |
|---|---|---|
| `0` | Success (`plan.json` and `recovered_types.h` written) | Inspect `structs` / `header_path` in the JSON output |
| `2` | Invalid arguments or input file not found | Fix file path or flags |
| `3` | Inference server (`llama-server`) unreachable or missing | Run `typepatch doctor` or start `typepatch serve` |
| `4` | Unsupported Go binary detected pre-flight | Report Go rejection (`--force-go` overrides) |
| `5` | Ghidra headless or internal pipeline failure | Read `stderr` tail for Ghidra/runtime error |

---

## 3. MCP Server (`stdio` or Streamable HTTP `/mcp`)

Run `typepatch mcp` (`--transport stdio` for Claude Desktop, Claude Code, Cursor, Codex CLI, Gemini CLI; or `--transport http --port 8766` for Streamable HTTP at `POST /mcp`).

| Tool | Purpose | Key Parameters |
|---|---|---|
| `sweep_binary` | Run Go guard + extract + infer + Union-Find stitch + export `recovered_types.h` | `binary_path` or `extracted_json`, `out_dir`, `workers`, `min_confidence` |
| `recover_function` | Fast single-function type recovery + C typedef preview | `function_input` or `(func_addr, extracted_json)` |
| `get_struct` | Fetch C typedef, field offsets, types, and cross-function origins | `struct_name`, optional `plan_path` |
| `apply_plan` | Apply an approved `plan.json` cleanly via headless Ghidra | `binary_path`, `plan_path`, optional `min_confidence` |

### Example MCP Client Configuration (`claude_desktop_config.json` / `.mcp.json`)
```json
{
  "mcpServers": {
    "typepatch": {
      "command": "typepatch",
      "args": ["mcp", "--transport", "stdio"]
    }
  }
}
```
