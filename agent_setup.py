"""Install TypePatch locally, exercise MCP with a fixture and print client settings."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".typepatch-env"
BIN = ENV / ("Scripts" if os.name == "nt" else "bin")
PYTHON = BIN / ("python.exe" if os.name == "nt" else "python")
CLI = BIN / ("typepatch.exe" if os.name == "nt" else "typepatch")
SAMPLE = ROOT / "examples" / "extracted_game_entity.json"


def request(number, method, **params):
    return {"jsonrpc": "2.0", "id": number, "method": method, "params": params}


def check_demo():
    """Check the real stdio entry point without a model, a GPU or Ghidra."""
    with tempfile.TemporaryDirectory(prefix="typepatch-check-") as directory:
        messages = [
            request(
                1,
                "initialize",
                protocolVersion="2025-03-26",
                capabilities={},
                clientInfo={"name": "typepatch-check", "version": "1"},
            ),
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            request(2, "tools/list"),
            request(
                3,
                "tools/call",
                name="sweep_binary",
                arguments={"extracted_json": str(SAMPLE), "out_dir": directory},
            ),
        ]
        run = subprocess.run(
            [str(CLI), "mcp", "--transport", "stdio", "--backend", "heuristic"],
            input="".join(json.dumps(msg) + "\n" for msg in messages),
            cwd=directory,
            text=True,
            stdout=subprocess.PIPE,
            check=True,
            timeout=90,
        )
        replies = [json.loads(line) for line in run.stdout.splitlines()]
        if [msg.get("id") for msg in replies] != [1, 2, 3]:
            raise RuntimeError("Unexpected MCP response sequence")
        for msg in replies:
            if "error" in msg or msg["result"].get("isError"):
                raise RuntimeError(str(msg))
        names = {tool["name"] for tool in replies[1]["result"]["tools"]}
        if not {"sweep_binary", "get_struct", "recover_function", "apply_plan"} <= names:
            raise RuntimeError(f"Missing MCP tools. Found {names}")
        result = json.loads(replies[2]["result"]["content"][0]["text"])
        if not result.get("structs") or not all(
            Path(result[key]).is_file() for key in ("header_path", "plan_path")
        ):
            raise RuntimeError("Sample did not produce a struct, plan and header")
        print(f"MCP check passed. Rule-based example found {len(result['structs'])} structs.")
        print("This checks the connection and export only. No model or Ghidra was used.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Print rule-based demo settings")
    parser.add_argument("--serve", action="store_true", help="Start local inference after setup")
    parser.add_argument("--ghidra", type=Path, help="Ghidra folder to include in MCP settings")
    args = parser.parse_args()
    if sys.version_info < (3, 12):  # noqa: UP036 - runs before installation
        parser.error("Use Python 3.12 or newer")
    if args.demo and args.serve:
        parser.error("The demo does not use a model server")
    home = args.ghidra or os.environ.get("GHIDRA_HOME")
    extra = {}
    if home and not args.demo:
        folder = Path(home).expanduser().resolve()
        launcher = "analyzeHeadless.bat" if os.name == "nt" else "analyzeHeadless"
        if not (folder / "support" / launcher).is_file():
            parser.error(f"Cannot find support/{launcher} in {folder}")
        extra["GHIDRA_HOME"] = str(folder)
    if not PYTHON.is_file():
        venv.create(ENV, with_pip=True)
    if not CLI.is_file():
        subprocess.run([str(PYTHON), "-m", "pip", "install", "-e", str(ROOT)], check=True)
    if args.serve:
        return subprocess.call([str(CLI), "serve"], cwd=ROOT)
    check_demo()
    flags = ["mcp", "--transport", "stdio"]
    if args.demo:
        flags.extend(["--backend", "heuristic"])
    server = {"command": str(CLI), "args": flags}
    if extra:
        server["env"] = extra
    print(f"\nExample input: {SAMPLE}")
    print("Mode:", "demo (rules only)" if args.demo else "local model (start separately)")
    print("\nJSON client settings (merge only the typepatch entry):")
    print(json.dumps({"mcpServers": {"typepatch": server}}, indent=2, ensure_ascii=False))
    print("\nCodex TOML:\n[mcp_servers.typepatch]")
    for key in ("command", "args"):
        print(f"{key} = {json.dumps(server[key], ensure_ascii=False)}")
    if extra:
        print("[mcp_servers.typepatch.env]")
        print("GHIDRA_HOME = " + json.dumps(extra["GHIDRA_HOME"], ensure_ascii=False))
    print("\nNo client settings were changed. Restart the client after adding the entry.")
    if not args.demo:
        print("For local inference run: python agent_setup.py --serve")


if __name__ == "__main__":
    sys.exit(main())
