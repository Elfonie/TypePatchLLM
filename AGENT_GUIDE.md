# Use TypePatch from your AI agent

Ask about a field in a compiled program, get a proposed type, then ask your agent to show the code behind its guess. You can do all of this in chat. Ghidra runs in the background when you give TypePatch a binary.

**Already in a coding agent?** Paste this into the chat to try the example first.

> Set up TypePatch from https://github.com/Elfonie/TypePatchLLM in its own folder. Read AGENT_GUIDE.md, then run python agent_setup.py --demo. Use only the bundled example. Show me the TypePatch entry for this client before changing any settings. Once connected, explain what the field at 0x14 in function 0x1012e0 might be. Show me the evidence and what’s uncertain.

Your agent needs local terminal and file access to install it. If it only has chat access, follow the steps below yourself. After setup, an MCP client can call TypePatch directly. MCP is the connection that lets your agent use local tools.

## 1. Try it without a model

Install Git and Python 3.12 or newer, including `venv` and `pip`. In a terminal, run the following. Substitute `python3` for `python` if needed.

```bash
git clone https://github.com/Elfonie/TypePatchLLM.git
cd TypePatchLLM
python agent_setup.py --demo
```

This creates `.typepatch-env` inside the checkout, installs TypePatch and its Python dependencies, and runs an MCP test using [ten pre-extracted functions](examples/extracted_game_entity.json). It prints the sample path and client settings. Keep the checkout in place.

**The demo uses simple rules.** It tests the connection and writes sample results in a temporary folder. It doesn’t download the model, install Ghidra or edit your client. For model predictions, follow step 3.

## 2. Connect one client

Copy the **typepatch** entry from the printed settings into the client you use. Keep the existing servers. If your agent handles configuration, ask it to merge only that entry. Don’t paste the entire terminal log into a config file.

| Client | Where to put the entry |
| --- | --- |
| Codex | Use the TOML block in `~/.codex/config.toml` |
| Claude Code | Use the JSON block in the project’s `.mcp.json` |
| Claude Desktop | In **Settings → Developer → Edit Config**, merge the JSON entry under `mcpServers` |
| Cursor | Use the JSON entry in `~/.cursor/mcp.json` |
| Gemini CLI | Use the JSON entry in `~/.gemini/settings.json` |

Restart the client or reload its MCP connections. Check that TypePatch lists four tools. If the agent can’t see the checkout, give it the absolute **Example input** path printed by the installer.

> Use TypePatch’s sweep_binary with the example JSON as extracted_json and a new output folder. Inspect the struct shared by 0x1012e0 and 0x101310 with get_struct. What changes at offset 0x14? Show the two code lines that support your answer. Save the C header and tell me where it is.

**What a useful answer looks like**

> The field at +0x14 is a float. One function subtracts from it and plays a death sound when the result reaches zero or below. Another adds to it and caps it at +0x18. I’d call these health and max_health for now. Those names are guesses based on behavior.

The agent can check this against the [example source](examples/game_entity.cpp). The names come from interpreting the code. TypePatch itself returns the layout, offsets and types.

## 3. Switch to the local model

Install [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) and make sure `llama-server` is on PATH. The first launch needs an internet connection for the 1.16 GiB Q4 model and calibration file.

- **If you have extracted JSON**, run `python agent_setup.py`. You can use the model without Ghidra.
- **If you have a compiled program**, install Ghidra 12.2 and JDK 25. Run `python agent_setup.py --ghidra "/path/to/ghidra_12.2_PUBLIC"` with your Ghidra installation folder. The helper checks for the headless launcher. You don’t need the CodeBrowser plugin.

Replace the old TypePatch entry with the newly printed one and reload the client. Check that `--backend heuristic` is gone. From the checkout, start the model in a separate terminal and leave it running.

```bash
python agent_setup.py --serve
```

Wait for `TypePatch daemon listening`. Now try the same example again or give your agent a local path to a program you own or have permission to inspect.

> Use TypePatch on the build I’ve specified. Start with up to 10 functions, use a fresh output directory and report any Ghidra errors. Show one recovered struct, which functions use it, and which fields you’re unsure about. Give me the header and report paths. Don’t run apply_plan.

## Ask follow-up questions without another sweep

Keep `plan.json` after the first run. If the build hasn’t changed, give your agent the plan path and a struct name from the sweep. For example, replace the placeholders in this prompt.

> Open the TypePatch plan at [path] with get_struct for [struct name]. Which functions use the field at +0x14? Check only the relevant functions in extracted.json. Quote the lines that support your answer. Don’t rerun the sweep or paste the entire header.

`get_struct` reads the saved plan without calling a model. It lists the functions associated with the struct. The agent still has to check which ones use that particular field. This keeps the conversation focused and can reduce how much code you send to a hosted agent. Your provider may count tool results and replies toward your usage limits.

## What happens to my files?

A binary sweep imports a copy into a temporary Ghidra project, applies the proposed types there and saves the results. It doesn’t edit the executable or an open CodeBrowser project. To work interactively in Ghidra, use the [plugin](README.md#2-install-the-ghidra-extension).

| File | What to look for |
| --- | --- |
| `recovered_types.h` | Proposed C structs and field offsets |
| `report.md` | Coverage, conflicts and application errors |
| `plan.json` | Machine-readable types and where they came from |
| `after.json` | Ghidra’s decompiled output after a binary sweep |

**Privacy.** TypePatch inference runs locally. Your agent may send tool responses, code or paths to its provider. For confidential inputs, check your client’s data settings and use a fully local agent when needed.

## If something goes wrong

- **No tools listed.** Confirm the client can run the exact command printed by the helper. Rerun setup if you moved the folder. Running the helper tests the server independently of your client.
- **Model connection refused.** Keep `--serve` running. MCP uses the model on port 8080. The Ghidra plugin uses port 8765. Check for an unrelated model on 8080.
- **Missing Ghidra scripts.** Use this source checkout. The v1.0 wheel alone lacks the headless Java scripts. Check the client’s `GHIDRA_HOME` and JDK installation.
- **No MCP support.** An agent with shell access can use the [CLI instructions](skills/typepatch/SKILL.md) instead.

[Agent tool reference](skills/typepatch/SKILL.md) · [Results and limitations](benchmarks/RESULTS.md) · [Model downloads](https://huggingface.co/Elfonie/typepatch-lfm3-1.7b-v2)
