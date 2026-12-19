# Connecting your apps

Every app talks to the local model in one or both of two ways:

| What | Address | Used for |
|---|---|---|
| **Control** (MCP) | `http://127.0.0.1:8765/mcp` | load or unload models, check status, presets, logs |
| **Inference** (the model itself) | OpenAI: `http://127.0.0.1:8888/v1`, Anthropic: `http://127.0.0.1:8888` | the app's chat or coding model |

The second model, if you load two, is on port `8889`. `connection_info` (or the control
panel) shows the exact model id for each.

Start the server on the Windows PC that has the models:

```powershell
.\.venv\Scripts\unsloth-mcp.exe --host 127.0.0.1 --port 8765
```

Use one running MCP server for every client so they all see the same managed instances.
Starting the server does not load a model. Never forward port 8765 or the engine ports to the
public internet: the control service can start and stop engines and has no login.

## One API key for every app

Inference calls need the engine's `sk-unsloth-...` key. Set it once as a user environment
variable, so the server and every app read the same value and it survives reloads:

```powershell
setx UNSLOTH_API_KEY "sk-unsloth-..."   # then open a new terminal
```

unsloth-mcp passes this key to the engine on every load (`--api-key`). The files below read
it from `UNSLOTH_API_KEY` wherever the app allows; the UFO file needs it pasted in.

## Quick reference

| App | Control (MCP) | Local model | Files |
|---|---|---|---|
| Claude Code CLI | `claude mcp add` | `claude-local.ps1` | |
| Claude Desktop | `mcp-remote` bridge | not supported | `claude_desktop_config.json` |
| Codex CLI and app | `[mcp_servers.unsloth]` | `codex-local.ps1` or a profile | `codex.toml`, `codex-unsloth.config.toml` |
| OpenCode | `mcp.servers.unsloth` | custom provider | `opencode.json`, `opencode-provider.json` |
| Microsoft UFO | `mcp.yaml` http server | `agents.yaml` | `ufo-mcp.yaml`, `ufo-agents.yaml` |
| Atomic Agents | `fetch_mcp_tools` | instructor + OpenAI client | `atomic_agents_unsloth.py` |
| ChatGPT | not yet (needs public HTTPS) | not supported | |
| Any other app | streamable HTTP MCP URL | OpenAI-compatible base URL | |

## Claude Code (CLI)

Control:

```powershell
claude mcp add --transport http --scope user unsloth http://127.0.0.1:8765/mcp
```

Local model: run [claude-local.ps1](claude-local.ps1) instead of `claude`. It reads the
loaded model's id, sets `ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN` and the model variables
for that window only, and starts Claude Code. Every other window keeps using the cloud models,
so you can run both side by side. Use `-Port 8889` for a second loaded model.

## Claude Desktop

Claude Desktop's connectors need a public HTTPS address, so add unsloth-mcp through the
desktop config file with the `mcp-remote` bridge (needs Node.js). Merge
[claude_desktop_config.json](claude_desktop_config.json) into
`%APPDATA%\Claude\claude_desktop_config.json` and restart Claude Desktop. The Unsloth tools
then appear in chats. Claude Desktop always answers with Anthropic's cloud models; it can't use
the local model as its own model.

## Codex (CLI and app)

Control: merge [codex.toml](codex.toml) into `%USERPROFILE%\.codex\config.toml`, or run:

```powershell
codex mcp add unsloth --url http://127.0.0.1:8765/mcp
codex mcp get unsloth
```

If it already exists, check its URL instead of registering it again. Start a fresh Codex
session to pick up configuration changes.

Local model, two options:

- Run [codex-local.ps1](codex-local.ps1) instead of `codex`. It reads the model id and passes
  the provider settings for that run only.
- Or copy [codex-unsloth.config.toml](codex-unsloth.config.toml) to
  `%USERPROFILE%\.codex\unsloth.config.toml`, set `model` to the loaded id, and run
  `codex --profile unsloth`.

Plain `codex` stays on your cloud account either way. Codex reaches providers through the
OpenAI Responses API (`/v1/responses`). llama-server provides it; if Codex reports a 404 on
`/v1/responses`, switch unsloth-mcp to `backend = "llama-server"` in `[engine]`.

## OpenCode v2

Control: merge [opencode.json](opencode.json) into OpenCode's settings without replacing
existing providers, or run:

```powershell
opencode mcp add unsloth --global --url http://127.0.0.1:8765/mcp
opencode mcp list
```

The example uses OpenCode v2's `mcp.servers` layout.

Local model: merge [opencode-provider.json](opencode-provider.json) into the same settings
file. It adds an `unsloth` provider through OpenCode's OpenAI-compatible package, reading the
key from `UNSLOTH_API_KEY`. Change the key under `models` to the loaded model's id, then pick
it with `/models`. Keep any existing provider entries untouched.

## Microsoft UFO

Control: merge [ufo-mcp.yaml](ufo-mcp.yaml) into `config/ufo/mcp.yaml`. It gives the
HostAgent the Unsloth tools as the `UnslothControl` namespace.

Local model: merge [ufo-agents.yaml](ufo-agents.yaml) into `config/ufo/agents.yaml`, paste your
key into `API_KEY`, and set `API_MODEL` to the loaded id. UFO normally sends screenshots.
`VISUAL_MODE` is off in the example so it works with a text-only model; turn it on only if the
loaded model accepts images.

## Atomic Agents

[atomic_agents_unsloth.py](atomic_agents_unsloth.py) shows both: `fetch_mcp_tools` turns the
Unsloth tools into Atomic Agents tools, and an agent runs on the local model through
instructor's OpenAI client in JSON mode. Run it in the agent project's own virtual environment
(`pip install atomic-agents openai instructor`), since Atomic Agents pins an older MCP SDK
than unsloth-mcp.

Atomic Agents currently drops the fields of free-form tool results, so the script includes a
small `call_unsloth()` helper that returns the full result of any Unsloth tool.

## ChatGPT

ChatGPT's connectors run in OpenAI's cloud and can only reach a public HTTPS address, so they
can't see `127.0.0.1`. Exposing unsloth-mcp through a tunnel is not safe yet, because it has no
login. ChatGPT can't use a local model as its own model either.

## Any other app (Orchestrator, Rakazo, DeepSeek clients, ...)

- If the app takes an MCP server by URL (streamable HTTP), use `http://127.0.0.1:8765/mcp`.
- If it only launches MCP servers as commands, use the bridge:
  `npx -y mcp-remote http://127.0.0.1:8765/mcp`.
- For the model, choose the app's "OpenAI-compatible" or "custom OpenAI" provider with base
  URL `http://127.0.0.1:8888/v1`, the key from `UNSLOTH_API_KEY`, and the model id from
  `connection_info`. Apps that ask for an Anthropic endpoint use `http://127.0.0.1:8888`.

## Android

Connect the phone to the PC-side Codex or OpenCode session using your paired Android client
over a private network such as Tailscale. The MCP URL remains `127.0.0.1` **on the PC**, not
on the phone. This repository does not provide Android pairing or a replacement coding client.

First ask the PC-side session for Unsloth's `server_status`. Load or unload only an explicitly
named model/instance; never stop all instances as a connection test. Once loaded,
`connection_info` reports that instance's separate OpenAI-compatible inference endpoint. Using
that endpoint as a coding model provider is optional and distinct from enabling MCP tools. If
the model ports are already in use by another service, pick a free local range under
`[engine]` and restart only the idle MCP. Keep the engine and MCP bound to loopback.
