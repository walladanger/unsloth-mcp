# unsloth-mcp

An MCP server that lets other apps control a local Unsloth inference engine, so Unsloth can
replace LM Studio and Ollama. It runs one model at a time, for example
Qwen4-35B-A3B UD-Q8_K_XL with 512K context.

There are two ways an app uses it:

- **Control (MCP).** Any MCP client (Claude Code, Claude Desktop, Codex, Opencode, agent
  frameworks) can load or unload a model, change the context size, check status and memory,
  and send one-off chat or completion requests.
- **Inference (HTTP).** Coding agents that need the model as their main LLM talk straight to
  Unsloth's own OpenAI- and Anthropic-compatible API. The `connection_info` tool gives the
  URL, and the section "Pointing apps at the model" below has the settings for each app.

Unsloth's API has no endpoint to load or unload a model or change its context, so this
server **supervises the engine process**. It starts `unsloth run` with the flags you ask for,
waits until the model answers, and stops the whole process tree to unload.

## Tools

| Tool | What it does |
|---|---|
| `server_status` | State (stopped / starting / ready / failed / external), loaded model, settings, load time, GPU memory |
| `list_local_models` | GGUF files in your model folders (split files grouped, mmproj skipped) |
| `load_model` | Restart the engine with a model, context length, KV cache type, parallel slots, MTP, engram offload, extra llama-server flags |
| `unload_model` | Stop the engine and free VRAM and RAM |
| `chat` | Chat request to the loaded model, with Qwen thinking on or off |
| `complete` | Raw text completion |
| `get_logs` | Recent engine output, which is useful when a load fails |
| `connection_info` | OpenAI and Anthropic base URLs and model id for other apps |

## Install (Windows)

You need Python 3.11 or newer and Unsloth (Studio or Desktop) installed, so that
`unsloth run` works in a terminal.

```powershell
cd <this folder>
py -m venv .venv
.venv\Scripts\pip install .
mkdir $HOME\.unsloth-mcp
copy config.example.toml $HOME\.unsloth-mcp\config.toml
notepad $HOME\.unsloth-mcp\config.toml   # set model folders, model, port
.venv\Scripts\unsloth-mcp
```

The MCP endpoint is then `http://127.0.0.1:8765/mcp`. Keep this one process running. Every
app connects to it, so they all share the one loaded model instead of each starting its own.
Close Unsloth Studio's own server first, or give the two different ports.

## Connecting MCP clients

- **Claude Code:** `claude mcp add --transport http unsloth http://127.0.0.1:8765/mcp`
- **Codex** (`~/.codex/config.toml`):
  ```toml
  [mcp_servers.unsloth]
  url = "http://127.0.0.1:8765/mcp"
  ```
- **Claude Desktop** (`claude_desktop_config.json`). Desktop's config file launches
  commands, so bridge it to the shared server:
  ```json
  { "mcpServers": { "unsloth": { "command": "npx", "args": ["mcp-remote", "http://127.0.0.1:8765/mcp"] } } }
  ```
- **Anything else that speaks streamable HTTP MCP:** use the URL above.
- `unsloth-mcp --stdio` exists for a client that can only launch a stdio server. Each copy
  runs its own engine, though, so use it only when a single app is the only user.

## Pointing apps at the model (inference)

Call `connection_info` to get the exact values. With the defaults they are:

- OpenAI-compatible base URL: `http://127.0.0.1:8888/v1`
- Anthropic-compatible base URL: `http://127.0.0.1:8888`
- API key: your `sk-unsloth-...` key (Unsloth Settings, then API)

Example for **Claude Code** against the local model:

```powershell
$env:ANTHROPIC_BASE_URL="http://127.0.0.1:8888"
$env:ANTHROPIC_AUTH_TOKEN="sk-unsloth-..."
$env:ANTHROPIC_MODEL="<model id from connection_info>"
claude
```

Set these per terminal, so that a cloud Claude Code session in another window is unaffected.
Codex, Opencode and agent frameworks take a custom OpenAI-compatible provider with the
base URL and key above.

The ChatGPT and Claude apps (web and desktop) always use their own cloud model for the chat
itself. They can use the local model only through this MCP server's `chat` tool.

## Settings that matter for 512K context

All of these can be set in `config.toml` defaults or per `load_model` call.

- `context_length`: 524288 is 512K. Qwen4's native window is 1M.
- `cache_type_k` and `cache_type_v`: `q8_0` (the default here) roughly halves KV-cache memory
  compared with f16, and `q4_0` halves it again with some quality cost.
- `parallel`: the number of requests served at the same time. **The context is split between
  slots**, so 512K with `parallel = 4` gives each request 128K. To serve several agents at once
  with long context each, raise both together. You can also try llama.cpp's `--kv-unified`
  flag through `extra_args`, which lets the slots share one pool.
- `mtp`: Qwen4's multi-token-prediction draft decoding, roughly 1.3x faster.
- `offload_engram`: keeps Qwen4's 20B engram embeddings in system RAM. Unsloth says this
  saves about 30% of VRAM.

## If `unsloth run` will not take a local file

The default passes your local GGUF path to `unsloth run --model`. If your Unsloth version
only accepts Hugging Face names, you have two options. You can set `model` to
`unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL`, which uses Unsloth's download cache. Or you can set
`backend = "llama-server"` and point `command` at the `llama-server.exe` that ships with
Unsloth, which loads the file directly.

## Development

```bash
pip install -e .[test]
pytest
```

The tests run the real MCP server over HTTP against `tests/fake_engine.py`, a stand-in for
`unsloth run`.
