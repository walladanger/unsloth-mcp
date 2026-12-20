# Share one local Unsloth MCP between Codex and OpenCode

Start the server on the Windows PC that has the models:

```powershell
.\.venv\Scripts\unsloth-mcp.exe --host 127.0.0.1 --port 8765
```

Use one running MCP server for both clients so both can see the same managed instances. Starting the server does not load a model. Never forward port 8765 or the engine ports to the public internet: the control service can start and stop engines.

## Codex

Merge [codex.toml](codex.toml) into the global Codex configuration, or register the same URL:

```powershell
codex mcp add unsloth --url http://127.0.0.1:8765/mcp
codex mcp get unsloth
```

If it already exists, check its URL instead of registering it again. Start a fresh local Codex session to pick up configuration changes.

## OpenCode v2

Merge [opencode.json](opencode.json) into OpenCode's settings without replacing existing providers, or run:

```powershell
opencode mcp add unsloth --global --url http://127.0.0.1:8765/mcp
opencode mcp list
```

The example uses OpenCode v2's `mcp.servers` layout. Keep any existing inference provider entries untouched.

## Android

Connect the phone to the PC-side Codex or OpenCode session using your paired Android client over a private network such as Tailscale. The MCP URL remains `127.0.0.1` **on the PC**, not on the phone. This repository does not provide Android pairing or a replacement coding client.

First ask the PC-side session for Unsloth's `server_status`. Load or unload only an explicitly named model/instance; never stop all instances as a connection test. Once loaded, `connection_info` reports that instance's separate OpenAI-compatible inference endpoint. Using that endpoint as a coding model provider is optional and distinct from enabling MCP tools. If the model ports are already in use by another service, pick a free local range under `[engine]` and restart only the idle MCP. Keep the engine and MCP bound to loopback.
