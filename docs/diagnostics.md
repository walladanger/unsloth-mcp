# Troubleshooting the controller and mini app

Right-click the tray icon and choose **Diagnostics**, or open the panel and
select **Refresh events** under Diagnostics. Use **Errors only** to filter
the view. **Save report** exports the entire displayed snapshot (including
non-error events) and current tab's event history as JSON. Refresh first.
If offline, the last server snapshot can be stale. Browser events live
only in this tab. No report is uploaded automatically.

Use the MCP tool `get_diagnostics(limit=100)` for the current server run.
The limit is clamped to 1–300 events. The HTTP report is loopback-only.
Like other MCP tools, access to the tool depends on who can reach your
controller. Keep it on loopback.

### Startup and recovery

If startup fails before the panel opens, open
`%USERPROFILE%\.unsloth-mcp\diagnostics` directly. Read tray.jsonl and
server.jsonl in UTC order. Each has three backups of about 2 MB each,
plus its active file. The tray child PID identifies a spawned server.
An attach event means it reused an existing server.

- config.failed — check TOML syntax and data types.
- server.import.failed or tray.ui.unavailable — verify the environment and tray extras.
- http.bind without a reachable panel — check the port, process and original server log.
  lifespan.ready means initialization completed, not that the socket accepted a connection.
- engine.wait_timeout — check server_status before retrying. The model may still load.
- profile.rollback — check remaining workers and per-engine logs before retrying.
- refresh.failed — check the browser tab and server connection separately.

To capture more stack locations and routine tool timing, set
`$env:UNSLOTH_MCP_DEBUG = '1'` in PowerShell before starting the process.
Remove the variable and restart to return to normal. Durations are milliseconds.
The new events omit prompts, model paths, credentials, raw exceptions and replies.
Review diagnostic metadata before sharing. Existing raw console and engine
logs are separate and may contain sensitive data. Startup events begin at
Python entry into main. Interpreter failures, earlier import errors, forced
termination and power loss can leave gaps.
