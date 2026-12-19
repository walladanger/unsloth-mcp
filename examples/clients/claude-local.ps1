# Start Claude Code on the local Unsloth model, in this PowerShell window only.
# Other windows (and Claude Code's cloud models) are not affected.
#
#   .\claude-local.ps1                 # local model
#   .\claude-local.ps1 -Port 8889      # the second model, if you loaded two
#   .\claude-local.ps1 -- --resume     # anything after -- goes to claude
#
# Needs: unsloth-mcp running with a model loaded, and UNSLOTH_API_KEY set to the engine's
# sk-unsloth-... key (see examples/clients/README.md).
param(
    [int]$Port = 8888,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$ClaudeArgs
)
$ErrorActionPreference = "Stop"
$base = "http://127.0.0.1:$Port"
if (-not $env:UNSLOTH_API_KEY) { throw "Set UNSLOTH_API_KEY to your sk-unsloth-... key first." }
try {
    $models = Invoke-RestMethod "$base/v1/models" -Headers @{ Authorization = "Bearer $env:UNSLOTH_API_KEY" }
} catch {
    throw "No model is answering on $base. Load one from http://127.0.0.1:8765/ first."
}
$model = $models.data[0].id
Write-Host "Claude Code -> $model at $base"

$env:ANTHROPIC_BASE_URL = $base
$env:ANTHROPIC_AUTH_TOKEN = $env:UNSLOTH_API_KEY
$env:ANTHROPIC_MODEL = $model
# Claude Code also calls a small model for background work; point those at the same model.
$env:ANTHROPIC_DEFAULT_HAIKU_MODEL = $model
$env:ANTHROPIC_DEFAULT_SONNET_MODEL = $model
$env:ANTHROPIC_DEFAULT_OPUS_MODEL = $model
$env:CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC = "1"
claude @ClaudeArgs
