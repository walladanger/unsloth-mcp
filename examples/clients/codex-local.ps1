# Start Codex on the local Unsloth model, in this PowerShell window only.
# Your normal `codex` (cloud models) keeps its own settings.
#
#   .\codex-local.ps1                  # local model
#   .\codex-local.ps1 -Port 8889       # the second model, if you loaded two
#
# Needs: unsloth-mcp running with a model loaded, and UNSLOTH_API_KEY set.
# Codex talks to providers over the OpenAI Responses API (/v1/responses). llama-server
# provides it; if a load reports 404 on /v1/responses, see examples/clients/README.md.
param(
    [int]$Port = 8888,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$CodexArgs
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
Write-Host "Codex -> $model at $base"

codex `
    -c 'model_providers.unsloth.name="Unsloth (local)"' `
    -c "model_providers.unsloth.base_url=`"$base/v1`"" `
    -c 'model_providers.unsloth.env_key="UNSLOTH_API_KEY"' `
    -c 'model_providers.unsloth.wire_api="responses"' `
    -c 'model_provider="unsloth"' `
    -c "model=`"$model`"" `
    @CodexArgs
