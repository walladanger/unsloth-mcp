# Start unsloth-mcp (with its tray icon) when you sign in to Windows.
#
#   .\scripts\install-startup.ps1            # add to Startup
#   .\scripts\install-startup.ps1 -Load      # ...and load the default model at sign-in
#   .\scripts\install-startup.ps1 -Remove    # take it out of Startup
#
# Run from the unsloth-mcp folder after:  .venv\Scripts\pip install ".[tray]"
param([switch]$Load, [switch]$Remove, [string]$Config = "")
$ErrorActionPreference = "Stop"
$startup = [Environment]::GetFolderPath("Startup")
$link = Join-Path $startup "unsloth-mcp.lnk"

if ($Remove) {
    if (Test-Path $link) { Remove-Item $link; Write-Host "Removed $link" }
    else { Write-Host "Not in Startup." }
    exit 0
}

$root = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $root ".venv\Scripts\unsloth-mcp-tray.exe"
if (-not (Test-Path $exe)) {
    throw "Not found: $exe. Run:  .venv\Scripts\pip install `".[tray]`"  in $root first."
}
$arguments = @()
if ($Load) { $arguments += "--load" }
if ($Config) { $arguments += @("--config", "`"$Config`"") }

$shell = New-Object -ComObject WScript.Shell
$sc = $shell.CreateShortcut($link)
$sc.TargetPath = $exe
$sc.Arguments = $arguments -join " "
$sc.WorkingDirectory = $root
$sc.Description = "unsloth-mcp: local model server and tray icon"
$sc.Save()
Write-Host "Added to Startup: $link"
Write-Host "Starting it now..."
Start-Process -FilePath $exe -ArgumentList $arguments -WorkingDirectory $root
