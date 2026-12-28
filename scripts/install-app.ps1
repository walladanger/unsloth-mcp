# Add the control panel to the Start menu as an app.
#
#   .\scripts\install-app.ps1            # Start menu
#   .\scripts\install-app.ps1 -Desktop   # ...and an icon on the desktop
#   .\scripts\install-app.ps1 -Remove    # take both away
#
# Run from the unsloth-mcp folder after:  .venv\Scripts\pip install ".[app]"
param([switch]$Desktop, [switch]$Remove, [string]$Config = "")
$ErrorActionPreference = "Stop"
$start = Join-Path ([Environment]::GetFolderPath("Programs")) "Unsloth control.lnk"
$desk = Join-Path ([Environment]::GetFolderPath("Desktop")) "Unsloth control.lnk"

if ($Remove) {
    foreach ($link in @($start, $desk)) {
        if (Test-Path $link) { Remove-Item $link; Write-Host "Removed $link" }
    }
    exit 0
}

$root = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $root ".venv\Scripts\unsloth-mcp-app.exe"
if (-not (Test-Path $exe)) {
    throw "Not found: $exe. Run:  .venv\Scripts\pip install `".[app]`"  in $root first."
}
$links = @($start)
if ($Desktop) { $links += $desk }
$shell = New-Object -ComObject WScript.Shell
foreach ($link in $links) {
    $sc = $shell.CreateShortcut($link)
    $sc.TargetPath = $exe
    if ($Config) { $sc.Arguments = "--config `"$Config`"" }
    $sc.WorkingDirectory = $root
    $sc.IconLocation = Join-Path $root "src\unsloth_mcp\static\app.ico"
    $sc.Description = "Unsloth control panel"
    $sc.Save()
    Write-Host "Added $link"
}
