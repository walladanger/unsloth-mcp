# Install unsloth-mcp with self-update, start it, and start it whenever you sign in.
#
#   .\scripts\install.ps1                          # follow the released version ("stable")
#   .\scripts\install.ps1 -Auto                    # ...and install updates automatically
#   .\scripts\install.ps1 -Repo you/unsloth-mcp -Branch main
#   .\scripts\install.ps1 -Branch main -Test       # test install for a VM: no GPU or model needed
#   .\scripts\install.ps1 -Remove                  # stop starting it at sign-in
#
# -Load also loads the default model at sign-in. Your settings in ~\.unsloth-mcp are kept.
# The script also works on its own, without the rest of the repo. See docs/updates.md.
param([string]$Repo = "", [string]$Branch = "", [switch]$Auto, [switch]$Test, [switch]$Load,
      [string]$Config = "", [switch]$NoStart, [switch]$Remove)
$ErrorActionPreference = "Stop"

$appHome = Join-Path $HOME ".unsloth-mcp-app"
if ($env:UNSLOTH_MCP_APP_HOME) { $appHome = $env:UNSLOTH_MCP_APP_HOME }
$startupLink = Join-Path ([Environment]::GetFolderPath("Startup")) "unsloth-mcp.lnk"
$menuLink = Join-Path ([Environment]::GetFolderPath("Programs")) "unsloth-mcp.lnk"
$appLink = Join-Path ([Environment]::GetFolderPath("Programs")) "Unsloth control.lnk"
$appDesk = Join-Path ([Environment]::GetFolderPath("Desktop")) "Unsloth control.lnk"
$checkLink = Join-Path ([Environment]::GetFolderPath("Desktop")) "Check unsloth-mcp updates.lnk"

if ($Remove) {
    foreach ($link in @($startupLink, $menuLink, $appLink, $appDesk, $checkLink)) {
        if (Test-Path $link) { Remove-Item $link; Write-Host "Removed $link" }
    }
    Write-Host "To remove the program too, quit it from its tray icon and delete $appHome"
    exit 0
}

# Python 3.11 or newer
$python = $null
foreach ($try in @(@("py", "-3"), @("python"))) {
    if (-not (Get-Command $try[0] -ErrorAction SilentlyContinue)) { continue }
    $rest = @($try | Select-Object -Skip 1)
    $code = "import sys; print(getattr(sys, '_base_executable', sys.executable) if sys.version_info >= (3, 11) else '')"
    $ErrorActionPreference = "Continue"   # the Store's python stub writes to stderr
    $found = & $try[0] @rest -c $code 2>$null
    $ErrorActionPreference = "Stop"
    if ($found) { $python = "$found".Trim(); break }
}
if (-not $python) {
    throw "Python 3.11 or newer is needed. Install it with:  winget install Python.Python.3.13   then open a new window and run this again."
}

# launcher.py: from this repo, or from GitHub when only this script was downloaded
$launcher = $null
if ($PSScriptRoot) { $launcher = Join-Path (Split-Path -Parent $PSScriptRoot) "launcher\launcher.py" }
$temp = $null
if (-not $launcher -or -not (Test-Path $launcher)) {
    $r = "walladanger/unsloth-mcp"; if ($Repo) { $r = $Repo }
    $b = "stable"; if ($Branch) { $b = $Branch }
    $temp = Join-Path ([IO.Path]::GetTempPath()) ("unsloth-mcp-" + [Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory $temp | Out-Null
    $launcher = Join-Path $temp "launcher.py"
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    Invoke-WebRequest -UseBasicParsing "https://raw.githubusercontent.com/$r/$b/launcher/launcher.py" -OutFile $launcher
}

$arguments = @($launcher, "install")
if ($Repo) { $arguments += @("--repo", $Repo) }
if ($Branch) { $arguments += @("--branch", $Branch) }
if ($Config) { $arguments += @("--config", (Resolve-Path $Config).Path) }
if ($Auto) { $arguments += "--auto" }
if ($Test) { $arguments += "--test" }
if ($Load) { $arguments += "--load" }
& $python @arguments
$failed = $LASTEXITCODE
if ($temp) { Remove-Item -Recurse -Force $temp }
if ($failed) { exit $failed }

# Shortcuts: at sign-in, in the Start menu, and on a test install the built-in check
$pythonw = Join-Path (Split-Path -Parent $python) "pythonw.exe"
$installed = Join-Path $appHome "launcher\launcher.py"
$shell = New-Object -ComObject WScript.Shell
foreach ($link in @($startupLink, $menuLink)) {
    $sc = $shell.CreateShortcut($link)
    $sc.TargetPath = $pythonw
    $sc.Arguments = "`"$installed`""
    $sc.WorkingDirectory = $appHome
    $sc.Description = "unsloth-mcp: local model server and tray icon"
    $sc.Save()
}
$current = (Get-Content -Raw (Join-Path $appHome "state.json") | ConvertFrom-Json).current
$src = Join-Path $appHome ("versions\" + $current.Substring(0, 12) + "\src")
# The control panel's own window. A desktop icon from install-app.ps1 now opens this install too.
$icon = Join-Path $appHome "launcher\app.ico"
Copy-Item (Join-Path $src "src\unsloth_mcp\static\app.ico") $icon -Force
$links = @($appLink)
if (Test-Path $appDesk) { $links += $appDesk }
foreach ($link in $links) {
    $sc = $shell.CreateShortcut($link)
    $sc.TargetPath = $pythonw
    $sc.Arguments = "`"$installed`" app"
    $sc.WorkingDirectory = $appHome
    $sc.IconLocation = $icon
    $sc.Description = "Unsloth control panel"
    $sc.Save()
}
if ($Test) {
    $check = Join-Path $src "launcher\selfcheck.py"
    Copy-Item $check (Join-Path $appHome "launcher\selfcheck.py") -Force
    $sc = $shell.CreateShortcut($checkLink)
    $sc.TargetPath = $python
    $sc.Arguments = "`"$(Join-Path $appHome 'launcher\selfcheck.py')`" --pause"
    $sc.WorkingDirectory = $appHome
    $sc.Description = "Check that unsloth-mcp updates and rollback work on this PC"
    $sc.Save()
}
Write-Host "unsloth-mcp starts when you sign in, and is in the Start menu."
if (-not $NoStart) {
    Start-Process -FilePath $pythonw -ArgumentList "`"$installed`"" -WorkingDirectory $appHome
    Write-Host "Starting it now. Control panel: http://127.0.0.1:8765/"
}
