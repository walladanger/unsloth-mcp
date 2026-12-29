# Installs a freshly built "My Unsloth Studio" on a clean Windows runner and starts it.
# For the workflow only: it expects a PC without Unsloth.
param(
    [Parameter(Mandatory)][string]$Built,
    [Parameter(Mandatory)][string]$Engine,
    [Parameter(Mandatory)][string]$Evidence
)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Windows.Forms, System.Drawing
New-Item -ItemType Directory -Path $Evidence -Force | Out-Null
$Evidence = (Resolve-Path $Evidence).Path

$standard = Join-Path $env:USERPROFILE ".unsloth\studio"
$root = Join-Path $env:USERPROFILE ".my-unsloth\studio"
$python = Join-Path $root "unsloth_studio\Scripts\python.exe"
$app = Join-Path $env:LOCALAPPDATA "My Unsloth Studio (Desktop)"
$uninstallKeys = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall"

function Assert($Condition, $Message) {
    if (-not $Condition) { throw "FAILED: $Message" }
    Write-Host "ok: $Message"
}

function Save-Screen($Name) {
    $bounds = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
    $image = New-Object System.Drawing.Bitmap $bounds.Width, $bounds.Height
    [System.Drawing.Graphics]::FromImage($image).CopyFromScreen($bounds.Location, [System.Drawing.Point]::Empty, $bounds.Size)
    $image.Save((Join-Path $Evidence "$Name.png"))
}

function Get-EngineProcesses {
    @(Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and $_.CommandLine -like "*$root*" })
}

# Starts the app and waits for its own engine to answer.
function Test-Start($Exe, $Name) {
    $process = Start-Process -FilePath $Exe -PassThru
    try {
        $answer = $null
        $deadline = (Get-Date).AddMinutes(5)
        while (-not $answer -and (Get-Date) -lt $deadline) {
            Start-Sleep -Seconds 3
            if ($process.HasExited) { throw "FAILED: $Name closed by itself with code $($process.ExitCode)" }
            $ids = @(Get-EngineProcesses | ForEach-Object { $_.ProcessId })
            foreach ($port in @(Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue |
                        Where-Object { $ids -contains $_.OwningProcess } | ForEach-Object { $_.LocalPort } | Sort-Object -Unique)) {
                try {
                    $health = Invoke-RestMethod "http://127.0.0.1:$port/api/health" -TimeoutSec 5
                    if ($health.service -eq "Unsloth UI Backend") { $answer = $health; break }
                } catch { }
            }
        }
        Start-Sleep -Seconds 10
        Save-Screen $Name
        Assert $answer "$Name started its engine: $($answer | ConvertTo-Json -Compress -Depth 4)"
        Assert (-not $process.HasExited) "$Name is still running"
    } finally {
        if (-not $process.HasExited) { & taskkill.exe /PID $process.Id /T /F | Out-Null }
        Start-Sleep -Seconds 5
    }
}

try {
    $setup = @(Get-ChildItem $Built -Recurse -Filter "*-setup.exe" -File)
    $portable = @(Get-ChildItem $Built -Recurse -Filter "my-unsloth-studio.exe" -File)
    Assert ($setup.Count -eq 1 -and $portable.Count -eq 1) "there is one installer and one portable version"

    $done = Start-Process -FilePath $setup[0].FullName -ArgumentList "/S" -Wait -PassThru
    Assert ($done.ExitCode -eq 0) "the installer finishes"
    foreach ($file in "my-unsloth-studio.exe", "install.ps1", "my-engine.whl") {
        Assert (Test-Path (Join-Path $app $file)) "the installer adds $file"
    }
    Assert (Test-Path "$uninstallKeys\My Unsloth Studio (Desktop)") "it has its own uninstall entry"
    Assert (-not (Test-Path "$uninstallKeys\Unsloth Studio (Desktop)")) "it leaves the standard uninstall entry alone"

    # What the app does when you choose Install on its first start.
    $env:UNSLOTH_STUDIO_HOME = $root
    $env:UNSLOTH_DESKTOP_CHOSEN_STUDIO_HOME = "1"
    $env:UNSLOTH_ISOLATE_UV_CACHE = "1"
    $env:UNSLOTH_DESKTOP_BACKEND_VERSION = $Engine
    $env:PYTHONUTF8 = "1"
    $ErrorActionPreference = "Continue"
    & powershell.exe -NoLogo -NoProfile -NonInteractive -ExecutionPolicy RemoteSigned -File (Join-Path $app "install.ps1") --tauri 2>&1 |
        ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $Evidence "engine-install.log")
    $code = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    foreach ($name in "UNSLOTH_STUDIO_HOME", "UNSLOTH_DESKTOP_CHOSEN_STUDIO_HOME", "UNSLOTH_ISOLATE_UV_CACHE", "UNSLOTH_DESKTOP_BACKEND_VERSION") {
        Remove-Item "Env:$name"
    }
    Assert ($code -eq 0) "the engine setup finishes"
    $installed = & $python -I -c "import importlib.metadata as m; print(m.version('unsloth'))"
    Assert ($installed -eq $Engine) "the engine is this build ($installed)"

    Test-Start (Join-Path $app "my-unsloth-studio.exe") "installed-version"
    Test-Start $portable[0].FullName "portable-version"
    Assert (-not (Test-Path $standard)) "the standard Studio's folder is never created"

    $done = Start-Process -FilePath (Join-Path $app "uninstall.exe") -ArgumentList "/S" -Wait -PassThru
    for ($i = 0; $i -lt 30 -and (Test-Path (Join-Path $app "my-unsloth-studio.exe")); $i++) { Start-Sleep -Seconds 1 }
    Assert (-not (Test-Path (Join-Path $app "my-unsloth-studio.exe"))) "the uninstaller removes the app"
} finally {
    foreach ($log in Get-ChildItem (Join-Path $env:USERPROFILE ".my-unsloth") -Recurse -Depth 3 -Filter "*.log*" -File -ErrorAction SilentlyContinue) {
        Copy-Item $log.FullName (Join-Path $Evidence $log.Name) -Force -ErrorAction SilentlyContinue
    }
}
