# Updates and rollback

unsloth-mcp can update itself from a GitHub branch you choose. Every version is installed in its
own folder, and a small launcher outside those folders picks the one to run. If a new version
doesn't work, the launcher puts the previous one back, even when the new one can't start.

## Install

You need Python 3.11 or newer. Quit unsloth-mcp first if it is running, then:

```powershell
.\scripts\install.ps1                                      # follow "stable", update when you click
.\scripts\install.ps1 -Auto                                # install updates automatically
.\scripts\install.ps1 -Repo you/unsloth-mcp -Branch main   # follow your own fork and branch
```

Add `-Load` to load the default model at sign-in. The script replaces the older sign-in shortcut
from `install-startup.ps1`. Your settings in `~\.unsloth-mcp` stay where they are, and the program
goes in `~\.unsloth-mcp-app`. Run it again at any time to repair the install.

It also installs [the app](../README.md#the-app) and points **Unsloth control** in the Start menu at it,
so `install-app.ps1` isn't needed. An app window that is open during an update reloads by itself.

`stable` exists once the first version has been released (see below).

## Update

The **Updates** card in the control panel shows the version you have and the one on GitHub, and
has the buttons to update, check now, and go back. **What to follow** changes the repo, the branch,
and whether updates wait for your click. The tray icon tells you about updates too, and can go
back when the panel doesn't open.

- Automatic updates wait until no model is loaded or downloading and no fine-tuning request waits for
  you. Runs in Unsloth Studio carry on during an update.
- When you click, loaded models are unloaded for the switch and loaded again afterwards.
- Connected apps can see that an update exists (the `update_status` tool). There is no tool to
  install one. This keeps agents from updating by themselves; it isn't a security barrier
  against other programs running under your Windows account.

## What the launcher does

1. It downloads the exact commit and installs it in a new folder. The running version isn't
   touched, and if anything fails here, nothing changes.
2. It quits the running version, copies its settings, and starts the new one.
3. For two minutes it checks that the tray icon, the server and the control panel work, and that
   an app can connect.
4. If all is well, the new version stays. If not, it restores the previous version and the
   settings, shows why, and won't install that version again by itself.

If the PC loses power during steps 2 to 4, the next start goes back to the previous version. A
version you went back from by hand isn't installed again automatically either.

What it can't catch: a fault that shows only after those two minutes (go back by hand), a model
that runs badly on your GPUs, and a fault in the launcher itself. Updates never replace the
launcher; running `install.ps1` again does.

**Trust:** whoever can push to the branch you follow can run code on your PC. Protect the branch on
GitHub, and follow only repos you trust.

Logs are in `~\.unsloth-mcp-app`: `launcher.log` and `app.log`. To go back without the tray or
panel, run `py -3 $HOME\.unsloth-mcp-app\launcher\launcher.py back`.

## Release a version

1. Merge to `main`. The test install on your VM follows `main`, so it offers the new version.
2. Update the VM and try it. Double-click **Check unsloth-mcp updates** on its desktop to test
   updating, rollback and an interrupted update there.
3. In the VM's Updates card, copy the commit next to **Release this version** and follow that link.
   On GitHub, choose **Run workflow**, paste the commit, and run it.
4. The workflow tests that commit again on Windows and Linux, then moves `stable` to it. PCs that
   follow `stable` see the update at their next check, within 6 hours, or when you press Check now.

To withdraw a release, run the workflow with an older commit.

## Set up a VM for testing

The test install uses a stand-in engine, so the VM needs no GPU, no Unsloth and no model.

### Windows 11 Pro: Hyper-V

Hyper-V is built into Windows Pro. Check yours under Settings > System > About.

1. Open PowerShell as administrator, run this, and restart when asked:
   ```powershell
   Enable-WindowsOptionalFeature -Online -FeatureName Microsoft-Hyper-V -All
   ```
2. Download the Windows 11 Enterprise evaluation ISO (free, runs for 90 days) from
   [Microsoft's Evaluation Center](https://www.microsoft.com/evalcenter/evaluate-windows-11-enterprise).
3. In PowerShell as administrator, set the ISO's path in the first line and run:
   ```powershell
   $iso = "$HOME\Downloads\windows11.iso"
   $vm  = "unsloth-mcp-test"
   $vhd = Join-Path (Get-VMHost).VirtualHardDiskPath "$vm.vhdx"
   New-VM -Name $vm -Generation 2 -MemoryStartupBytes 4GB -NewVHDPath $vhd -NewVHDSizeBytes 64GB -SwitchName "Default Switch"
   Set-VM -Name $vm -ProcessorCount 4 -StaticMemory
   Set-VMKeyProtector -VMName $vm -NewLocalKeyProtector
   Enable-VMTPM -VMName $vm
   $dvd = Add-VMDvdDrive -VMName $vm -Path $iso -Passthru
   Set-VMFirmware -VMName $vm -FirstBootDevice $dvd
   vmconnect localhost $vm
   Start-VM $vm
   ```
   Click in the window and press a key when it says "Press any key to boot from CD or DVD".
4. Install Windows in the VM, then save a checkpoint to return to (on your PC, as administrator):
   ```powershell
   Checkpoint-VM -Name unsloth-mcp-test -SnapshotName "Clean Windows"
   ```

The VM uses 4 GB of your RAM while it runs. Shut it down before loading a model that needs most of it.

### Windows 11 Home

Home has no Hyper-V. Use [VirtualBox](https://www.virtualbox.org) with the same ISO: 4 GB of memory, 4
processors and a 64 GB disk.

### In the VM

Open PowerShell and install Python:

```powershell
winget install Python.Python.3.13
```

Open a new PowerShell window and install the test copy, following `main`:

```powershell
irm https://raw.githubusercontent.com/walladanger/unsloth-mcp/main/scripts/install.ps1 -OutFile install.ps1
powershell -ExecutionPolicy Bypass -File .\install.ps1 -Branch main -Test
```

Then open `http://127.0.0.1:8765/` in the VM. The Updates card says **Test install**.

## For developers

`launcher/launcher.py` uses only the standard library and is copied to
`~/.unsloth-mcp-app/launcher`. The app talks to it through small JSON files in that folder
(`src/unsloth_mcp/updates.py`). A version that doesn't write `health.json` and answer
`/api/update` with its commit counts as broken, so a fork has to keep both. `launcher/selfcheck.py`
runs the whole cycle with real installs in a temporary folder; CI runs it on Windows and Linux.
