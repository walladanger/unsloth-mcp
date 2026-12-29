"""Turn a checkout of the Unsloth fork into "My Unsloth Studio" before it is built.

Unsloth's desktop app does not contain the Python engine: on first start its installer downloads the
standard one from PyPI. This makes the app carry its own engine, live beside the standard Studio
without sharing a folder, setting or shortcut with it, and never update itself. See docs/build-my-studio.md.

Every edit must find its text exactly once, so a change in Unsloth stops the build instead of being missed.
"""

import argparse
import json
import re
from pathlib import Path

NAME = "My Unsloth Studio"
IDENTIFIER = "local.my-unsloth.studio"
BINARY = "my-unsloth-studio"
SCHEME = "my-unsloth"
HOME = ".my-unsloth"
ENGINE = "my-engine.whl"

OVERLAY = r"""    # My Unsloth Studio: put this build's own engine over the standard one.
    $MyEngine = Join-Path $PSScriptRoot "@ENGINE@"
    if (-not (Test-Path -LiteralPath $MyEngine)) {
        return (Exit-InstallFailure "This build's engine is missing: $MyEngine. Keep the app's files together.")
    }
    $MyEngineDir = Join-Path ([System.IO.Path]::GetTempPath()) ("my-unsloth-" + [guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path $MyEngineDir -Force | Out-Null
    try {
        $MyEngineWheel = Join-Path $MyEngineDir "unsloth-@VERSION@-py3-none-any.whl"
        Copy-Item -LiteralPath $MyEngine -Destination $MyEngineWheel
        substep "installing your own Unsloth engine (@VERSION@)..."
        $MyEngineExit = Invoke-InstallCommandRetry -Label "install your own engine" -Command { & $script:UvExe pip install --python $VenvPython --no-deps --reinstall-package unsloth $MyEngineWheel }
    } finally {
        Remove-Item -LiteralPath $MyEngineDir -Recurse -Force -ErrorAction SilentlyContinue
    }
    if ($MyEngineExit -ne 0) {
        return (Exit-InstallFailure "Could not install your own Unsloth engine (exit code $MyEngineExit)" $MyEngineExit)
    }

"""


class PatchError(Exception):
    pass


def edit(root, name, *changes):
    path = Path(root, name)
    text = path.read_bytes().decode("utf-8")
    newline = "\r\n" if "\r\n" in text else "\n"
    text = text.replace("\r\n", "\n")
    for old, new in changes:
        if text.count(old) != 1:
            raise PatchError(f"{name}: expected this once, found it {text.count(old)} times: {old!r}")
        text = text.replace(old, new)
    path.write_bytes(text.replace("\n", newline).encode("utf-8"))


def edit_json(root, name, change):
    path = Path(root, name)
    data = json.loads(path.read_text(encoding="utf-8"))
    try:
        change(data)
    except (KeyError, IndexError) as missing:
        raise PatchError(f"{name}: {missing} is not there any more") from missing
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def base_version(root):
    text = Path(root, "unsloth/_version.py").read_text(encoding="utf-8")
    found = re.findall(r'^__version__ = "(\d+\.\d+\.\d+)[^"]*"', text, re.M)
    if len(found) != 1:
        raise PatchError("unsloth/_version.py: no version like 2026.12.16")
    return found[0]


def main_config(version):
    def change(config):
        for key in ("productName", "identifier"):
            if key not in config:
                raise KeyError(key)
        config.update(productName=NAME, identifier=IDENTIFIER, mainBinaryName=BINARY, version=version)
        # The workflow builds the interface first, because the engine needs it too.
        del config["build"]["beforeBuildCommand"]
        config["app"]["windows"][0]["title"] = NAME
        config["plugins"]["deep-link"]["desktop"]["schemes"] = [SCHEME]
        config["plugins"]["updater"]["endpoints"] = []
        config["bundle"]["createUpdaterArtifacts"] = False

    return change


def windows_config(config):
    config["app"]["windows"][0]["title"] = NAME
    config["bundle"]["resources"][f"../../{ENGINE}"] = ENGINE
    del config["bundle"]["windows"]["signCommand"]


def prepare(root, build):
    base = base_version(root)
    # A higher build number makes the app replace an older build's engine when it starts.
    engine = f"{base}.post{build}"
    tauri = "studio/src-tauri"

    version_text = Path(root, "unsloth/_version.py").read_text(encoding="utf-8")
    line = re.search(r'^__version__ = "[^"]*"', version_text, re.M).group(0)
    edit(root, "unsloth/_version.py", (line, f'__version__ = "{engine}"'))

    edit_json(root, f"{tauri}/tauri.conf.json", main_config(base))
    edit_json(root, f"{tauri}/tauri.windows.conf.json", windows_config)

    # Its own folder. The standard Studio's folder and its install-location file are never used.
    edit(
        root,
        f"{tauri}/src/studio_home.rs",
        ('const POINTER_FILE: &str = "desktop_studio_home";', 'const POINTER_FILE: &str = "studio_home";'),
        (
            '(home: &Path) -> PathBuf {\n    home.join(".unsloth").join("studio")\n',
            f'(home: &Path) -> PathBuf {{\n    home.join("{HOME}").join("first-run")\n',
        ),
        ('    home.join(".unsloth").join(POINTER_FILE)\n', f'    home.join("{HOME}").join(POINTER_FILE)\n'),
        (
            "pub(crate) fn chosen_root_for_home(home: &Path) -> Option<PathBuf> {\n",
            "pub(crate) fn chosen_root_for_home(home: &Path) -> Option<PathBuf> {\n"
            f'    Some(picked_root(home).unwrap_or_else(|| home.join("{HOME}").join("studio")))\n'
            "}\n\n"
            "fn picked_root(home: &Path) -> Option<PathBuf> {\n",
        ),
    )

    # No updates from Unsloth: a newer build of your own replaces this one.
    edit(
        root,
        f"{tauri}/src/desktop_updater.rs",
        (
            ") -> Result<Option<DesktopUpdateMetadata>, String> {\n",
            ") -> Result<Option<DesktopUpdateMetadata>, String> {\n"
            "    if true {\n        return Ok(None);\n    }\n",
        ),
    )
    edit(
        root,
        f"{tauri}/src/commands.rs",
        (
            '    info!("start_backend_update command called");\n',
            '    info!("start_backend_update command called");\n'
            "    if true {\n"
            '        return Err("This is your own build. Install a newer build to update it.".to_string());\n'
            "    }\n",
        ),
        # The normal repair route starts with an update from PyPI.
        (
            "    let force_installer = force_installer.unwrap_or(false);\n",
            "    let _ = force_installer;\n    let force_installer = true;\n",
        ),
    )
    edit(root, f"{tauri}/src/main.rs", ('.tooltip("Unsloth")', f'.tooltip("{NAME}")'))
    edit(
        root,
        f"{tauri}/windows/installer.nsi",
        ('!define INSTALLIDENTITY "Unsloth Studio (Desktop)"', f'!define INSTALLIDENTITY "{NAME} (Desktop)"'),
    )
    # Computer use refuses to click in Studio's own window, so it must know the new name.
    edit(
        root,
        "studio/backend/core/inference/computer_use/policy.py",
        ('_OWN_APP_IDS = ("ai.unsloth.studio",)', f'_OWN_APP_IDS = ("ai.unsloth.studio", "{IDENTIFIER}")'),
        (")Unsloth(?: [-–—|]|$)", ")(?:My )?Unsloth(?: Studio)?(?: [-–—|]|$)"),
    )

    marker = "    # CI only. --local would git-clone unsloth-zoo, and these legs remove git.\n"
    edit(
        root,
        "install.ps1",
        # PyPI has the version this build is based on, not this build.
        (
            "{ $env:UNSLOTH_DESKTOP_BACKEND_VERSION.Trim() }",
            r"{ $env:UNSLOTH_DESKTOP_BACKEND_VERSION.Trim() -replace '\.post\d+$', '' }",
        ),
        (marker, OVERLAY.replace("@ENGINE@", ENGINE).replace("@VERSION@", engine) + marker),
    )
    return base, engine


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkout")
    parser.add_argument("--build", required=True, help="build number, such as 202612281950")
    args = parser.parse_args()
    if not args.build.isdigit():
        parser.error("--build must be a number")
    try:
        base, engine = prepare(args.checkout, args.build)
    except PatchError as error:
        raise SystemExit(f"Unsloth changed something this build relies on. {error}") from None
    print(f"base={base}\nengine={engine}")


if __name__ == "__main__":
    main()
