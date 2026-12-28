"""`unsloth-mcp-app`: the control panel as a Windows app, in a window without a frame.

It shows the same panel as the browser in the web view that Windows already has (WebView2, through
pywebview). If the server is not running it starts the tray, which starts the server; closing the
window leaves both running. Opening it again brings the open window forward.
Needs: pip install ".[app]"
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import diagnostics as diag
from . import updates
from .supervisor import _no_window
from .window import Api, Size, available, bring_to_front, park_when_minimised

if TYPE_CHECKING:
    from .tray import TrayController

COMPONENT = "app"
TITLE = "Unsloth control"
ICON = Path(__file__).with_name("static") / "app.ico"
SIZE = Size("app_window.json", 420, 420, 1360, 880)

# Shown until the server answers. The page cannot be used yet, but the window can be moved and closed.
_WAIT = """<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>Unsloth control</title><style>
html{height:100%;background:#181818;color:#e8eaed;font:16px/1.5 "Segoe UI",sans-serif}
body{margin:0;height:100%;display:grid;place-items:center}
.pywebview-drag-region{position:fixed;inset:0 60px auto 0;height:48px}
p{max-width:34em;padding:0 24px;text-align:center}
button{position:fixed;top:8px;right:8px;width:40px;height:32px;border:0;border-radius:6px;background:none;color:inherit;font-size:16px}
button:is(:hover,:focus-visible){background:#ffffff24}</style>
<body><div class="pywebview-drag-region"></div>
<button aria-label="Close" title="Close" onclick="pywebview.api.close()">&#x2715;</button><p role="status">MESSAGE</p>"""


def open_panel(base: str, config_path: str | None = None) -> str:
    """Open the panel as an app, or in the browser when pywebview is not installed."""
    if not available():
        webbrowser.open(f"{base}/")
        return "browser"
    cmd = [sys.executable, "-m", "unsloth_mcp.app_window"]
    if config_path:
        cmd += ["--config", config_path]
    subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     **_no_window())
    return "app"


def ensure_server(ctl: TrayController, config_path: str | None = None, timeout: float = 40) -> str | None:
    """Start the tray, and with it the server, unless one answers. Returns what went wrong, if anything."""
    if ctl.server_up():
        return None
    cmd = updates.launcher_command()  # it starts the tray, with the options it was installed with
    if cmd is None:
        cmd = [sys.executable, "-m", "unsloth_mcp.tray"]
        if config_path:
            cmd += ["--config", config_path]
    diag.event("app.start_tray")
    tray = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            **_no_window())
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if ctl.server_up():
            return None
        if tray.poll():  # 0: another one is already starting it, or is switching versions
            break
        time.sleep(0.5)
    return f"The unsloth-mcp server did not start. Its log is {ctl.log_path}"


def main(argv: list[str] | None = None) -> int:
    return diag.launch(COMPONENT, _main, argv)


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="unsloth-mcp-app", description=__doc__.splitlines()[0])
    ap.add_argument("--config", help="Path to config.toml (default ~/.unsloth-mcp/config.toml)")
    args = ap.parse_args(argv)
    if bring_to_front(TITLE):
        return 0
    from .config import load_config
    from .tray import TrayController

    ctl = TrayController(load_config(args.config), args.config)
    if not available():
        problem = ensure_server(ctl, args.config)
        webbrowser.open(f"{ctl.base}/")
        return 1 if problem else 0
    return show(ctl, args.config)


def show(ctl: TrayController, config_path: str | None = None, then: Any = None) -> int:  # pragma: no cover - needs a display
    """Open the window and stay until it closes. `then(window)` runs once the panel has been asked for."""
    import webview

    if sys.platform == "win32":  # its own taskbar button, apart from other Python programs
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("unsloth-mcp.app")
    webview.settings["ALLOW_DOWNLOADS"] = True  # "Save report" in Diagnostics; asks where to save
    api, url, up = Api(SIZE), f"{ctl.base}/?window=1", ctl.server_up()
    api._window = window = webview.create_window(
        TITLE, url if up else None, html=None if up else _WAIT.replace("MESSAGE", "Starting unsloth-mcp…"),
        js_api=api, frameless=True, easy_drag=False, text_select=True, zoomable=True,
        min_size=(SIZE.min_w, SIZE.min_h), background_color="#181818", **SIZE.load())
    park_when_minimised(window)

    def ready() -> None:
        if not up:
            problem = ensure_server(ctl, config_path)
            if problem:
                window.load_html(_WAIT.replace("MESSAGE", problem))
                return
            window.load_url(url)
        if then:
            then(window)

    # kept between runs, so the panel remembers light or dark
    webview.start(ready, private_mode=False, storage_path=str(Path.home() / ".unsloth-mcp" / "app_window"),
                  icon=str(ICON))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
