"""`unsloth-mcp-tray`: run unsloth-mcp in the background with a Windows tray icon.

The tray starts the MCP server (no console window), shows its state as the icon colour,
and has a menu to open the control panel, load or unload the model, open the logs and quit.
Quitting unloads every model before it stops the server, so no engine is left holding VRAM.
If a server is already running on the configured port, the tray uses it and leaves it
running on quit.

Needs the optional extra: pip install ".[tray]"
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any

import httpx
import psutil
from . import diagnostics as diag

COMPONENT = "tray"

from .config import Config, load_config

COLOURS = {  # icon colour per overall state
    "ready": (34, 197, 94),       # a model is loaded and answering
    "starting": (245, 158, 11),   # a model is loading
    "idle": (148, 163, 184),      # server up, nothing loaded
    "failed": (239, 68, 68),      # a load failed, or the server is down
}


def overall_state(state: dict[str, Any] | None) -> str:
    """Collapse /api/state into one of COLOURS' keys."""
    if state is None:
        return "failed"
    states = [i.get("state") for i in state.get("status", {}).get("instances", [])]
    if "failed" in states:
        return "failed"
    if "starting" in states:
        return "starting"
    if "ready" in states or "external" in states:
        return "ready"
    return "idle"


def summary(state: dict[str, Any] | None) -> str:
    """Tooltip text: one line per loaded model."""
    if state is None:
        return "unsloth-mcp: server not running"
    lines = []
    for i in state.get("status", {}).get("instances", []):
        if i.get("state") in (None, "stopped"):
            continue
        model = (i.get("served_models") or [None])[0] or "loading"
        indices = i.get("gpu_indices") or []
        tag = " GPU " + "+".join(map(str, indices)) if indices else ""
        lines.append(f"{i['instance']}: {i['state']} ({model}){tag}")
    return "unsloth-mcp\n" + ("\n".join(lines) if lines else "no model loaded")


class TrayController:
    """Everything the tray does, without the GUI, so it can be tested anywhere."""

    def __init__(self, cfg: Config, config_path: str | None = None,
                 log_path: Path | None = None):
        self.cfg = cfg
        self.config_path = config_path
        host = "127.0.0.1" if cfg.mcp.host in ("0.0.0.0", "::") else cfg.mcp.host
        self.base = f"http://{host}:{cfg.mcp.port}"
        self.log_path = log_path or Path.home() / ".unsloth-mcp" / "server.log"
        self.proc: subprocess.Popen | None = None
        self.attached = False  # True when we found a server we did not start
        self._log = None

    # ---- server process ------------------------------------------------------------
    def server_up(self) -> bool:
        try:
            return httpx.get(f"{self.base}/api/state", timeout=5).status_code == 200
        except httpx.HTTPError:
            return False

    def start_server(self, timeout: float = 30) -> None:
        if self.server_up():
            diag.event("tray.attach")
            self.attached = True
            return
        cmd = [sys.executable, "-m", "unsloth_mcp"]
        if self.config_path:
            cmd += ["--config", self.config_path]
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = log = open(self.log_path, "ab")  # noqa: SIM115  closed in stop_server
        kwargs: dict[str, Any] = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        diag.event("tray.spawn")
        self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, **kwargs)
        diag.event("tray.child", child_pid=self.proc.pid)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"unsloth-mcp exited with code {self.proc.returncode}; "
                                   f"see {self.log_path}")
            if self.server_up():
                return
            time.sleep(0.5)
        raise RuntimeError(f"unsloth-mcp did not start within {timeout:.0f}s; see {self.log_path}")

    def stop_server(self) -> None:
        """Unload every model, then stop the server if the tray started it."""
        try:
            self.unload()
        except httpx.HTTPError:
            pass
        proc, self.proc = self.proc, None
        try:
            self._stop_tree(proc)
        finally:
            if self._log is not None:
                self._log.close()
                self._log = None

    @staticmethod
    def _stop_tree(proc: subprocess.Popen | None) -> None:
        if proc is None or proc.poll() is not None:
            return
        try:
            procs = psutil.Process(proc.pid).children(recursive=True) + [psutil.Process(proc.pid)]
        except psutil.NoSuchProcess:
            return
        for p in procs:
            try:
                p.terminate()
            except psutil.NoSuchProcess:
                pass
        _, alive = psutil.wait_procs(procs, timeout=10)
        for p in alive:
            try:
                p.kill()
            except psutil.NoSuchProcess:
                pass

    # ---- actions -------------------------------------------------------------------
    def state(self) -> dict[str, Any] | None:
        try:
            r = httpx.get(f"{self.base}/api/state", timeout=10)
            return r.json() if r.status_code == 200 else None
        except (httpx.HTTPError, ValueError):
            return None

    def load(self, preset: str | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {"wait_seconds": 0}
        if preset:
            body["preset"] = preset
        r = httpx.post(f"{self.base}/api/load", json=body, timeout=120)
        data = r.json()
        if r.status_code >= 400:
            raise RuntimeError(data.get("error", f"load failed ({r.status_code})"))
        return data

    def unload(self) -> dict[str, Any]:
        r = httpx.post(f"{self.base}/api/unload", json={}, timeout=60)
        return r.json()

    def open_panel(self) -> None:
        webbrowser.open(f"{self.base}/")

    def open_log(self) -> None:
        if sys.platform == "win32":
            os.startfile(self.log_path)  # type: ignore[attr-defined]  # noqa: S606
        else:
            webbrowser.open(self.log_path.as_uri())


def _icon_image(colour: tuple[int, int, int]):
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((4, 4, 60, 60), radius=14, fill=(24, 24, 27, 255))
    d.ellipse((18, 18, 46, 46), fill=colour + (255,))
    return img


def build_menu(pystray, ctl: TrayController):
    items = [
        pystray.MenuItem("Open control panel", lambda: ctl.open_panel(), default=True),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem(f"Load model (default: {ctl.cfg.defaults.preset})",
                         lambda: _safe(ctl.load)),
    ]
    def loader(name: str):
        return lambda: _safe(ctl.load, name)  # pystray wants 0, 1 or 2 parameters

    for name in ctl.cfg.presets:
        items.append(pystray.MenuItem(f"Load model ({name})", loader(name)))
    items += [
        pystray.MenuItem("Unload all models", lambda: _safe(ctl.unload)),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Diagnostics", lambda: webbrowser.open(f"{ctl.base}/#diagnostics")),
        pystray.MenuItem("Diagnostic log folder", lambda: webbrowser.open(diag.ROOT.as_uri())),
        pystray.MenuItem("Open server log", lambda: ctl.open_log()),
        pystray.MenuItem("Quit (unloads models)", lambda icon: icon.stop()),
    ]
    return pystray.Menu(*items)


def run_tray(ctl: TrayController, poll_s: float = 10.0) -> None:
    import pystray

    icon = pystray.Icon("unsloth-mcp", _icon_image(COLOURS["idle"]), "unsloth-mcp",
                        build_menu(pystray, ctl))
    stop = threading.Event()

    def poll() -> None:
        last = None
        while not stop.is_set():
            st = ctl.state()
            key = overall_state(st)
            if key != last:
                diag.event("tray.health." + key)
                icon.icon = _icon_image(COLOURS[key])
                last = key
            icon.title = summary(st)[:127]  # Windows tooltips are limited to 128 chars
            stop.wait(poll_s)

    def setup(ic) -> None:
        ic.visible = True
        diag.event("tray.visible")
        threading.Thread(target=poll, daemon=True).start()

    try:
        icon.run(setup=setup)
    finally:
        stop.set()
        ctl.stop_server()


def _report(msg: str) -> None:
    # Started without a console (pythonw), sys.stderr is None.
    if sys.stderr is not None:
        print(f"unsloth-mcp-tray: {msg}", file=sys.stderr)


def _safe(fn, *args) -> None:
    try:
        fn(*args)
    except Exception as exc:  # noqa: BLE001  never let a menu click kill the tray
        diag.event("tray.failure", error=exc)
        _report(str(exc))


def main(argv: list[str] | None = None) -> int:
    return diag.launch(COMPONENT, _main, argv)


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="unsloth-mcp-tray", description=__doc__.splitlines()[0])
    ap.add_argument("--config", help="Path to config.toml (default ~/.unsloth-mcp/config.toml)")
    ap.add_argument("--load", action="store_true",
                    help="Load the default model as soon as the server is up")
    args = ap.parse_args(argv)
    try:
        diag.event("tray.ui.import")
        import PIL  # noqa: F401
        import pystray  # noqa: F401
    except Exception:  # noqa: BLE001  ImportError, or no display on Linux
        diag.event("tray.ui.unavailable")
        _report('the tray needs extra packages: pip install ".[tray]"')
        return 2
    with diag.span("config"):
        cfg = load_config(args.config)
    ctl = TrayController(cfg, args.config)
    try:
        with diag.span("tray.connect"):
            ctl.start_server()
    except RuntimeError as exc:
        diag.event("tray.failure", error=exc)
        _report(str(exc))
        return 1
    if args.load:
        _safe(ctl.load)
    run_tray(ctl)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
