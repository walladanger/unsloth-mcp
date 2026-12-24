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
from . import updates

COMPONENT = "tray"

from .brand import brand_file
from .config import Config, load_config

FALLBACK_LIT = "#22C55E"  # green, for a GPU with no colour in [mcp] gpu_colors
DIM = 0.5  # a loading GPU's colour at half brightness: dull but still visible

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


def _hex(c: str) -> tuple[int, int, int]:
    return int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)


def dim(rgb: tuple[int, int, int], factor: float = DIM) -> tuple[int, int, int]:
    return tuple(round(v * factor) for v in rgb)  # type: ignore[return-value]


def light_segments(state: dict[str, Any] | None,
                   gpu_colors: dict[str, str]) -> tuple[str, list[tuple[tuple[int, int, int], bool]]]:
    """The status light: the overall state, and one (colour, lit) segment per GPU in use.

    A GPU whose model is loading shows its colour dimmed (lit=False); once the model
    answers, the colour is full and lit=True (drawn with a soft glow). Failed and idle
    keep their red and grey. A model on both GPUs gives two segments, drawn as two dots.
    """
    key = overall_state(state)
    if key in ("failed", "idle"):
        return key, [(COLOURS[key], False)]
    per_gpu: dict[str, bool] = {}  # GPU index -> lit; a GPU still loading anything stays dim
    for inst in (state or {}).get("status", {}).get("instances", []):
        st = inst.get("state")
        if st not in ("starting", "ready", "external"):
            continue
        lit = st != "starting"
        idx = [str(i) for i in (inst.get("gpu_indices") or [])] or sorted(gpu_colors, key=int)
        for i in idx or ["?"]:
            per_gpu[i] = per_gpu.get(i, True) and lit
    segs = []
    for i in sorted(per_gpu, key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else 0)):
        if i not in gpu_colors and any(g in gpu_colors for g in per_gpu):
            continue  # an unconfigured GPU (e.g. the display card) beside configured ones
        rgb = _hex(gpu_colors.get(i, FALLBACK_LIT))
        segs.append((rgb if per_gpu[i] else dim(rgb), per_gpu[i]))
    return key, segs or [(COLOURS[key], key == "ready")]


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


def _instances(state: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    return {i["instance"]: i for i in (state or {}).get("status", {}).get("instances", [])
            if i.get("state") not in (None, "stopped")}


def _model_name(inst: dict[str, Any]) -> str:
    name = (inst.get("served_models") or [None])[0] or (inst.get("load_options") or {}).get("model") or "model"
    return name.replace("\\", "/").split("/")[-1]


def _on_gpus(inst: dict[str, Any]) -> str:
    idx = inst.get("gpu_indices")
    return f" on GPU {'+'.join(str(i) for i in idx)}" if idx else ""


def _instance_event(name: str, i: dict[str, Any]) -> list[tuple[str, str]]:
    st, model = i.get("state"), _model_name(i)
    if st == "starting":
        return [("Loading model", f"{name}: {model}{_on_gpus(i)}")]
    if st in ("ready", "external"):
        secs = f" in {i['load_seconds']:.0f}s" if i.get("load_seconds") else ""
        return [("Model ready", f"{name}: {model} loaded{secs}{_on_gpus(i)}")]
    if st == "failed":
        return [("Model failed to load", f"{name}: {(i.get('error') or 'see the log')[:180]}")]
    return []


def events(prev: dict[str, Any] | None, cur: dict[str, Any] | None,
           first: bool = False) -> list[tuple[str, str]]:
    """Toasts (title, message) for what changed between two /api/state polls."""
    if first:
        return []
    if prev is not None and cur is None:
        return [("unsloth-mcp stopped answering", "The server is down. Loaded models may be gone.")]
    if prev is None and cur is not None:
        return [("unsloth-mcp is back", "The server is answering again.")]
    out = []
    before, after = _instances(prev), _instances(cur)
    for name, i in after.items():
        if i.get("state") != before.get(name, {}).get("state"):
            out += _instance_event(name, i)
    for name, i in before.items():
        if name not in after:
            out.append(("Model unloaded", f"{name}: {_model_name(i)}{_on_gpus(i)} freed"))
    return out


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
        self._popup: subprocess.Popen | None = None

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
        if self._popup is not None and self._popup.poll() is None:
            self._popup.terminate()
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

    def load_per_gpu(self) -> dict[str, Any]:
        """Reload the last one-model-per-GPU setup that was started from the panel."""
        last = httpx.get(f"{self.base}/api/triple/last", timeout=10).json().get("assignments")
        if not last:
            raise RuntimeError("No one-model-per-GPU setup yet: start one from the control panel.")
        r = httpx.post(f"{self.base}/api/triple", json={"assignments": last, "preview": False},
                       timeout=60 + 300 * len(last))
        data = r.json()
        if r.status_code >= 400:
            raise RuntimeError(data.get("error", f"load failed ({r.status_code})"))
        return data

    def unload(self) -> dict[str, Any]:
        r = httpx.post(f"{self.base}/api/unload", json={}, timeout=60)
        return r.json()

    def open_panel(self) -> None:
        webbrowser.open(f"{self.base}/")

    def go_back(self) -> None:
        """Ask the launcher for the previous version. Also works when the panel doesn't."""
        previous = updates.status().get("previous")
        if previous and _confirm(f"Go back to version {previous['version']} "
                                 f"({previous['commit'][:7]})? Loaded models unload first and "
                                 "load again afterwards."):
            updates.request("back")

    def open_popup(self) -> None:
        """The status popup (one row per GPU, with its light); a second click closes it."""
        if self._popup is not None and self._popup.poll() is None:
            self._popup.terminate()
            self._popup = None
            return
        kwargs: dict[str, Any] = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        self._popup = subprocess.Popen(
            [sys.executable, "-m", "unsloth_mcp.popup", "--base", self.base,
             "--style", self.cfg.mcp.panel_style], stdin=subprocess.DEVNULL, **kwargs)

    def open_log(self) -> None:
        if sys.platform == "win32":
            os.startfile(self.log_path)  # type: ignore[attr-defined]  # noqa: S606
        else:
            webbrowser.open(self.log_path.as_uri())


def _light(segments, size: int, gap: int = 0, glow: float = 1.0):
    """Status lights of `size` px: one whole round dot per segment, side by side.

    A lit dot gets a halo: a bright inner ring and a wide soft glow, scaled by `glow`
    (the tray pulses it gently between about 0.6 and 1). Returns the image and the padding
    left round the dots for the halo.
    """
    from PIL import Image, ImageDraw, ImageFilter

    n = len(segments)
    pad = max(6, round(size * 0.55))  # room for the halo to fade out before the image edge
    width = n * size + (n - 1) * gap
    img = Image.new("RGBA", (width + 2 * pad, size + 2 * pad), (0, 0, 0, 0))
    boxes = [(pad + k * (size + gap), pad) for k in range(n)]
    if any(lit for _, lit in segments):
        for spread, alpha, blur in ((pad * 0.45, 170, pad * 0.42), (pad * 0.15, 240, pad * 0.18)):
            halo = Image.new("RGBA", img.size, (0, 0, 0, 0))
            hd = ImageDraw.Draw(halo)
            for (x, y), (rgb, lit) in zip(boxes, segments):
                if lit:
                    e = spread * glow
                    hd.ellipse((x - e, y - e, x + size - 1 + e, y + size - 1 + e),
                               fill=tuple(rgb) + (round(alpha * glow),))
            img.alpha_composite(halo.filter(ImageFilter.GaussianBlur(max(1.0, blur))))
    d = ImageDraw.Draw(img)
    for (x, y), (rgb, _) in zip(boxes, segments):
        d.ellipse((x, y, x + size - 1, y + size - 1), fill=tuple(rgb) + (255,))
    return img, pad


# Dot size and gap for 1, 2 and 3 GPUs: plain icon, then the badge on Unsloth's sticker.
# (About 1.5x the first version, at the user's request.)
_PLAIN = {1: (40, 0), 2: (24, 5), 3: (16, 3)}
_BADGE = {1: (28, 0), 2: (18, 3), 3: (13, 3)}
PULSE = (1.0, 0.9, 0.75, 0.62, 0.75, 0.9)  # glow strength per tray frame: a slow, slight pulse


def _icon_image(segments, unsloth: bool = False, glow: float = 1.0):
    """The tray icon: status lights, or Unsloth's sticker with the lights as a badge.

    `segments` is light_segments()'s list, or one (r, g, b) colour for a plain lit light.
    Each GPU in use gets its own whole dot, in GPU order.
    """
    from PIL import Image, ImageDraw

    if isinstance(segments, tuple):
        segments = [(segments, True)]
    segments = list(segments)[:3]
    n = len(segments)
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    sticker_path = brand_file("sticker-96.png") if unsloth else None
    if sticker_path is not None:  # fetched with `unsloth-mcp get-unsloth-logo`
        sticker = Image.open(sticker_path).convert("RGBA").resize((60, 60), Image.Resampling.LANCZOS)
        img.alpha_composite(sticker, (0, 0))
        size, gap = _BADGE[n]
        light, pad = _light(segments, size, gap, glow)
        w = n * size + (n - 1) * gap
        x0, y0 = 63 - w - 6, 63 - size - 6
        if n == 1:  # a dark ring keeps the badge visible on the sticker
            d.ellipse((x0, y0, 63, 63), fill=(24, 24, 24, 255))
        else:  # a dark pill along the bottom right holds one dot per GPU
            d.rounded_rectangle((x0, y0, 63, 63), radius=(size + 6) // 2, fill=(24, 24, 24, 255))
        _paste(img, light, x0 + 3 - pad, y0 + 3 - pad)
        return img
    d.rounded_rectangle((2, 2, 62, 62), radius=14, fill=(24, 24, 27, 255))
    size, gap = _PLAIN[n]
    light, pad = _light(segments, size, gap, glow)
    w = n * size + (n - 1) * gap
    _paste(img, light, 32 - w // 2 - pad, 32 - size // 2 - pad)
    return img


def _paste(img, light, x: int, y: int) -> None:
    """alpha_composite that allows the halo to run past the icon's edge (it is clipped there)."""
    left, top = max(0, -x), max(0, -y)
    right, bottom = min(light.width, img.width - x), min(light.height, img.height - y)
    img.alpha_composite(light.crop((left, top, right, bottom)), (x + left, y + top))


def _confirm(text: str) -> bool:
    if sys.platform != "win32":
        return True
    import ctypes
    return ctypes.windll.user32.MessageBoxW(None, text, "unsloth-mcp", 0x04 | 0x20) == 6


def _update_items(pystray, ctl: TrayController) -> list:
    """Version, update and go back. The panel's Updates card shows the details."""
    def label(_item) -> str:
        st = updates.status()
        if st.get("activity"):
            return f"{st['activity']['step']}..."
        if st.get("available") and not st.get("skipped"):
            return "Update available..."
        return f"Updates (version {st['version']})..."

    return [
        pystray.MenuItem(label, lambda: webbrowser.open(f"{ctl.base}/#updates")),
        pystray.MenuItem("Go back to the previous version", lambda: threading.Thread(
            target=_safe, args=(ctl.go_back,), daemon=True).start(),
            visible=lambda _item: bool(updates.status().get("previous"))),
        pystray.Menu.SEPARATOR,
    ]


def build_menu(pystray, ctl: TrayController):
    items = [
        pystray.MenuItem("GPU status", lambda: _safe(ctl.open_popup), default=True),  # left-click
        pystray.MenuItem("Open control panel", lambda: ctl.open_panel()),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem(f"Load model (default: {ctl.cfg.defaults.preset})",
                         lambda: _safe(ctl.load)),
    ]
    def loader(name: str):
        return lambda: _safe(ctl.load, name)  # pystray wants 0, 1 or 2 parameters

    for name, preset in ctl.cfg.presets.items():
        if preset.auto:  # "single" is for one-model-per-GPU loads, below
            items.append(pystray.MenuItem(f"Load model ({name})", loader(name)))
    items.append(pystray.MenuItem(  # can take minutes, so off the tray's own thread
        "Load last one-model-per-GPU setup",
        lambda: threading.Thread(target=_safe, args=(ctl.load_per_gpu,), daemon=True).start()))
    items += [
        pystray.MenuItem("Unload all models", lambda: _safe(ctl.unload)),
        pystray.Menu.SEPARATOR,
        *(_update_items(pystray, ctl) if updates.app_home() else []),
        pystray.MenuItem("Diagnostics", lambda: webbrowser.open(f"{ctl.base}/#diagnostics")),
        pystray.MenuItem("Diagnostic log folder", lambda: webbrowser.open(diag.ROOT.as_uri())),
        pystray.MenuItem("Open server log", lambda: ctl.open_log()),
        pystray.MenuItem("Quit (unloads models)", lambda icon: icon.stop()),
    ]
    return pystray.Menu(*items)


def run_tray(ctl: TrayController, poll_s: float = 3.0) -> None:
    import pystray

    unsloth = ctl.cfg.mcp.panel_style.startswith("unsloth")
    colours = ctl.cfg.mcp.gpu_colors
    icon = pystray.Icon("unsloth-mcp", _icon_image([(COLOURS["idle"], False)], unsloth), "unsloth-mcp",
                        build_menu(pystray, ctl))
    stop = threading.Event()

    shown = {"segs": None, "pulse": ctl.cfg.mcp.pulse}  # what the icon shows; pulse() redraws its glow

    def pulse() -> None:
        frame = 0
        while not stop.wait(0.5):
            segs = shown["segs"]
            if segs and any(lit for _, lit in segs) and shown["pulse"]:
                frame = (frame + 1) % len(PULSE)
                icon.icon = _icon_image(segs, unsloth, PULSE[frame])

    def poll() -> None:
        last, prev, first = None, None, True
        while not stop.is_set():
            st = ctl.state()
            if first or overall_state(st) != overall_state(prev):
                diag.event("tray.health." + overall_state(st))
            if ctl.cfg.mcp.notifications:
                for title, msg in events(prev, st, first):
                    try:
                        icon.notify(msg, title)  # a Windows toast from the tray icon
                    except Exception as exc:  # noqa: BLE001  a toast must never stop the polling
                        _report(f"toast failed: {exc}")
            prev, first = st, False
            _, segs = light_segments(st, (st or {}).get("gpu_colors") or colours)  # panel picks win
            if segs != last:
                icon.icon = _icon_image(segs, unsloth)
                last = shown["segs"] = segs
            if st and isinstance(st.get("pulse"), bool):
                shown["pulse"] = st["pulse"]  # switched in the panel
            for title, msg in updates.news():
                try:
                    icon.notify(msg[:250], title)
                except Exception as exc:  # noqa: BLE001
                    _report(f"toast failed: {exc}")
            icon.update_menu()  # the update entries change with the launcher's state
            icon.title = summary(st)[:127]  # Windows tooltips are limited to 128 chars
            stop.wait(poll_s)

    def setup(ic) -> None:
        ic.visible = True
        diag.event("tray.visible")
        threading.Thread(target=poll, daemon=True).start()
        threading.Thread(target=pulse, daemon=True).start()
        threading.Thread(target=watch_launcher, args=(ctl, stop, ic.stop), daemon=True).start()

    try:
        icon.run(setup=setup)
    finally:
        stop.set()
        ctl.stop_server()


def watch_launcher(ctl: TrayController, stop: threading.Event, quit_app) -> None:
    """Tell the launcher the tray is up, and quit when it wants to switch versions."""
    while not stop.is_set():
        try:
            updates.heartbeat(ctl.base)
        except OSError as exc:
            _report(f"heartbeat failed: {exc}")
        if updates.stop_requested():
            quit_app()
            return
        stop.wait(1)


def run_headless(ctl: TrayController) -> None:
    """The tray's job without an icon, for PCs with no desktop and for the update check."""
    stop = threading.Event()
    try:
        watch_launcher(ctl, stop, stop.set)
    except KeyboardInterrupt:
        pass
    finally:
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
    ap.add_argument("--headless", action="store_true", help="Run without a tray icon")
    args = ap.parse_args(argv)
    try:
        diag.event("tray.ui.import")
        if not args.headless:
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
    (run_headless if args.headless else run_tray)(ctl)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
