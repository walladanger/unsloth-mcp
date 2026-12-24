"""The monitor in a window of its own, without a frame: `python -m unsloth_mcp.monitor_window`.

It is a separate small process that shows the panel's /monitor page in the web view that Windows
already has (WebView2, through pywebview). The page draws the title bar and asks this process to
move, resize, minimise, fill the screen or close. Needs: pip install ".[monitor]"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

MIN_W, MIN_H = 360, 260
DEFAULT = {"width": 980, "height": 640}


def _saved() -> Path:
    return Path.home() / ".unsloth-mcp" / "monitor_window.json"


def load_size() -> dict[str, int]:
    try:
        data = json.loads(_saved().read_text(encoding="utf-8"))
        return {k: min(10000, max(low, int(data[k]))) for k, low in (("width", MIN_W), ("height", MIN_H))}
    except (OSError, ValueError, KeyError, TypeError):
        return dict(DEFAULT)


def save_size(width: int, height: int) -> None:
    try:
        _saved().parent.mkdir(parents=True, exist_ok=True)
        _saved().write_text(json.dumps({"width": width, "height": height}), encoding="utf-8")
    except OSError:
        pass  # the next window opens at the default size


class Api:
    """What the page may ask for. pywebview hides names that start with an underscore from the page."""

    def __init__(self) -> None:
        self._window: Any = None
        self._full = False

    def minimize(self) -> None:
        self._window.minimize()

    def fullscreen(self) -> bool:
        self._window.toggle_fullscreen()
        self._full = not self._full
        return self._full

    def close(self) -> None:
        self._window.destroy()

    def resize(self, width: float, height: float, keep_right: bool, keep_bottom: bool) -> None:
        """New size in CSS pixels; `keep_*` holds that edge still while the opposite one is dragged."""
        from webview.window import FixPoint
        if self._full:
            return
        fix = (FixPoint.EAST if keep_right else FixPoint.WEST) | (FixPoint.SOUTH if keep_bottom else FixPoint.NORTH)
        w, h = max(MIN_W, int(width)), max(MIN_H, int(height))
        self._window.resize(w, h, fix)
        save_size(w, h)


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - needs a display
    ap = argparse.ArgumentParser(prog="unsloth-mcp-monitor")
    ap.add_argument("--base", default="http://127.0.0.1:8765")
    ap.add_argument("--style", default="")
    ap.add_argument("--fx", default="full", choices=("full", "calm", "off"))
    ap.add_argument("--background", default="#111316")
    args = ap.parse_args(argv)
    import webview

    query = urlencode({"window": "1", "fx": args.fx, **({"style": args.style} if args.style else {})})
    api = Api()
    api._window = window = webview.create_window(
        "Unsloth monitor", f"{args.base.rstrip('/')}/monitor?{query}", js_api=api, frameless=True,
        easy_drag=False, min_size=(MIN_W, MIN_H), background_color=args.background, **load_size())
    # A minimised web view keeps drawing unless it is told to stop.
    window.events.minimized += lambda: window.run_js("window.monitor && window.monitor.park(true)")
    window.events.restored += lambda: window.run_js("window.monitor && window.monitor.park(false)")
    webview.start()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
