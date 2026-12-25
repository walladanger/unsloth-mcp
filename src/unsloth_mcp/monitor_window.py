"""The monitor in a window of its own, without a frame: `python -m unsloth_mcp.monitor_window`.

It is a separate small process that shows the panel's /monitor page in the web view that Windows
already has (WebView2, through pywebview). Needs: pip install ".[app]"
"""

from __future__ import annotations

import argparse
from urllib.parse import urlencode

from .window import Api, Size, park_when_minimised

SIZE = Size("monitor_window.json", 360, 260, 980, 640)


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - needs a display
    ap = argparse.ArgumentParser(prog="unsloth-mcp-monitor")
    ap.add_argument("--base", default="http://127.0.0.1:8765")
    ap.add_argument("--style", default="")
    ap.add_argument("--fx", default="full", choices=("full", "calm", "off"))
    ap.add_argument("--background", default="#111316")
    args = ap.parse_args(argv)
    import webview

    query = urlencode({"window": "1", "fx": args.fx, **({"style": args.style} if args.style else {})})
    api = Api(SIZE)
    api._window = window = webview.create_window(
        "Unsloth monitor", f"{args.base.rstrip('/')}/monitor?{query}", js_api=api, frameless=True,
        easy_drag=False, min_size=(SIZE.min_w, SIZE.min_h), background_color=args.background, **SIZE.load())
    park_when_minimised(window)
    webview.start()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
