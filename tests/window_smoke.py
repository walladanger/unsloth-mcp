"""Opens the real app window on the panel and presses its buttons: python window_smoke.py RESULT.json

test_app_window.py runs it on Windows. It needs a display and pywebview, and serves the panel itself.
"""

import json
import os
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.routing import Route

from unsloth_mcp import app_window, panel, window as frameless
from unsloth_mcp.config import Config

PORT = 18799


def serve():
    routes = []

    class Mcp:
        def custom_route(self, path, methods, **_kw):
            return lambda fn: routes.append(Route(path, fn, methods=methods)) or fn

    panel.add_panel_routes(Mcp(), types.SimpleNamespace(cfg=Config(), mgr=types.SimpleNamespace(all=list)))
    server = uvicorn.Server(uvicorn.Config(Starlette(routes=routes), host="127.0.0.1", port=PORT, log_level="critical"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)


def rect(win):
    return win.x, win.y, win.width, win.height


def drive(win, out):
    checks, seen = {}, {}
    try:
        win.events.loaded.wait(30)
        js = win.run_js
        for _ in range(100):
            if win.evaluate_js("!!(window.pywebview && window.pywebview.api && window.pywebview.api.maximize)"):
                break
            time.sleep(0.2)

        def press(label, wait=1.5):
            js(f"document.querySelector('.win-btns [aria-label={label}]').click()")
            time.sleep(wait)

        checks["header is the title bar"] = win.evaluate_js("document.documentElement.dataset.app === '' && !!document.querySelector('.top .win-drag')")
        checks["edges can be pulled"] = win.evaluate_js("document.querySelectorAll('.mon-edge').length") == 8
        start = seen["start"] = rect(win)
        js("pywebview.api.resize(900, 700, false, false)")
        time.sleep(1)
        seen["resized"] = rect(win)
        checks["resize"] = abs(win.width - 900) <= 2 and abs(win.height - 700) <= 2 and rect(win)[:2] == start[:2]
        js("""(() => { const d = document.querySelector('.win-drag'), at = (t, x, y, on) => on.dispatchEvent(
            new MouseEvent(t, { bubbles: true, clientX: x, clientY: y, screenX: x + screenX, screenY: y + screenY }));
            at('mousedown', 400, 10, d); at('mousemove', 440, 40, window); at('mouseup', 440, 40, window); })()""")
        time.sleep(1)
        moved = seen["dragged"] = rect(win)
        checks["drag by the header"] = moved[:2] != seen["resized"][:2]
        press("Maximise")
        seen["maximised"], seen["screen"] = rect(win), win.evaluate_js("[screen.availWidth, screen.availHeight, innerWidth, innerHeight]")
        aw, ah, iw, ih = seen["screen"]
        checks["maximise fills the screen but not the taskbar"] = abs(aw - iw) <= 2 and abs(ah - ih) <= 2
        press("Maximise")
        seen["put back"] = rect(win)
        checks["put back"] = rect(win) == moved
        if sys.platform == "win32":
            dll = frameless._user32()
            hwnd = win.native.Handle.ToInt64()
            press("Minimise")
            checks["minimise"] = bool(dll.IsIconic(hwnd))
            checks["opening again finds it"] = frameless.bring_to_front(app_window.TITLE)
            time.sleep(1)
            checks["and brings it back"] = not dll.IsIconic(hwnd)
        checks["size is remembered"] = app_window.SIZE.load() == {"width": 900, "height": 700}
        Path(out).write_text(json.dumps({"checks": checks, "seen": seen}))
        press("Close", 0)
        if not win.events.closed.wait(15):
            os._exit(3)  # still open
        # the program now has to end by itself
    except BaseException as exc:  # noqa: BLE001  the test shows it
        checks["ran to the end"] = False
        Path(out).write_text(json.dumps({"checks": checks, "seen": seen, "error": repr(exc)}))
        os._exit(4)


if __name__ == "__main__":
    # its own home, so a real app's size and choices are left alone
    home = Path(tempfile.mkdtemp())
    Path.home = classmethod(lambda _cls: home)
    serve()
    raise SystemExit(app_window.show(types.SimpleNamespace(base=f"http://127.0.0.1:{PORT}", server_up=lambda: True),
                                     then=lambda win: drive(win, sys.argv[1])))
