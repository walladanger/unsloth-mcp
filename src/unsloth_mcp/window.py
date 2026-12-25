"""What the two frameless windows share: the controls the page asks for, and a remembered size.

app_window.py shows the whole control panel and monitor_window.py only the monitor. In both the page
draws the title bar and the edges, and calls Api to move, resize, minimise, maximise or close.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def available() -> bool:
    """Whether pywebview is installed: pip install ".[app]" """
    return importlib.util.find_spec("webview") is not None


@dataclass(frozen=True)
class Size:
    """A window's smallest and first size, and the file in ~/.unsloth-mcp that keeps the last one."""
    file: str
    min_w: int
    min_h: int
    width: int
    height: int

    def path(self) -> Path:
        return Path.home() / ".unsloth-mcp" / self.file

    def load(self) -> dict[str, int]:
        try:
            data = json.loads(self.path().read_text(encoding="utf-8"))
            return {k: min(10000, max(low, int(data[k]))) for k, low in (("width", self.min_w), ("height", self.min_h))}
        except (OSError, ValueError, KeyError, TypeError):
            return {"width": self.width, "height": self.height}

    def save(self, width: int, height: int) -> None:
        try:
            self.path().parent.mkdir(parents=True, exist_ok=True)
            self.path().write_text(json.dumps({"width": width, "height": height}), encoding="utf-8")
        except OSError:
            pass  # the next window opens at the default size


class Api:
    """What the page may ask for. pywebview hides names that start with an underscore from the page."""

    def __init__(self, size: Size) -> None:
        self._size = size
        self._window: Any = None
        self._full = False
        self._before: Any = None  # where the window was before it was maximised

    def minimize(self) -> None:
        self._window.minimize()

    def fullscreen(self) -> bool:
        self._window.toggle_fullscreen()
        self._full = not self._full
        return self._full

    def maximize(self) -> bool:
        """Fill the screen but leave the taskbar in view; a second call puts the window back."""
        if self._full:
            self.fullscreen()
            return self._before is not None
        if sys.platform == "win32":
            # Windows itself would maximise a window without a frame over the taskbar
            self._before = _fill_work_area(self._window.native.Handle.ToInt64(), self._before)
        else:
            self._window.restore() if self._before else self._window.maximize()
            self._before = None if self._before else True
        return self._before is not None

    def close(self) -> None:
        self._window.destroy()

    def resize(self, width: float, height: float, keep_right: bool, keep_bottom: bool) -> None:
        """New size in CSS pixels; `keep_*` holds that edge still while the opposite one is dragged."""
        from webview.window import FixPoint
        if self._full or self._before:
            return
        fix = (FixPoint.EAST if keep_right else FixPoint.WEST) | (FixPoint.SOUTH if keep_bottom else FixPoint.NORTH)
        w, h = max(self._size.min_w, int(width)), max(self._size.min_h, int(height))
        self._window.resize(w, h, fix)
        self._size.save(w, h)


def _user32() -> Any:  # pragma: no cover - Windows only
    import ctypes
    from ctypes import wintypes as w

    dll = ctypes.WinDLL("user32")
    dll.FindWindowW.argtypes, dll.FindWindowW.restype = [w.LPCWSTR, w.LPCWSTR], w.HWND
    dll.MonitorFromWindow.argtypes, dll.MonitorFromWindow.restype = [w.HWND, w.DWORD], w.HANDLE
    dll.GetMonitorInfoW.argtypes = [w.HANDLE, ctypes.c_void_p]
    dll.GetWindowRect.argtypes = [w.HWND, ctypes.POINTER(w.RECT)]
    dll.SetWindowPos.argtypes = [w.HWND, w.HWND, *[ctypes.c_int] * 4, w.UINT]
    dll.ShowWindow.argtypes = [w.HWND, ctypes.c_int]
    dll.IsIconic.argtypes = dll.SetForegroundWindow.argtypes = [w.HWND]
    return dll


def _fill_work_area(hwnd: int, before: Any) -> Any:  # pragma: no cover - Windows only
    """Give the window the screen it is on, less the taskbar; or, with `before`, its old place."""
    import ctypes
    from ctypes import wintypes as w

    class MonitorInfo(ctypes.Structure):
        _fields_ = [("cbSize", w.DWORD), ("rcMonitor", w.RECT), ("rcWork", w.RECT), ("dwFlags", w.DWORD)]

    dll, old, info = _user32(), w.RECT(), MonitorInfo(cbSize=ctypes.sizeof(MonitorInfo))
    dll.GetWindowRect(hwnd, ctypes.byref(old))
    if before is None:
        dll.GetMonitorInfoW(dll.MonitorFromWindow(hwnd, 2), ctypes.byref(info))  # 2: the nearest screen
        to = info.rcWork
    else:
        to = w.RECT(*before)
    dll.SetWindowPos(hwnd, None, to.left, to.top, to.right - to.left, to.bottom - to.top, 0x0014)  # keep order and focus
    return (old.left, old.top, old.right, old.bottom) if before is None else None


def bring_to_front(title: str) -> bool:
    """Show the window with this exact title if one is open (Windows only)."""
    if sys.platform != "win32":
        return False
    dll = _user32()  # pragma: no cover - Windows only
    hwnd = dll.FindWindowW(None, title)
    if not hwnd:
        return False
    if dll.IsIconic(hwnd):
        dll.ShowWindow(hwnd, 9)  # 9: restore from the taskbar
    dll.SetForegroundWindow(hwnd)
    return True


def park_when_minimised(window: Any) -> None:
    """A minimised web view keeps drawing unless it is told to stop."""
    window.events.minimized += lambda: window.run_js("window.monitor && window.monitor.park(true)")
    window.events.restored += lambda: window.run_js("window.monitor && window.monitor.park(false)")
