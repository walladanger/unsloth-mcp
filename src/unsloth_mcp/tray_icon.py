"""An icon in the Windows notification area, through Windows itself (ctypes), with no extra packages.

TrayIcon shows a picture, a tooltip, a right-click menu and toasts. run() keeps the calling thread
until stop(). The other methods may be called from any thread.
"""

from __future__ import annotations

import ctypes
import threading
from collections.abc import Callable
from ctypes import wintypes as w
from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace
from typing import Any

from .picture import Picture

SEPARATOR = None


@dataclass(frozen=True)
class Item:
    text: str
    action: Callable[[], Any]
    default: bool = False  # shown in bold, and what a left click does


Menu = list[Item | None]

_LRESULT = ctypes.c_ssize_t
_WNDPROC = getattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE)(_LRESULT, w.HWND, w.UINT, w.WPARAM, w.LPARAM)


class _WndClass(ctypes.Structure):
    _fields_ = [("style", w.UINT), ("lpfnWndProc", _WNDPROC), ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int), ("hInstance", w.HINSTANCE), ("hIcon", w.HANDLE),
                ("hCursor", w.HANDLE), ("hbrBackground", w.HANDLE), ("lpszMenuName", w.LPCWSTR),
                ("lpszClassName", w.LPCWSTR)]


class _NotifyData(ctypes.Structure):
    _fields_ = [("cbSize", w.DWORD), ("hWnd", w.HWND), ("uID", w.UINT), ("uFlags", w.UINT),
                ("uCallbackMessage", w.UINT), ("hIcon", w.HANDLE), ("szTip", w.WCHAR * 128),
                ("dwState", w.DWORD), ("dwStateMask", w.DWORD), ("szInfo", w.WCHAR * 256),
                ("uVersion", w.UINT), ("szInfoTitle", w.WCHAR * 64), ("dwInfoFlags", w.DWORD),
                ("guidItem", ctypes.c_byte * 16), ("hBalloonIcon", w.HANDLE)]


def _load(dll: Any, name: str, result: Any, *args: Any) -> Any:
    fn = getattr(dll, name)
    fn.restype, fn.argtypes = result, args
    return fn


@lru_cache(maxsize=1)
def windows() -> SimpleNamespace:  # pragma: no cover - tested on Windows
    """The Windows functions used here, with the types they take."""
    api = SimpleNamespace()
    user = ctypes.WinDLL("user32", use_last_error=True)
    api.GetModuleHandle = _load(ctypes.WinDLL("kernel32"), "GetModuleHandleW", w.HMODULE, w.LPCWSTR)
    api.NotifyIcon = _load(ctypes.WinDLL("shell32"), "Shell_NotifyIconW", w.BOOL, w.DWORD, ctypes.POINTER(_NotifyData))
    api.RegisterClass = _load(user, "RegisterClassW", w.ATOM, ctypes.POINTER(_WndClass))
    api.UnregisterClass = _load(user, "UnregisterClassW", w.BOOL, w.LPCWSTR, w.HINSTANCE)
    api.RegisterMessage = _load(user, "RegisterWindowMessageW", w.UINT, w.LPCWSTR)
    api.CreateWindow = _load(user, "CreateWindowExW", w.HWND, w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD,
                             *[ctypes.c_int] * 4, w.HWND, w.HMENU, w.HINSTANCE, w.LPVOID)
    api.DestroyWindow = _load(user, "DestroyWindow", w.BOOL, w.HWND)
    api.DefWindowProc = _load(user, "DefWindowProcW", _LRESULT, w.HWND, w.UINT, w.WPARAM, w.LPARAM)
    api.GetMessage = _load(user, "GetMessageW", ctypes.c_int, ctypes.POINTER(w.MSG), w.HWND, w.UINT, w.UINT)
    api.TranslateMessage = _load(user, "TranslateMessage", w.BOOL, ctypes.POINTER(w.MSG))
    api.DispatchMessage = _load(user, "DispatchMessageW", _LRESULT, ctypes.POINTER(w.MSG))
    api.PostMessage = _load(user, "PostMessageW", w.BOOL, w.HWND, w.UINT, w.WPARAM, w.LPARAM)
    api.PostQuit = _load(user, "PostQuitMessage", None, ctypes.c_int)
    api.CreateIcon = _load(user, "CreateIconFromResourceEx", w.HANDLE, ctypes.c_char_p, w.DWORD, w.BOOL, w.DWORD,
                           ctypes.c_int, ctypes.c_int, w.UINT)
    api.DestroyIcon = _load(user, "DestroyIcon", w.BOOL, w.HANDLE)
    api.CreateMenu = _load(user, "CreatePopupMenu", w.HMENU)
    api.AppendMenu = _load(user, "AppendMenuW", w.BOOL, w.HMENU, w.UINT, ctypes.c_size_t, w.LPCWSTR)
    api.SetDefaultItem = _load(user, "SetMenuDefaultItem", w.BOOL, w.HMENU, w.UINT, w.UINT)
    api.TrackMenu = _load(user, "TrackPopupMenu", ctypes.c_int, w.HMENU, w.UINT, *[ctypes.c_int] * 3,
                          w.HWND, w.LPVOID)
    api.DestroyMenu = _load(user, "DestroyMenu", w.BOOL, w.HMENU)
    api.GetCursor = _load(user, "GetCursorPos", w.BOOL, ctypes.POINTER(w.POINT))
    api.SetForeground = _load(user, "SetForegroundWindow", w.BOOL, w.HWND)
    return api


WM_CLOSE, WM_STOP, WM_ICON = 0x0010, 0x8001, 0x8002
LEFT_UP, RIGHT_UP = 0x0202, 0x0205
ADD, MODIFY, DELETE = 0, 1, 2
HAS_MESSAGE, HAS_ICON, HAS_TIP, HAS_INFO = 1, 2, 4, 16


class TrayIcon:
    def __init__(self, name: str, picture: Picture, title: str, menu: Menu | Callable[[], Menu],
                 on_error: Callable[[Exception], Any] = lambda _exc: None) -> None:
        self._name, self._picture, self._title = name, picture, title
        self._menu = menu if callable(menu) else lambda: menu  # asked for each time it opens
        self._on_error = on_error
        self._lock = threading.RLock()
        self._hwnd: Any = None
        self._handle: Any = None  # the picture as a Windows icon

    # ---- from any thread ---------------------------------------------------------------
    def set_picture(self, picture: Picture) -> None:
        if picture is not self._picture:
            self._picture = picture
            self._send(MODIFY, HAS_ICON)

    def set_title(self, title: str) -> None:
        if title != self._title:
            self._title = title
            self._send(MODIFY, HAS_TIP)

    def notify(self, message: str, title: str) -> bool:
        """A Windows toast."""
        return self._send(MODIFY, HAS_INFO, szInfo=message[:255], szInfoTitle=title[:63])

    def stop(self) -> None:
        windows().PostMessage(self._hwnd, WM_STOP, 0, 0)

    # ---- the icon's own thread -----------------------------------------------------------
    def run(self, started: Callable[[], Any] = lambda: None) -> None:
        """Show the icon, call `started`, and handle clicks until stop()."""
        module, kind = windows().GetModuleHandle(None), f"{self._name}-tray"
        back = windows().RegisterMessage("TaskbarCreated")  # Explorer restarted, or has only just started
        clicked = next((i for i in self._menu() if i and i.default), None)

        def handle(hwnd: Any, msg: int, wparam: int, lparam: int) -> int:
            if msg == WM_ICON and lparam == LEFT_UP and clicked:
                self._do(clicked)
            elif msg == WM_ICON and lparam == RIGHT_UP:
                self._open_menu()
            elif msg == WM_STOP:
                windows().PostQuit(0)
            elif msg == back:
                self._send(ADD, HAS_MESSAGE | HAS_ICON | HAS_TIP)
            elif msg != WM_CLOSE:  # only Quit in the menu ends the tray
                return windows().DefWindowProc(hwnd, msg, wparam, lparam)
            return 0

        proc = _WNDPROC(handle)  # kept in this frame for as long as Windows may call it
        if not windows().RegisterClass(ctypes.byref(_WndClass(lpfnWndProc=proc, hInstance=module, lpszClassName=kind))):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            # an ordinary hidden window: a message-only one is not told when Explorer restarts
            self._hwnd = windows().CreateWindow(0, kind, self._name, 0x80000000, 0, 0, 0, 0, None, None, module, None)
            if not self._hwnd:
                raise ctypes.WinError(ctypes.get_last_error())
            self._send(ADD, HAS_MESSAGE | HAS_ICON | HAS_TIP)
            started()
            msg = w.MSG()
            while windows().GetMessage(ctypes.byref(msg), None, 0, 0) > 0:
                windows().TranslateMessage(ctypes.byref(msg))
                windows().DispatchMessage(ctypes.byref(msg))
        finally:
            self._send(DELETE, 0)
            windows().DestroyWindow(self._hwnd)
            self._hwnd = None
            windows().UnregisterClass(kind, module)

    def _do(self, item: Item) -> None:
        try:
            item.action()
        except Exception as exc:  # noqa: BLE001  a menu click must never end the tray
            self._on_error(exc)

    def _open_menu(self) -> None:
        items, menu, at = self._menu(), windows().CreateMenu(), w.POINT()
        for n, item in enumerate(items, 1):
            if item is SEPARATOR:
                windows().AppendMenu(menu, 0x800, 0, None)
            else:
                windows().AppendMenu(menu, 0, n, item.text.replace("&", "&&"))
                if item.default:
                    windows().SetDefaultItem(menu, n, 0)
        windows().GetCursor(ctypes.byref(at))
        windows().SetForeground(self._hwnd)  # otherwise a click elsewhere would not close the menu
        # right and bottom edge at the pointer; return the choice instead of posting it
        picked = windows().TrackMenu(menu, 0x0008 | 0x0020 | 0x0100, at.x, at.y, 0, self._hwnd, None)
        windows().PostMessage(self._hwnd, 0, 0, 0)
        windows().DestroyMenu(menu)
        if picked and items[picked - 1]:
            self._do(items[picked - 1])

    def _send(self, what: int, flags: int, **values: Any) -> bool:
        with self._lock:  # two threads change the icon, and each frees the picture it replaces
            if not self._hwnd:
                return False
            old = None
            if flags & HAS_ICON:
                bits, size = self._picture.icon_bits(), self._picture.size
                old, self._handle = self._handle, windows().CreateIcon(bits, len(bits), True, 0x00030000, size, size, 0)
            data = _NotifyData(cbSize=ctypes.sizeof(_NotifyData), hWnd=self._hwnd, uID=1, uFlags=flags,
                               uCallbackMessage=WM_ICON, hIcon=self._handle, szTip=self._title[:127], **values)
            good = bool(windows().NotifyIcon(what, ctypes.byref(data)))
            if old:
                windows().DestroyIcon(old)
            return good
