"""The control panel as an app: what opens it, and the real window on Windows."""

import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

from unsloth_mcp import app_window


class Tray:
    def __init__(self, code=None):
        self.code = code

    def poll(self):
        return self.code


def controller(answers):
    replies = iter(answers)
    return types.SimpleNamespace(server_up=lambda: next(replies), log_path="server.log")


def test_opens_the_browser_without_pywebview(monkeypatch):
    opened = []
    monkeypatch.setattr(app_window, "available", lambda: False)
    monkeypatch.setattr(app_window.webbrowser, "open", opened.append)
    assert app_window.open_panel("http://127.0.0.1:8765") == "browser"
    assert opened == ["http://127.0.0.1:8765/"]


def test_opens_the_app_with_the_same_config(monkeypatch):
    started = []
    monkeypatch.setattr(app_window, "available", lambda: True)
    monkeypatch.setattr(app_window.subprocess, "Popen", lambda cmd, **_kw: started.append(cmd))
    assert app_window.open_panel("http://127.0.0.1:8765", "my.toml") == "app"
    assert started == [[sys.executable, "-m", "unsloth_mcp.app_window", "--config", "my.toml"]]


def test_a_running_server_is_left_alone(monkeypatch):
    monkeypatch.setattr(app_window.subprocess, "Popen", lambda *_a, **_kw: pytest.fail("started a second server"))
    assert app_window.ensure_server(controller([True])) is None


@pytest.mark.parametrize(("answers", "code", "says"), [
    ([False, False, True], None, None),
    ([False, False], 1, "server.log"),
])
def test_starts_the_tray_and_says_what_went_wrong(monkeypatch, answers, code, says):
    started = []
    monkeypatch.setattr(app_window.time, "sleep", lambda _s: None)
    monkeypatch.setattr(app_window.subprocess, "Popen", lambda cmd, **_kw: started.append(cmd) or Tray(code))
    problem = app_window.ensure_server(controller(answers))
    assert started == [[sys.executable, "-m", "unsloth_mcp.tray"]]
    assert problem is None if says is None else says in problem


def test_an_install_with_updates_is_started_by_its_launcher(monkeypatch, tmp_path):
    started = []
    monkeypatch.setenv("UNSLOTH_MCP_APP_HOME", str(tmp_path))
    monkeypatch.setenv("UNSLOTH_MCP_COMMIT", "a" * 40)
    monkeypatch.setattr(app_window.time, "sleep", lambda _s: None)
    monkeypatch.setattr(app_window.subprocess, "Popen", lambda cmd, **_kw: started.append(cmd) or Tray(0))
    # 0: a launcher is already running and is switching versions, so its server answers a little later
    assert app_window.ensure_server(controller([False, False, False, True]), "my.toml") is None
    assert [cmd[1:] for cmd in started] == [[str(tmp_path / "launcher" / "launcher.py")]]


def test_the_icon_ships_with_the_package():
    assert app_window.ICON.read_bytes()[:4] == b"\0\0\1\0"


@pytest.mark.skipif(sys.platform != "win32", reason="opens a real window in WebView2")
def test_the_real_window_on_windows(tmp_path):
    pytest.importorskip("webview")
    out = tmp_path / "result.json"
    run = subprocess.run([sys.executable, str(Path(__file__).with_name("window_smoke.py")), str(out)],
                         capture_output=True, text=True, timeout=120, check=False)
    assert out.is_file(), run.stdout + run.stderr
    got = json.loads(out.read_text())
    assert not [name for name, good in got["checks"].items() if not good], got
    assert run.returncode == 0, run.stderr
