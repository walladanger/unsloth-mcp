"""The tray's controller (server start, load, unload, quit) without the GUI."""

import json
import os
import socket
import sys
from pathlib import Path

import pytest

from unsloth_mcp.config import load_config
from unsloth_mcp.tray import COLOURS, TrayController, overall_state, summary

FAKE = Path(__file__).with_name("fake_engine.py")


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture
def ctl(tmp_path: Path):
    models = tmp_path / "Models"
    models.mkdir()
    (models / "Qwen4-35B-A3B-UD-Q8_K_XL.gguf").write_bytes(b"x" * 100)
    q = json.dumps
    cmd = "[" + ", ".join(q(x) for x in [sys.executable, str(FAKE)]) + "]"
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(f"""
[engine]
command = {cmd}
port = {free_port()}
startup_timeout_s = 30
log_file = {q(str(tmp_path / "engine.log"))}
[defaults]
model = "Qwen4"
preset = "lean"
[models]
dirs = [{q(str(models))}]
[mcp]
port = {free_port()}
[presets.full]
min_free_vram_gb = 46
context_length = 524288
[presets.lean]
context_length = 262144
""")
    c = TrayController(load_config(cfg_path), str(cfg_path), tmp_path / "server.log")
    yield c
    c.stop_server()


def wait_for(ctl: TrayController, want: str, timeout: float = 30) -> dict:
    import time
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        st = ctl.state()
        if overall_state(st) == want:
            return st
        time.sleep(0.5)
    raise AssertionError(f"never reached {want}: {summary(ctl.state())}")


def test_tray_lifecycle(ctl: TrayController):
    assert overall_state(ctl.state()) == "failed"  # nothing running yet
    ctl.start_server()
    assert ctl.proc is not None and not ctl.attached
    assert overall_state(ctl.state()) == "idle"
    assert "no model loaded" in summary(ctl.state())

    ctl.load()
    st = wait_for(ctl, "ready")
    assert "main: ready (Qwen4-35B-A3B-UD-Q8_K_XL.gguf)" in summary(st)
    engine_pid = st["status"]["instances"][0]["managed_pid"]

    # A second tray finds the running server and does not start another.
    other = TrayController(ctl.cfg, ctl.config_path, ctl.log_path)
    other.start_server()
    assert other.attached and other.proc is None

    # Quit unloads the model, then stops the server the tray started.
    server_pid = ctl.proc.pid
    ctl.stop_server()
    import psutil
    for pid in (engine_pid, server_pid):
        assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    assert ctl.state() is None
    assert ctl.log_path.exists()


def test_load_error_is_raised(ctl: TrayController):
    ctl.start_server()
    with pytest.raises(RuntimeError, match="Unknown preset"):
        ctl.load("nope")


def test_states_and_icon(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MCP_BRAND_DIR", str(tmp_path / "none"))
    assert overall_state(None) == "failed"
    mk = lambda *s: {"status": {"instances": [{"instance": "main", "state": x} for x in s]}}  # noqa: E731
    assert overall_state(mk()) == "idle"
    assert overall_state(mk("stopped")) == "idle"
    assert overall_state(mk("ready", "starting")) == "starting"
    assert overall_state(mk("ready", "failed")) == "failed"
    assert overall_state(mk("external")) == "ready"
    pytest.importorskip("PIL")
    from unsloth_mcp.tray import _icon_image
    assert _icon_image(COLOURS["ready"]).size == (64, 64)
    plain = _icon_image(COLOURS["failed"], unsloth=True)  # logo not fetched: plain icon
    assert plain.getpixel((32, 32))[:3] == COLOURS["failed"]


def test_menu_builds(ctl: TrayController):
    os.environ.setdefault("PYSTRAY_BACKEND", "dummy")
    pystray = pytest.importorskip("pystray")
    from unsloth_mcp.tray import build_menu
    labels = [i.text for i in build_menu(pystray, ctl).items if i is not pystray.Menu.SEPARATOR]
    assert labels == ["Open control panel", "Load model (default: lean)", "Load model (full)",
                      "Load model (lean)", "Unload all models", "Open server log",
                      "Quit (unloads models)"]
