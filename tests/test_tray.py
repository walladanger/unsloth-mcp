"""The tray's controller (server start, load, unload, quit) without the GUI."""

import json
import os
import socket
import sys
from pathlib import Path

import pytest

from unsloth_mcp.config import load_config
from unsloth_mcp.tray import COLOURS, TrayController, light_segments, overall_state, summary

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


GPU_COLOURS = {"1": "#22D3EE", "2": "#A78BFA"}
CYAN, VIOLET = (0x22, 0xD3, 0xEE), (0xA7, 0x8B, 0xFA)


def _st(*inst):
    return {"status": {"instances": [{"instance": f"m{n}", **i} for n, i in enumerate(inst)]}}


def test_light_follows_gpu_colour():
    # loading: the GPU's colour at half brightness, not lit
    key, segs = light_segments(_st({"state": "starting", "gpu_indices": [1]}), GPU_COLOURS)
    assert key == "starting" and segs == [((17, 106, 119), False)]
    # ready: full colour, lit
    assert light_segments(_st({"state": "ready", "gpu_indices": [1]}), GPU_COLOURS)[1] == [(CYAN, True)]
    # one model on both GPUs: two dots, in GPU order
    assert light_segments(_st({"state": "ready", "gpu_indices": [2, 1]}), GPU_COLOURS)[1] == \
        [(CYAN, True), (VIOLET, True)]
    # two models, one still loading: that GPU stays dim
    segs = light_segments(_st({"state": "ready", "gpu_indices": [1]},
                              {"state": "starting", "gpu_indices": [2]}), GPU_COLOURS)[1]
    assert segs == [(CYAN, True), ((84, 70, 125), False)]
    # no GPUs chosen means all of them: every configured colour
    assert len(light_segments(_st({"state": "ready", "gpu_indices": None}), GPU_COLOURS)[1]) == 2
    # an unconfigured GPU falls back to green; failed and idle keep red and grey
    assert light_segments(_st({"state": "ready", "gpu_indices": [5]}), GPU_COLOURS)[1] == \
        [((0x22, 0xC5, 0x5E), True)]
    assert light_segments(_st({"state": "failed", "gpu_indices": [1]}), GPU_COLOURS)[1] == \
        [(COLOURS["failed"], False)]
    assert light_segments(_st(), GPU_COLOURS)[1] == [(COLOURS["idle"], False)]


def test_lit_icon_glows_and_dim_does_not(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MCP_BRAND_DIR", str(tmp_path / "none"))
    pytest.importorskip("PIL")
    from unsloth_mcp.tray import _icon_image
    dim = _icon_image([((17, 106, 119), False)])
    lit = _icon_image([(CYAN, True)])
    assert dim.getpixel((32, 32))[:3] == (17, 106, 119)
    assert lit.getpixel((32, 32))[:3] == CYAN
    # just outside the light: the glow tints the background only when lit
    assert dim.getpixel((32, 7))[:3] == (24, 24, 27)
    _, g, b = lit.getpixel((32, 7))[:3]
    assert b > 27 and g > 24
    # two GPUs: two whole dots side by side, never one split light
    two = _icon_image([(CYAN, True), (VIOLET, True)])
    assert two.getpixel((18, 32))[:3] == CYAN and two.getpixel((46, 32))[:3] == VIOLET
    assert two.getpixel((32, 32))[:3] != CYAN and two.getpixel((32, 32))[:3] != VIOLET  # gap
    three = _icon_image([(CYAN, True), (VIOLET, False), ((248, 113, 113), True)])
    assert three.getpixel((13, 32))[:3] == CYAN and three.getpixel((51, 32))[:3] == (248, 113, 113)


def test_menu_builds(ctl: TrayController):
    os.environ.setdefault("PYSTRAY_BACKEND", "dummy")
    pystray = pytest.importorskip("pystray")
    from unsloth_mcp.tray import build_menu
    labels = [i.text for i in build_menu(pystray, ctl).items if i is not pystray.Menu.SEPARATOR]
    assert labels == ["GPU status", "Open control panel", "Open in browser", "Load model (default: lean)", "Load model (full)",
                      "Load model (lean)", "Load last one-model-per-GPU setup", "Unload all models",
                      "Diagnostics",
                      "Diagnostic log folder", "Open server log",
                      "Quit (unloads models)"]


def test_toast_events():
    from unsloth_mcp.tray import events
    loading = _st({"state": "starting", "gpu_indices": [1, 2],
                   "load_options": {"model": "D:\\Models\\Qwen4.gguf"}})
    ready = _st({"state": "ready", "gpu_indices": [1, 2], "load_seconds": 41.2,
                 "served_models": ["Qwen4.gguf"]})
    assert events(None, ready, first=True) == []  # nothing on start-up
    assert events(_st(), loading) == [("Loading model", "m0: Qwen4.gguf on GPU 1+2")]
    assert events(loading, ready) == [("Model ready", "m0: Qwen4.gguf loaded in 41s on GPU 1+2")]
    assert events(ready, ready) == []
    failed = _st({"state": "failed", "error": "out of memory"})
    assert events(loading, failed) == [("Model failed to load", "m0: out of memory")]
    assert events(ready, _st()) == [("Model unloaded", "m0: Qwen4.gguf on GPU 1+2 freed")]
    assert events(ready, None)[0][0] == "unsloth-mcp stopped answering"
    assert events(None, _st())[0][0] == "unsloth-mcp is back"


def test_popup_rows_list_every_gpu():
    from unsloth_mcp.popup import gpu_rows
    st = _st({"state": "ready", "gpu_indices": [1], "served_models": ["Qwen4.gguf"],
              "load_options": {"context_length": 524288}},
             {"state": "starting", "gpu_indices": [2], "load_options": {"model": "small.gguf"}})
    st["status"]["gpus"] = [
        {"index": 0, "name": "NVIDIA GeForce RTX 4070", "used_mib": 900, "total_mib": 12282},
        {"index": 1, "name": "NVIDIA GeForce RTX 3090", "used_mib": 23000, "total_mib": 24576},
        {"index": 2, "name": "NVIDIA GeForce RTX 3090", "used_mib": 4000, "total_mib": 24576}]
    rows = gpu_rows(st, GPU_COLOURS)
    assert [r["index"] for r in rows] == [0, 1, 2]
    assert rows[0]["reserved"] and rows[0]["state"] == "not used by unsloth-mcp"
    assert rows[1] == {**rows[1], "name": "RTX 3090", "light": "#22D3EE", "lit": True,
                       "state": "ready", "models": ["m0: Qwen4.gguf · 512K"]}
    assert rows[2]["light"] == "#54467D" and rows[2]["lit"] is False and rows[2]["state"] == "loading"


def test_lit_light_has_a_halo_and_pulses():
    pytest.importorskip("PIL")
    from unsloth_mcp.tray import _icon_image
    bright, soft = _icon_image([(CYAN, True)]), _icon_image([(CYAN, True)], glow=0.62)
    # the halo reaches well past the light, and the pulse dims it without moving the light
    assert sum(bright.getpixel((32, 6))[:3]) > sum(soft.getpixel((32, 6))[:3])
    assert bright.getpixel((32, 32))[:3] == soft.getpixel((32, 32))[:3] == CYAN
