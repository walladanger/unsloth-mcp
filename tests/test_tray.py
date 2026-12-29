"""The tray's controller (server start, load, unload, quit) without the GUI."""

import json
import socket
import struct
import sys
import time
import zlib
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
    from unsloth_mcp.tray import _icon_image
    assert _icon_image([(COLOURS["ready"], True)]).size == 32
    plain = _icon_image([(COLOURS["failed"], False)])  # logo not fetched: plain icon
    assert plain.getpixel(16, 16)[:3] == COLOURS["failed"]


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
    from unsloth_mcp.picture import draw
    dim = draw((((17, 106, 119), False),))
    lit = draw(((CYAN, True),))
    assert dim.getpixel(32, 32)[:3] == (17, 106, 119)
    assert lit.getpixel(32, 32)[:3] == CYAN
    # just outside the light: the glow tints the background only when lit
    assert dim.getpixel(32, 7)[:3] == (24, 24, 27)
    _, g, b, _ = lit.getpixel(32, 7)
    assert b > 27 and g > 24
    # two GPUs: two whole dots side by side, never one split light
    two = draw(((CYAN, True), (VIOLET, True)))
    assert two.getpixel(18, 32)[:3] == CYAN and two.getpixel(46, 32)[:3] == VIOLET
    assert two.getpixel(32, 32)[:3] not in (CYAN, VIOLET)  # gap
    three = draw(((CYAN, True), (VIOLET, False), ((248, 113, 113), True)))
    assert three.getpixel(13, 32)[:3] == CYAN and three.getpixel(51, 32)[:3] == (248, 113, 113)


def _png(kind, rows, *extra):
    def chunk(name, body):
        return struct.pack(">I", len(body)) + name + body + bytes(4)  # the reader does not check the sum
    h, w = len(rows), len(rows[0]) - 1
    w //= {2: 3, 3: 1, 6: 4}[kind]
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, kind, 0, 0, 0))
            + b"".join(chunk(n, b) for n, b in extra) + chunk(b"IDAT", zlib.compress(b"".join(map(bytes, rows)))))


def test_reads_the_kinds_of_png_a_logo_may_be():
    from unsloth_mcp.picture import read_png
    # one row per filter: none, left, up, average, Paeth
    rows = [[0, 10, 20, 30, 40, 50, 60], [1, 1, 2, 3, 4, 5, 6], [2, 1, 1, 1, 1, 1, 1],
            [3, 1, 1, 1, 1, 1, 1], [4, 1, 1, 1, 1, 1, 1]]
    w, h, px = read_png(_png(2, rows))
    want = [[10, 20, 30, 40, 50, 60], [1, 2, 3, 5, 7, 9], [2, 3, 4, 6, 8, 10], [2, 2, 3, 5, 6, 7], [3, 3, 4, 6, 7, 8]]
    assert (w, h) == (2, 5)
    assert [[v for i in (0, 4) for v in px[y * 8 + i:y * 8 + i + 3]] for y in range(5)] == want
    assert read_png(_png(3, [[0, 1, 0]], (b"PLTE", bytes([1, 2, 3, 4, 5, 6])), (b"tRNS", b"\x00")))[2] == \
        bytes([4, 5, 6, 255, 1, 2, 3, 0])
    for bad in (b"GIF89a", _png(6, [[0, 1, 2, 3, 4]])[:-12]):
        with pytest.raises((ValueError, zlib.error)):
            read_png(bad)


def test_lights_sit_on_the_sticker_and_a_broken_one_is_skipped(tmp_path):
    from unsloth_mcp.picture import draw
    good, bad = tmp_path / "good.png", tmp_path / "bad.png"
    good.write_bytes(_png(6, [[0] + [200, 100, 50, 255] * 96] * 96))
    bad.write_bytes(b"not a picture")
    icon = draw(((CYAN, True),), good)
    assert icon.getpixel(10, 10) == (200, 100, 50, 255) and icon.getpixel(46, 46)[:3] == CYAN
    assert icon.getpixel(62, 2)[3] == 0  # clear beside the sticker
    assert draw(((CYAN, True),), bad).getpixel(32, 32)[:3] == CYAN


def test_icon_bits_are_upside_down_bgra():
    from unsloth_mcp.picture import Picture
    pic = Picture(2)
    pic.blend(0, (1, 2, 3), 1.0)
    bits = pic.icon_bits()
    assert struct.unpack("<IiiHH", bits[:16]) == (40, 2, 4, 1, 32)
    assert bits[40:56] == bytes(8) + bytes([3, 2, 1, 255]) + bytes(4) and len(bits) == 40 + 16 + 8


def test_menu_builds(ctl: TrayController):
    from unsloth_mcp.tray import build_menu
    stopped = []
    menu = build_menu(ctl, lambda: stopped.append(True))
    assert [i.text for i in menu if i] == [
        "GPU status", "Open control panel", "Open in browser", "Load model (default: lean)", "Load model (full)",
        "Load model (lean)", "Load last one-model-per-GPU setup", "Unload all models", "Diagnostics",
        "Diagnostic log folder", "Open server log", "Quit (unloads models)"]
    assert [i.text for i in menu if i and i.default] == ["GPU status"]
    menu[-1].action()
    assert stopped == [True]


def test_menu_offers_updates_and_going_back(ctl: TrayController, tmp_path, monkeypatch):
    from unsloth_mcp.tray import build_menu
    old, new = "a" * 40, "b" * 40
    monkeypatch.setenv("UNSLOTH_MCP_APP_HOME", str(tmp_path))
    monkeypatch.setenv("UNSLOTH_MCP_COMMIT", new)

    def labels(**state):
        (tmp_path / "state.json").write_text(json.dumps(state))
        return [i.text for i in build_menu(ctl, lambda: None) if i]

    assert any(t.startswith("Updates (version ") for t in labels())
    assert "Update available..." in labels(available={"sha": old})
    assert "Installing..." in labels(activity={"step": "Installing"})
    assert "Go back to the previous version" not in labels(previous=old)  # no longer installed
    (tmp_path / "versions" / old[:12]).mkdir(parents=True)
    (tmp_path / "versions" / old[:12] / "installed.json").write_text('{"version": "0.7.0"}')
    assert "Go back to the previous version" in labels(previous=old)
    monkeypatch.setattr("unsloth_mcp.tray._confirm", lambda _text: True)
    ctl.go_back()
    assert json.loads((tmp_path / "request.json").read_text())["action"] == "back"


@pytest.mark.skipif(sys.platform != "win32", reason="puts a real icon in the Windows notification area")
def test_the_real_icon_on_windows():
    import threading
    from unsloth_mcp import tray_icon as t
    from unsloth_mcp.picture import draw
    done, failed, seen = [], [], {}
    icon = t.TrayIcon("unsloth-mcp-test", draw(((CYAN, True),), size=32), "one", lambda: [
        t.Item("Left click", lambda: done.append("left"), default=True), t.SEPARATOR,
        t.Item("Breaks", lambda: 1 / 0), t.Item("Second & last", lambda: done.append("menu"))], failed.append)

    def wait(check):
        end = time.monotonic() + 10
        while not check() and time.monotonic() < end:
            time.sleep(0.05)
        return check()

    def clicks():
        try:
            seen["icon made"] = bool(icon._handle)
            seen["shown"] = icon._send(t.MODIFY, t.HAS_TIP)
            icon.set_picture(draw(((VIOLET, False),), size=32))
            icon.set_title("two")
            seen["toast"] = icon.notify("message", "title")
            t.windows().PostMessage(icon._hwnd, t.WM_ICON, 0, t.LEFT_UP)
            seen["left click"] = wait(lambda: done == ["left"])
            for keys, good in ((2, lambda: bool(failed)), (3, lambda: done[-1:] == ["menu"])):
                t.windows().PostMessage(icon._hwnd, t.WM_ICON, 0, t.RIGHT_UP)
                time.sleep(1)  # the menu is open
                for key in [0x28] * keys + [0x0D]:  # down, then Enter
                    t.windows().PostMessage(icon._hwnd, 0x0100, key, 0)
                seen[f"menu item {keys}"] = wait(good)
            t.windows().PostMessage(icon._hwnd, t.WM_CLOSE, 0, 0)
        finally:
            icon.stop()

    worker = threading.Thread(target=clicks)
    icon.run(worker.start)
    worker.join(30)
    assert seen and not [k for k, v in seen.items() if not v], seen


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
    failed = gpu_rows(_st({"state": "failed", "gpu_indices": [1]}), GPU_COLOURS)
    assert [r["state"] for r in failed if r["index"] == 1] == ["failed"]


def test_lit_light_has_a_halo_and_pulses():
    from unsloth_mcp.picture import draw
    bright, soft = draw(((CYAN, True),)), draw(((CYAN, True),), glow=0.62)
    # the halo reaches well past the light, and the pulse dims it without moving the light
    assert sum(bright.getpixel(32, 6)[:3]) > sum(soft.getpixel(32, 6)[:3])
    assert bright.getpixel(32, 32)[:3] == soft.getpixel(32, 32)[:3] == CYAN
