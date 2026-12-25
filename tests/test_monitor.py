"""The monitor: readings, their checks, and the route that opens its own window."""

import subprocess
import sys
import types

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from unsloth_mcp import monitor_window, panel, supervisor, telemetry, window

GOOD = "0, NVIDIA GeForce RTX 3090, 40, 1024, 24576, 55, 120.50, 350.00, 1700\n"


def smi(monkeypatch, text=None, error=None):
    calls = []

    def run(args, **_kw):
        calls.append(args)
        if error:
            raise error
        return subprocess.CompletedProcess(args, 0, stdout=text, stderr="")

    monkeypatch.setattr(supervisor.subprocess, "run", run)
    monkeypatch.setitem(sys.modules, "pynvml", None)  # not installed
    return calls


def test_smi_rows_and_missing_sensors(monkeypatch):
    smi(monkeypatch, GOOD + "1, NVIDIA GeForce RTX 4070, [N/A], 900, 12282, 40, [Not Supported], 200.00, 300\nbroken line\n")
    first, second = telemetry.read_smi()
    assert (first["util_pct"], first["used_mib"], first["power_w"], first["temp_c"]) == (40, 1024, 120.5, 55)
    assert second["util_pct"] is None and second["power_w"] is None  # unknown, not 0


@pytest.mark.parametrize(("key", "value"), [
    ("util_pct", 101), ("util_pct", -1), ("temp_c", 4000), ("power_w", float("nan")), ("used_mib", 30000)])
def test_impossible_readings_are_left_out(key, value):
    gpu = {"index": 0, "name": "x", "util_pct": 1, "used_mib": 1, "total_mib": 24576, "temp_c": 40, "power_w": 20,
           "power_limit_w": 350, "clock_mhz": 300, key: value}
    out, bad = telemetry.clean(gpu)
    assert out[key] is None and bad == [key]
    assert out["total_mib"] == 24576


def test_one_reading_is_shared(monkeypatch):
    calls = smi(monkeypatch, GOOD)
    s = telemetry.Sampler()
    first = s.read()
    assert s.read() is first and len(calls) == 1
    s._at -= telemetry.SMI_EVERY + 1
    assert s.read()["seq"] == 2 and len(calls) == 2
    assert first["gpu_source"] == "nvidia-smi" and first["rejected"] == []


def test_no_gpu_tools(monkeypatch):
    smi(monkeypatch, error=FileNotFoundError())
    data = telemetry.Sampler().read()
    assert data["gpu_source"] == "none" and data["gpus"] == []
    assert data["ram"]["total_mib"] > 0


def test_nvml_units_and_missing_sensor(monkeypatch):
    class NVMLError(Exception):
        def __init__(self, value):
            self.value = value

    def unsupported(_h):
        raise NVMLError(3)

    n = types.ModuleType("pynvml")
    n.__dict__.update(
        NVMLError=NVMLError, NVML_ERROR_UNINITIALIZED=1, NVML_ERROR_GPU_IS_LOST=15, NVML_ERROR_DRIVER_NOT_LOADED=9,
        NVML_TEMPERATURE_GPU=0, NVML_CLOCK_SM=1, nvmlMemory_v2=2, nvmlInit=lambda: None, nvmlDeviceGetCount=lambda: 1,
        nvmlDeviceGetHandleByIndex=lambda i: i, nvmlDeviceGetName=lambda _h: b"RTX 3090",
        nvmlDeviceGetMemoryInfo=lambda _h, version: types.SimpleNamespace(used=2 * telemetry.MIB, total=24576 * telemetry.MIB),
        nvmlDeviceGetUtilizationRates=lambda _h: types.SimpleNamespace(gpu=0), nvmlDeviceGetTemperature=lambda _h, _s: 41,
        nvmlDeviceGetPowerUsage=lambda _h: 28500, nvmlDeviceGetEnforcedPowerLimit=unsupported,
        nvmlDeviceGetClockInfo=lambda _h, _c: 210)
    monkeypatch.setitem(sys.modules, "pynvml", n)
    data = telemetry.Sampler().read()
    assert data["gpu_source"] == "nvml"
    assert data["gpus"] == [{"index": 0, "name": "RTX 3090", "util_pct": 0, "used_mib": 2.0, "total_mib": 24576.0,
                             "temp_c": 41, "power_w": 28.5, "power_limit_w": None, "clock_mhz": 210}]


def test_cpu_use_comes_from_the_counters():
    assert telemetry.cpu_use([(10, 100), (0, 100), (5, 50)], [(15, 110), (0, 110), (5, 50)]) == [50.0, 0.0, None]


@pytest.fixture
def client(monkeypatch):
    routes = []

    class Mcp:
        def custom_route(self, path, methods, **_kw):
            def add(fn):
                from starlette.routing import Route
                routes.append(Route(path, fn, methods=methods))
                return fn
            return add

    from unsloth_mcp.config import Config
    ctl = types.SimpleNamespace(cfg=Config(), mgr=types.SimpleNamespace(all=list))
    panel.add_panel_routes(Mcp(), ctl)
    return TestClient(Starlette(routes=routes), base_url="http://127.0.0.1:8765", client=("127.0.0.1", 5000))


def test_only_the_frameless_window_may_build_functions(client):
    assert "unsafe-eval" not in client.get("/monitor").headers["content-security-policy"]
    assert "unsafe-eval" not in client.get("/").headers["content-security-policy"]
    assert "unsafe-eval" in client.get("/monitor?window=1").headers["content-security-policy"]
    assert "unsafe-eval" in client.get("/?window=1").headers["content-security-policy"]


def test_window_opens_once_with_checked_values(client, monkeypatch):
    started = []

    class Proc:
        def poll(self):
            return None

    monkeypatch.setattr(window, "available", (lambda: True))
    monkeypatch.setattr(panel.subprocess, "Popen", lambda args, **_kw: started.append(args) or Proc())
    body = {"style": "--evil", "fx": "nope", "background": "red;x"}
    assert client.post("/api/monitor/window", json=body).json() == {"native": True, "state": "opened"}
    assert client.post("/api/monitor/window", json=body).json()["state"] == "already open"
    assert len(started) == 1 and "--evil" not in started[0] and "nope" not in started[0] and "red;x" not in started[0]


def test_window_needs_this_pc_and_this_page(client, monkeypatch):
    monkeypatch.setattr(window, "available", (lambda: False))
    assert client.post("/api/monitor/window", json={}).json() == {"native": False}
    cross = client.post("/api/monitor/window", json={}, headers={"Origin": "http://evil.example", "Sec-Fetch-Site": "cross-site"})
    assert cross.status_code == 403


def test_window_size_is_remembered_within_limits(monkeypatch, tmp_path):
    monkeypatch.setattr(window.Size, "path", lambda self: tmp_path / "x" / self.file)
    size = monitor_window.SIZE
    assert size.load() == {"width": 980, "height": 640}
    size.save(800, 5)
    assert size.load() == {"width": 800, "height": size.min_h}
    (tmp_path / "x" / size.file).write_text("[1]")
    assert size.load() == {"width": 980, "height": 640}
