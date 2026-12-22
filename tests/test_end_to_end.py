"""Run the real MCP server over HTTP against the fake engine, using the MCP client."""

import json
import os
import socket
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import anyio
import httpx
import psutil
import pytest
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client

FAKE = Path(__file__).with_name("fake_engine.py")
FAKE_MCP = Path(__file__).with_name("fake_mcp_launcher.py")


def reserve_test_ports() -> tuple[int, int]:
    """Find a free engine pair and a distinct MCP port on the same interface."""
    for _ in range(100):
        with ExitStack() as stack:
            engine, second, mcp = [
                stack.enter_context(socket.socket()) for _ in range(3)
            ]
            engine.bind(("127.0.0.1", 0))
            eport = engine.getsockname()[1]
            if eport == 65535:
                continue
            try:
                second.bind(("127.0.0.1", eport + 1))
            except OSError:
                continue
            mcp.bind(("127.0.0.1", 0))
            return eport, mcp.getsockname()[1]
    raise RuntimeError("Could not find a free pair of consecutive engine ports")


@pytest.fixture
def server(tmp_path: Path):
    models = tmp_path / "Models"
    models.mkdir()
    (models / "Qwen4-35B-A3B-UD-Q8_K_XL.gguf").write_bytes(b"x" * 100)
    eport, mport = reserve_test_ports()
    cfg = tmp_path / "config.toml"
    q = json.dumps  # a JSON string is a valid TOML basic string
    cmd = "[" + ", ".join(q(x) for x in [sys.executable, str(FAKE)]) + "]"
    cfg.write_text(f"""
[engine]
command = {cmd}
port = {eport}
startup_timeout_s = 30
log_file = {q(str(tmp_path / "engine.log"))}
[defaults]
model = "Qwen4"
gpus = ["3090"]
preset = "auto"
[models]
dirs = [{q(str(models))}]
[mcp]
max_models = 2
port = {mport}
panel_style = "revline-telemetry"
[presets.full]
description = "512K"
min_free_vram_gb = 46
context_length = 524288
cache_type_k = "q8_0"
cache_type_v = "q8_0"
[presets.lean]
description = "256K"
context_length = 262144
cache_type_k = "q4_0"
cache_type_v = "q4_0"
n_cpu_moe = 4
""")
    used = tmp_path / "gpu_used_mib"
    used.write_text("10")
    server_log = tmp_path / "server.log"
    with server_log.open("wb") as log:
        brand = tmp_path / "brand"  # stands in for a fetched Unsloth logo
        brand.mkdir()
        (brand / "sticker-96.png").write_bytes(b"\x89PNG fake")
        home = tmp_path / "home"  # speed log and colours stay out of the real home folder
        home.mkdir()
        env = dict(os.environ, UNSLOTH_MCP_BRAND_DIR=str(brand), HOME=str(home), USERPROFILE=str(home))
        proc = subprocess.Popen([sys.executable, str(FAKE_MCP), str(used),
                                 "--config", str(cfg)],
                                stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            deadline = time.monotonic() + 20
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    socket.create_connection(("127.0.0.1", mport), timeout=0.5).close()
                    break
                except OSError:
                    time.sleep(0.2)
            else:
                pytest.fail(f"MCP server failed to start:\n{server_log.read_text(errors='replace')}")
            yield f"http://127.0.0.1:{mport}/mcp", eport, used, mport
        finally:
            try:
                children = psutil.Process(proc.pid).children(recursive=True)
            except psutil.NoSuchProcess:
                children = []
            proc.terminate()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(5)
            for child in reversed(children):
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
            psutil.wait_procs(children, timeout=5)


async def call(session, name, **args):
    res = await session.call_tool(name, args)
    assert not res.is_error, res.content
    return res.structured_content


def test_full_flow(server):
    url, eport, *_ = server

    async def run():
        async with streamable_http_client(url) as (r, w, *_):
            async with ClientSession(r, w) as s:
                await s.initialize()
                tools = {t.name for t in (await s.list_tools()).tools}
                report = await call(s, "get_diagnostics", limit=50)
                assert any(e["event"] == "lifespan.ready" for e in report["events"])
                assert {"server_status", "list_local_models", "load_model", "unload_model",
                        "chat", "complete", "get_logs", "connection_info"} <= tools

                st = await call(s, "server_status")
                assert st["instances"] == [] and st["max_models"] == 2
                assert [g["index"] for g in st["gpus"]] == [0, 1, 2]

                lm = await call(s, "list_local_models")
                assert lm["models"][0]["name"] == "Qwen4-35B-A3B-UD-Q8_K_XL"

                ld = await call(s, "load_model", gpus=["3090"], wait_seconds=20)
                assert ld["status"]["state"] == "ready", ld
                assert ld["command"][ld["command"].index("--model") + 1].endswith(".gguf")
                assert ld["status"]["api_key_known"]
                assert ld["status"]["gpu_indices"] == [1, 2]
                engine_pid = ld["status"]["managed_pid"]
                children = psutil.Process(engine_pid).children(recursive=True)
                assert children

                c = await call(s, "chat", prompt="hello", enable_thinking=True)
                assert c["content"] == "echo: hello" and c["reasoning"] == "thinking"
                assert c["usage"]["ctx"] == 524288

                cp = await call(s, "complete", prompt="hello")
                assert cp["text"] == "hello world"

                ci = await call(s, "connection_info")
                assert ci["models"][0]["openai_base_url"] == f"http://127.0.0.1:{eport}/v1"

                # reload with a different context restarts the engine
                ld2 = await call(s, "load_model", context_length=8192, gpus=["3090"], wait_seconds=20)
                assert ld2["status"]["state"] == "ready"
                assert ld2["status"]["managed_pid"] != engine_pid
                assert not psutil.pid_exists(engine_pid) or \
                    psutil.Process(engine_pid).status() == psutil.STATUS_ZOMBIE
                c2 = await call(s, "chat", prompt="x")
                assert c2["usage"]["ctx"] == 8192

                sp = await call(s, "speed_test")
                assert sp["gen_tokens_per_s"] == 123.4 and sp["prompt_tokens_per_s"] == 999.5
                assert [g["index"] for g in sp["gpus"]] == [1, 2] and sp["context_length"] == 8192
                assert len(sp["history"]) == 1 and sp["source"] == "engine"

                # agents can plan a download but not start one unless the config allows it
                res = await s.call_tool("download_model", {"repo": "unsloth/X-GGUF", "quant": "Q4_K_M",
                                                           "confirm_bytes": 1})
                assert res.is_error and "control panel" in res.content[0].text

                logs = await call(s, "get_logs", lines=50)
                assert any("fake engine args" in line for line in logs["lines"])
                assert any("CUDA_VISIBLE_DEVICES=1,2 CUDA_DEVICE_ORDER=PCI_BUS_ID" in line
                           for line in logs["lines"])

                un = await call(s, "unload_model")
                assert un["stopped"] == ["main"]
                st = await call(s, "server_status")
                assert all(i["state"] == "stopped" for i in st["instances"])
                for ch in children:
                    assert not ch.is_running() or ch.status() == psutil.STATUS_ZOMBIE

    anyio.run(run)


def test_failed_load_reports_logs(server):
    url, *_ = server

    async def run():
        async with streamable_http_client(url) as (r, w, *_):
            async with ClientSession(r, w) as s:
                await s.initialize()
                ld = await call(s, "load_model", extra_args=["--crash"], wait_seconds=10)
                assert "exited with code 3" in ld["error"]
                assert "failed to load model" in ld["error"]
                assert ld["status"]["state"] == "failed"
                # a failed load still holds its slot until unloaded
                un = await call(s, "unload_model", instance="main")
                assert un["stopped"] == []

    anyio.run(run)


def test_two_models_on_separate_gpus(server):
    url, eport, *_ = server

    async def run():
        async with streamable_http_client(url) as (r, w, *_):
            async with ClientSession(r, w) as s:
                await s.initialize()
                a = await call(s, "load_model", instance="main", gpus=["1"], wait_seconds=20)
                b = await call(s, "load_model", instance="small", model="Qwen4", gpus=["2"],
                               context_length=32768, wait_seconds=20)
                assert a["status"]["state"] == b["status"]["state"] == "ready"
                assert "warning" not in b
                assert a["status"]["engine_url"].endswith(str(eport))
                assert b["status"]["engine_url"].endswith(str(eport + 1))

                ca = await call(s, "chat", prompt="a")
                cb = await call(s, "chat", prompt="b", instance="small")
                assert ca["usage"]["port"] == eport and cb["usage"]["port"] == eport + 1
                assert cb["usage"]["ctx"] == 32768

                ci = await call(s, "connection_info")
                assert [m["instance"] for m in ci["models"]] == ["main", "small"]

                third = await s.call_tool("load_model", {"instance": "third", "wait_seconds": 0})
                assert third.is_error and "limit is 2" in third.content[0].text

                # reloading an existing instance is allowed and keeps its port
                b2 = await call(s, "load_model", instance="small", gpus=["2"], wait_seconds=20)
                assert b2["status"]["engine_url"] == b["status"]["engine_url"]

                # sharing a GPU gets a warning
                un = await call(s, "unload_model", instance="small")
                assert un["stopped"] == ["small"]
                c = await call(s, "load_model", instance="other", gpus=["3090"], wait_seconds=20)
                assert "main" in c["warning"]

                un = await call(s, "unload_model")
                assert sorted(un["stopped"]) == ["main", "other"]

    anyio.run(run)


def test_auto_preset_follows_free_memory(server):
    url, _eport, used, _ = server

    async def run():
        async with streamable_http_client(url) as (r, w, *_):
            async with ClientSession(r, w) as s:
                await s.initialize()
                p = await call(s, "list_presets")
                assert p["auto_would_pick"] == "full"
                assert p["memory"]["gpu_indices"] == [1, 2]  # the 4070 is not counted
                used.write_text("5000")  # something else is using ~10GB of the 3090s
                p = await call(s, "list_presets")
                assert p["auto_would_pick"] == "lean"

                ld = await call(s, "load_model", wait_seconds=20)
                assert ld["preset"] == "lean" and "auto picked 'lean'" in ld["preset_reason"]
                o = ld["status"]["load_options"]
                assert o["context_length"] == 262144 and o["cache_type_k"] == "q4_0"
                assert o["n_cpu_moe"] == 4 and "--n-cpu-moe" in ld["command"]

                used.write_text("10")
                ld = await call(s, "load_model", preset="full", context_length=400000,
                                wait_seconds=20)
                o = ld["status"]["load_options"]
                assert ld["preset"] == "full" and o["context_length"] == 400000  # override wins
                assert o["cache_type_k"] == "q8_0" and o["n_cpu_moe"] == 0

                bad = await s.call_tool("load_model", {"preset": "nope", "wait_seconds": 0})
                assert bad.is_error and "Unknown preset" in bad.content[0].text
                await call(s, "unload_model")

    anyio.run(run)


def test_control_panel(server):
    _url, _eport, _used, mport = server
    base = f"http://127.0.0.1:{mport}"
    page = httpx.get(base + "/")
    assert "diagnostics.js" in page.text
    report = httpx.get(base + "/api/diagnostics")
    assert report.headers["cache-control"] == "no-store"
    assert report.json()["events"][-1]["event"] == "panel.open"
    assert httpx.get(base + "/api/diagnostics", headers={"Origin": "https://example.org"}).status_code == 403
    assert page.status_code == 200 and "Unsloth control panel" in page.text
    assert 'data-style="revline-telemetry"' in page.text  # [mcp] panel_style
    css = httpx.get(base + "/static/panel.css")
    assert css.status_code == 200 and "revline-studio-night" in css.text
    assert httpx.get(base + "/static/panel.js").status_code == 200
    font = httpx.get(base + "/static/fonts/barlow-latin-400-normal.woff2")
    assert font.status_code == 200 and font.headers["content-type"] == "font/woff2"
    logo = httpx.get(base + "/brand/unsloth/sticker-96.png")
    assert logo.status_code == 200 and logo.headers["content-type"] == "image/png"
    assert httpx.get(base + "/brand/unsloth/logo-white-text.png").status_code == 404  # not fetched
    assert httpx.get(base + "/brand/unsloth/..%2f..%2fserver.py").status_code == 404
    assert 'value="unsloth-dark"' in page.text and "brand/unsloth/logo-white-text.png" in page.text
    assert httpx.get(base + "/static/../server.py").status_code == 404
    assert httpx.get(base + "/static/%2e%2e/server.py").status_code == 404
    assert httpx.get(base + "/static/fonts/../../config.py").status_code == 404
    st = httpx.get(base + "/api/state").json()
    assert st["presets"]["auto_would_pick"] == "full"
    assert st["models"]["models"][0]["name"] == "Qwen4-35B-A3B-UD-Q8_K_XL"
    assert st["gpu_colors"] == {"0": "#22D3EE", "1": "#A78BFA", "2": "#F87171"}

    evil = httpx.post(base + "/api/load", json={}, headers={"Origin": "https://evil.example"})
    assert evil.status_code == 403
    form = httpx.post(base + "/api/load", data={"instance": "x"})
    assert form.status_code == 400
    bad = httpx.post(base + "/api/load", json={"rm": "-rf"})
    assert bad.status_code == 400 and "Unknown field" in bad.json()["error"]

    r = httpx.post(base + "/api/load", json={"preset": "lean", "wait_seconds": 20},
                   headers={"Origin": base})
    assert r.status_code == 200, r.text
    assert r.json()["status"]["state"] == "ready"
    st = httpx.get(base + "/api/state").json()
    assert st["connections"]["models"][0]["openai_base_url"].endswith("/v1")
    logs = httpx.get(base + "/api/logs?instance=main").json()
    assert any("fake engine args" in line for line in logs["lines"])
    un = httpx.post(base + "/api/unload", json={}, headers={"Origin": base})
    assert un.json()["stopped"] == ["main"]
