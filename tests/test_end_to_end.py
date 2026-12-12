"""Run the real MCP server over HTTP against the fake engine, using the MCP client."""

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import anyio
import psutil
import pytest
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client

FAKE = Path(__file__).with_name("fake_engine.py")


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture
def server(tmp_path: Path):
    models = tmp_path / "Models"
    models.mkdir()
    (models / "Qwen4-35B-A3B-UD-Q8_K_XL.gguf").write_bytes(b"x" * 100)
    eport, mport = free_port(), free_port()
    cfg = tmp_path / "config.toml"
    cmd = [sys.executable, str(FAKE)]
    cfg.write_text(
        f"[engine]\ncommand = {cmd!r}\nport = {eport}\nstartup_timeout_s = 30\n"
        f"log_file = {str(tmp_path / 'engine.log')!r}\n"
        f"[defaults]\nmodel = 'Qwen4'\ncontext_length = 524288\n"
        f"[models]\ndirs = [{str(models)!r}]\n"
        f"[mcp]\nport = {mport}\n".replace('"', "'").replace("['", '["').replace("']", '"]')
        .replace("', '", '", "')
    )
    bindir = tmp_path / "bin"
    bindir.mkdir()
    smi = bindir / "nvidia-smi"
    smi.write_text("#!/bin/sh\n"
                   "echo '0, NVIDIA GeForce RTX 4070, 900, 12282, 3'\n"
                   "echo '1, NVIDIA GeForce RTX 3090, 10, 24576, 0'\n"
                   "echo '2, NVIDIA GeForce RTX 3090, 10, 24576, 0'\n")
    smi.chmod(0o755)
    env = dict(os.environ, PATH=f"{bindir}{os.pathsep}{os.environ['PATH']}")
    proc = subprocess.Popen([sys.executable, "-m", "unsloth_mcp", "--config", str(cfg)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    deadline = time.time() + 20
    while time.time() < deadline:
        try:
            socket.create_connection(("127.0.0.1", mport), timeout=0.5).close()
            break
        except OSError:
            time.sleep(0.2)
    yield f"http://127.0.0.1:{mport}/mcp", eport
    proc.terminate()
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        proc.kill()


async def call(session, name, **args):
    res = await session.call_tool(name, args)
    assert not res.is_error, res.content
    return res.structured_content


def test_full_flow(server):
    url, eport = server

    async def run():
        async with streamable_http_client(url) as (r, w, *_):
            async with ClientSession(r, w) as s:
                await s.initialize()
                tools = {t.name for t in (await s.list_tools()).tools}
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
    url, _ = server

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
    url, eport = server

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
