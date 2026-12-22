import socket
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import anyio
import pytest

from unsloth_mcp import server
from unsloth_mcp.config import Config
from unsloth_mcp.supervisor import resolve_gpus


def test_triple(monkeypatch):
    ctl = server.Controller(Config())
    assert ctl.cfg.mcp.max_models == 3
    devices = [dict(uuid=f"GPU-{n}", index=2-n, used_mib=100, total_mib=12000, name="Test")
               for n in range(3)]
    monkeypatch.setattr(server, "list_gpus", lambda: devices)
    monkeypatch.setattr(ctl, "models", AsyncMock(return_value={"models": [{"path": "test", "size_gb": 1}]}))
    rows = [dict(uuid=g["uuid"], model="test", context=32768) for g in devices]
    assert resolve_gpus(["GPU-0"], devices) == [2]

    async def check():
        assert len((await ctl.triple(rows))["plan"]) == 3
        assert not ctl.mgr.all()
        with pytest.raises(ValueError, match="repeated"):
            await ctl.triple([rows[0], rows[0], rows[2]])
        devices[2]["used_mib"] = 11500
        with pytest.raises(ValueError, match="headroom"):
            await ctl.triple(rows)
        devices[2]["used_mib"] = 100
        calls = []
        stopped = []

        class Worker:
            active = True

            def stop(self):
                stopped.append(True)

        async def fake(**kw):
            calls.append(kw)
            if len(calls) == 3:
                raise RuntimeError("load failure")
            return {"status": {"state": "ready"}}

        monkeypatch.setattr(ctl, "_load", fake)
        monkeypatch.setattr(ctl.mgr, "find", lambda name: Worker() if name != "gpu-c" else None)
        with pytest.raises(RuntimeError, match="load failure"):
            await ctl.triple(rows, False)
        assert [c["gpus"] for c in calls] == [["GPU-0"], ["GPU-1"], ["GPU-2"]]
        assert len(stopped) == 2

    anyio.run(check)


def test_occupied_port():
    cfg = Config()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        cfg.engine.port = sock.getsockname()[1]
        assert server.EngineManager(cfg).acquire("first").port != cfg.engine.port


def test_three_workers(tmp_path, monkeypatch):
    from unsloth_mcp import supervisor

    cfg = Config()
    cfg.model_dirs = [str(tmp_path)]
    cfg.engine.command = [sys.executable, str(Path(__file__).with_name("fake_engine.py"))]
    cfg.engine.log_file = str(tmp_path / "engine.log")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        cfg.engine.port = sock.getsockname()[1]
    cards = [dict(uuid=f"GPU-{n}", index=n, used_mib=0, total_mib=12000, name="Test")
             for n in range(3)]
    monkeypatch.setattr(server, "list_gpus", lambda: cards)
    monkeypatch.setattr(supervisor, "list_gpus", lambda: cards)
    model = tmp_path / "demo.gguf"
    model.write_bytes(b"demo")
    rows = [dict(uuid=g["uuid"], model=str(model), context=32768) for g in cards]
    ctl = server.Controller(cfg)

    async def run():
        try:
            result = await ctl.triple(rows, False)
            assert len({m["openai_base_url"] for m in result["models"]}) == 3
            for n, worker in enumerate(ctl.mgr.all()):
                assert f"CUDA_VISIBLE_DEVICES=GPU-{n} " in "\n".join(worker.logs())
            with pytest.raises(ValueError, match="active"):
                await ctl.triple(rows, False)
        finally:
            ctl.mgr.stop_all()

    anyio.run(run)


def test_one_model_per_3090(monkeypatch, tmp_path):
    # two rows: one model on each 3090; uses the "single" preset and remembers the setup
    monkeypatch.setattr(server, "LAST_PROFILE", tmp_path / "per_gpu_last.json")
    ctl = server.Controller(Config())
    devices = [dict(uuid="GPU-A", index=0, used_mib=300, total_mib=24576, name="NVIDIA GeForce RTX 3090"),
               dict(uuid="GPU-B", index=1, used_mib=300, total_mib=24576, name="NVIDIA GeForce RTX 3090"),
               dict(uuid="GPU-C", index=2, used_mib=1600, total_mib=12282, name="NVIDIA GeForce RTX 4070")]
    monkeypatch.setattr(server, "list_gpus", lambda: devices)
    monkeypatch.setattr(ctl, "models", AsyncMock(return_value={"models": [
        {"path": "gemma.gguf", "size_gb": 16.8}, {"path": "inkling.gguf", "size_gb": 17.5},
        {"path": "big.gguf", "size_gb": 28.5}]}))
    rows = [dict(uuid="GPU-A", model="gemma.gguf", context=65536),
            dict(uuid="GPU-B", model="inkling.gguf", context=65536)]
    calls = []

    async def fake(**kw):
        calls.append(kw)
        return {"status": {"state": "ready"}}

    async def check():
        plan = (await ctl.triple(rows))["plan"]
        assert [p["instance"] for p in plan] == ["gpu-a", "gpu-b"]
        assert all(p["preset"] == "single" and p["mtp"] is False for p in plan)
        assert server.load_last_profile() is None  # a preview saves nothing
        with pytest.raises(ValueError, match="two or three"):
            await ctl.triple(rows[:1])
        with pytest.raises(ValueError, match="headroom"):  # 28.5 GB won't fit one 3090
            await ctl.triple([rows[0], dict(uuid="GPU-B", model="big.gguf", context=65536)])
        monkeypatch.setattr(ctl, "_load", fake)
        monkeypatch.setattr(ctl, "connection_info", AsyncMock(return_value={"models": []}))
        await ctl.triple(rows, False)
        assert [c["gpus"] for c in calls] == [["GPU-A"], ["GPU-B"]]
        assert server.load_last_profile() == rows

    anyio.run(check)
    cfg = Config()
    cfg.mcp.max_models = 2
    with pytest.raises(ValueError, match="max_models = 3"):
        anyio.run(server.Controller(cfg).triple, rows + [dict(uuid="GPU-C", model="x", context=512)])
