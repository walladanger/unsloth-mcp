"""Fine-tuning through Unsloth Studio, against a fake Studio (no network, no GPU)."""

import json

import anyio
import httpx
import pytest

from unsloth_mcp import config, server, studio
from unsloth_mcp.config import Config, StudioConfig, load_config

KEY = "sk-unsloth-test"
CARDS = [{"index": 0, "name": "NVIDIA GeForce RTX 3090", "uuid": "GPU-A", "used_mib": 10, "total_mib": 24576},
         {"index": 1, "name": "NVIDIA GeForce RTX 3090", "uuid": "GPU-B", "used_mib": 10, "total_mib": 24576},
         {"index": 2, "name": "NVIDIA GeForce RTX 4070", "uuid": "GPU-C", "used_mib": 10, "total_mib": 12282}]


class FakeStudio:
    """The few Studio routes unsloth-mcp uses, answering as Studio 2026.12 does."""

    def __init__(self, port=8890):
        self.port, self.running, self.job = port, False, None
        self.refuse = self.slow_start = None
        self.calls, self.log = [], []

    def __call__(self, req: httpx.Request) -> httpx.Response:
        if req.url.port != self.port:
            raise httpx.ConnectError("closed", request=req)
        path = req.url.path
        if path == "/api/health":
            assert "authorization" not in req.headers  # the key goes only to a confirmed Studio
            return httpx.Response(200, json={"service": studio.SERVICE})
        if req.headers.get("authorization") != f"Bearer {KEY}":
            return httpx.Response(401, json={"detail": "Invalid key"})
        body = json.loads(req.content) if req.content else {}
        self.calls.append((req.method, path, body))
        if path == "/api/train/status":
            return httpx.Response(200, json={
                "job_id": self.job, "phase": "training" if self.running else "idle",
                "is_training_running": self.running, "message": "", "error": None,
                "details": {"step": 50, "total_steps": 200, "loss": 1.5} if self.running else None,
                "metric_history": {"steps": list(range(1, 51)), "loss": [3 - i / 25 for i in range(50)]}
                if self.running else None})
        if path == "/api/train/parallel/plan":
            return httpx.Response(200, json={"mode": "layer_split", "gpu_ids": body["gpu_ids"],
                                             "reason": "Two GPUs.", "warnings": [], "error": None,
                                             "estimate": {"required_gb": 21.5, "per_gpu_gb": []}})
        if path == "/api/train/start":
            self.log.append("start")
            if self.refuse:
                return httpx.Response(200, json={"job_id": "", "status": "error",
                                                 "message": "No", "error": self.refuse})
            self.running, self.job = True, "job_1"
            if self.slow_start:
                raise httpx.ReadTimeout("slow", request=req)
            return httpx.Response(200, json={"job_id": "job_1", "status": "queued", "message": "Queued"})
        if path == "/api/train/stop":
            if body.get("expected_job_id") != self.job:
                return httpx.Response(409, json={"detail": "The requested training job is no longer active."})
            self.running = False
            return httpx.Response(200, json={"status": "stopped", "message": "Stop requested."})
        if path == "/api/train/runs":
            return httpx.Response(200, json={"total": 1, "runs": [
                {"id": "job_0", "status": "completed", "final_loss": 0.9, "loss_sparkline": [1, 2]}]})
        if path == "/api/train/runs/job_0":
            return httpx.Response(200, json={"run": {"id": "job_0"}, "config": {}, "metrics": {
                "step_history": [1, 2, 3], "loss_step_history": [1, 3], "loss_history": [2.0, 1.0]}})
        if path == "/api/models/checkpoints":
            return httpx.Response(200, json={"models": [{"name": "run", "checkpoints": [
                {"display_name": "run", "path": "D:\\out\\run", "loss": 1.0}]}]})
        if path == "/api/export/status":
            return httpx.Response(200, json={"is_export_active": False, "run": None})
        if path == "/api/export/run":
            raise httpx.ReadTimeout("still exporting", request=req)
        return httpx.Response(200, json={})

    def sent(self, path):
        return [b for _, p, b in self.calls if p == path]


class LoadedModel:
    """Stands in for a running engine."""

    def __init__(self, name, gpus, log):
        self.name, self.gpu_indices, self.active, self.port, self.log = name, gpus, True, 8888, log

    def stop(self):
        self.active = False
        self.log.append(f"unload {self.name}")
        return True


@pytest.fixture
def rig(monkeypatch, tmp_path):
    fake = FakeStudio()
    monkeypatch.setattr(server, "list_gpus", lambda: CARDS)
    monkeypatch.delenv("UNSLOTH_STUDIO_URL", raising=False)
    monkeypatch.setattr(config, "studio_key_path", lambda: tmp_path / "studio_key.json")
    cfg = Config(studio=StudioConfig(api_key=KEY))
    cfg.defaults.gpus = ["3090"]
    mcp, ctl = server.build_server(cfg)
    ctl.studio.client._transport = httpx.MockTransport(fake)
    for name, gpus in (("main", [0, 1]), ("small", [2])):
        ctl.mgr._instances[name] = LoadedModel(name, gpus, fake.log)
    return fake, ctl, mcp


SPEC = dict(model="unsloth/Qwen4-35B-A3B-GGUF", gguf_variant="UD-Q4_K_XL", dataset="mlabonne/FineTome-100k",
            local_dataset="", project_name="test", training_type="LoRA/QLoRA", dataset_format="auto",
            subset="", train_split="train", max_seq_length=1024, num_epochs=1, max_steps=60,
            learning_rate=2e-4, batch_size=1, gradient_accumulation_steps=4, load_in_4bit=True,
            lora_r=16, lora_alpha=16)


def run(fn):
    return anyio.run(fn)


def test_a_request_starts_nothing_until_the_user_says_so(rig):
    fake, ctl, _ = rig

    async def go():
        req = await ctl.request_training(**SPEC)
        assert req["state"] == "waiting_for_user" and req["will_unload"] == ["main"]
        assert req["plan"]["estimate"]["required_gb"] == 21.5
        assert fake.log == [] and not fake.running
        with pytest.raises(ValueError, match="already waiting"):
            await ctl.request_training(**SPEC)
        with pytest.raises(ValueError, match="no longer waiting"):
            await ctl.start_training("mcp-someone-else")

        done = await ctl.start_training(req["id"])
        assert done["state"] == "started" and done["job_id"] == "job_1"
        assert fake.log == ["unload main", "start"]  # GPUs freed first; the 4070's model stays
        sent = fake.sent("/api/train/start")[0]
        assert sent["gguf_variant"] == "UD-Q4_K_XL" and sent["gpu_ids"] == [0, 1]
        assert sent["learning_rate"] == "0.0002" and sent["start_request_id"] == req["id"]
        with pytest.raises(ValueError, match="no longer waiting"):
            await ctl.start_training(req["id"])  # a double click starts one run
        assert len(fake.sent("/api/train/start")) == 1
    run(go)


def test_no_mcp_tool_can_start_a_waiting_run(rig):
    fake, ctl, mcp = rig

    async def go():
        await mcp.call_tool("start_training", {"model": "m", "dataset": "a/b"})
        assert ctl.studio.request["state"] == "waiting_for_user" and not fake.running
        for args in ({"withdraw_request": True},):
            await mcp.call_tool("stop_training", args)
        assert ctl.studio.request["state"] == "withdrawn" and fake.sent("/api/train/start") == []
    run(go)


def test_nothing_is_unloaded_if_studio_is_already_training(rig):
    fake, ctl, _ = rig

    async def go():
        req = await ctl.request_training(**SPEC)
        fake.running, fake.job = True, "from-the-app"
        with pytest.raises(studio.StudioError, match="already in progress"):
            await ctl.start_training(req["id"])
        assert fake.log == [] and ctl.studio.request["state"] == "failed"
    run(go)


def test_a_refused_start_is_reported_and_acknowledged(rig):
    fake, ctl, _ = rig
    fake.refuse = "Not enough memory"

    async def go():
        req = await ctl.request_training(**SPEC)
        with pytest.raises(studio.StudioError, match="Not enough memory"):
            await ctl.start_training(req["id"])
        assert (await ctl.studio.status())["request"]["message"] == "Not enough memory"
        assert fake.sent(f"/api/train/start-requests/{req['id']}/acknowledge")
        await ctl.request_training(**SPEC)  # and another can be asked for
    run(go)


def test_a_slow_start_is_not_called_a_failure(rig):
    fake, ctl, _ = rig
    fake.slow_start = True

    async def go():
        req = await ctl.request_training(**SPEC)
        assert (await ctl.start_training(req["id"]))["state"] == "started"
        assert await ctl.studio.busy_gpus() == [0, 1]
    run(go)


def test_models_cannot_load_onto_gpus_that_are_training(rig):
    fake, ctl, _ = rig

    async def go():
        req = await ctl.request_training(**SPEC)
        await ctl.start_training(req["id"])
        with pytest.raises(RuntimeError, match="training run is using"):
            await ctl._refuse_if_training(["0"])
        with pytest.raises(RuntimeError, match="training run is using"):
            await ctl._refuse_if_training([])  # every GPU
        await ctl._refuse_if_training(["4070"])
        assert (await ctl.studio.stop())["status"] == "stopped"
        assert fake.sent("/api/train/stop") == [{"save": True, "expected_job_id": "job_1"}]
        await ctl._refuse_if_training(["0"])
    run(go)


def test_status_runs_and_wrong_job(rig):
    fake, ctl, _ = rig

    async def go():
        with pytest.raises(ValueError, match="No training run"):
            await ctl.studio.stop()
        fake.running, fake.job = True, "job_9"
        st = await ctl.studio.status(points=5)
        assert st["percent"] == 25.0 and st["running"]
        assert len(st["loss_curve"]) == 5 and st["loss_curve"][-1][0] == 50
        assert "loss_sparkline" not in (await ctl.studio.runs())["runs"][0]
        assert (await ctl.studio.runs(run_id="job_0"))["loss_curve"] == [[1, 2.0], [3, 1.0]]
        with pytest.raises(studio.StudioError, match="no longer active"):
            await ctl.studio.stop("job_old")
        assert fake.running
    run(go)


@pytest.mark.parametrize("change,message", [
    ({"dataset": ""}, "either dataset"), ({"local_dataset": "x.jsonl"}, "either dataset"),
    ({"model": " "}, "Give a model"), ({"training_type": "GRPO"}, "training_type"),
    ({"dataset_format": "csv"}, "dataset_format"), ({"batch_size": 0}, "batch_size"),
    ({"max_steps": 0}, "max_steps"), ({"learning_rate": 0}, "learning_rate"),
    ({"project_name": "../x"}, "project_name"), ({"gpus": ["7"]}, "No such GPU"),
])
def test_bad_settings_are_refused_before_anyone_is_asked(rig, change, message):
    _, ctl, _ = rig

    async def go():
        with pytest.raises(ValueError, match=message):
            await ctl.request_training(**{**SPEC, **change})
        assert ctl.studio.request is None
    run(go)


def test_export_stays_on_this_pc_and_never_overwrites(rig):
    fake, ctl, _ = rig

    async def go():
        out = await ctl.studio.export("D:\\out\\run", "my-model")
        assert out["started"] and out["folder"].startswith("my-model-")
        sent = fake.sent("/api/export/run")[0]
        assert sent["gguf"] == {"save_directory": out["folder"], "push_to_hub": False,
                                "quantization_method": "Q4_K_M"}
        assert sent["load"]["checkpoint_path"] == "D:\\out\\run"
        await ctl.studio.export("D:\\out\\run", "m", kind="merged")
        assert isinstance(fake.sent("/api/export/run")[1]["merged"], list)
        for name in ("../up", "C:\\Windows", "/etc", ""):
            with pytest.raises(ValueError, match="plain folder name"):
                await ctl.studio.export("D:\\out\\run", name)
        with pytest.raises(ValueError, match="list_checkpoints"):
            await ctl.studio.export("C:\\secret", "x")
        fake.running = True
        with pytest.raises(ValueError, match="in progress"):
            await ctl.studio.export("D:\\out\\run", "x")
    run(go)


def test_finding_studio(rig, monkeypatch):
    fake, ctl, _ = rig
    client = ctl.studio.client

    async def go():
        assert await client.base_url() == "http://127.0.0.1:8890"
        ctl.mgr._instances["main"].port = 8890  # that is one of our own `unsloth run` models
        with pytest.raises(studio.StudioError, match="not running"):
            await client.base_url()
        client.cfg.url = "http://example.com:8888"
        with pytest.raises(studio.StudioError, match="must be on this PC"):
            await client.base_url()
        client.cfg.url = "http://localhost:8890/"
        assert (await client.call("GET", "/api/train/runs"))["total"] == 1
        client.cfg.api_key = "wrong"
        with pytest.raises(studio.StudioError, match="Full access"):
            await client.call("GET", "/api/train/runs")
        client.cfg.api_key = ""
        with pytest.raises(studio.StudioError, match="not connected"):
            await client.call("GET", "/api/train/runs")
    run(go)


def test_key_comes_from_config_or_environment_and_is_not_printed(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "studio_key_path", lambda: tmp_path / "studio_key.json")
    p = tmp_path / "c.toml"
    p.write_text('[studio]\napi_key = "sk-unsloth-file"\n')
    monkeypatch.delenv("UNSLOTH_STUDIO_API_KEY", raising=False)
    cfg = load_config(p)
    assert cfg.studio.api_key == "sk-unsloth-file" and "sk-unsloth-file" not in repr(cfg)
    monkeypatch.setenv("UNSLOTH_STUDIO_API_KEY", "sk-unsloth-env")
    assert load_config(p).studio.api_key == "sk-unsloth-env"


def test_the_panel_routes(rig):
    fake, ctl, mcp = rig
    base = "http://127.0.0.1:8765"

    async def go():
        app = mcp.streamable_http_app()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=base) as c:
            req = await ctl.request_training(**SPEC)
            page = (await c.get("/api/training")).json()
            assert page["request"]["id"] == req["id"] and page["runs"][0]["id"] == "job_0"
            assert KEY not in json.dumps(page)
            body = {"action": "start", "request_id": req["id"]}
            r = await c.post("/api/training", json=body, headers={"Origin": "https://evil.example"})
            assert r.status_code == 403 and not fake.running
            r = await c.post("/api/training", json=body, headers={"Origin": base})
            assert r.status_code == 200 and fake.running
            r = await c.post("/api/training", json={"action": "stop", "job_id": "job_1"})
            assert r.json()["status"] == "stopped"
            assert (await c.post("/api/training", json={"action": "x"})).status_code == 400
    run(go)


def test_connecting_from_the_panel(rig, monkeypatch, tmp_path):
    fake, ctl, mcp = rig
    client = ctl.studio.client
    client.cfg.api_key = ""
    port, fake.port = fake.port, 1  # Studio is closed

    async def go():
        app = mcp.streamable_http_app()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://127.0.0.1:8765") as c:
            async def stage():
                return (await c.get("/api/training")).json()["stage"]

            async def post(**body):
                return await c.post("/api/training", json=body)

            assert await stage() == "no_studio"
            fake.port = port
            assert await stage() == "no_key"
            assert "sk-unsloth-" in (await post(action="connect", key="hello")).json()["error"]
            r = await post(action="connect", key="sk-unsloth-wrong")
            assert r.status_code == 400 and "Full access" in r.json()["error"]
            assert client.cfg.api_key == "" and not config.studio_key_path().exists()
            assert (await post(action="connect", key=f" {KEY}\n")).status_code == 200
            assert await stage() == "ready"
            r = await c.get("/api/training")
            assert r.json()["saved_key"] and KEY not in r.text
            toml = tmp_path / "c.toml"  # kept for the next start, ahead of config.toml
            toml.write_text('[studio]\napi_key = "sk-unsloth-file"\n')
            assert load_config(toml).studio.api_key == KEY
            client.cfg.api_key = "sk-unsloth-revoked"
            assert await stage() == "key_refused"
            await post(action="disconnect")
            assert await stage() == "no_key" and not config.studio_key_path().exists()
    run(go)


def test_a_run_made_in_the_panel_waits_for_start_too(rig):
    fake, ctl, mcp = rig

    async def go():
        app = mcp.streamable_http_app()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://127.0.0.1:8765") as c:
            options = (await c.get("/api/training?options=1")).json()
            assert options["local"] == [] and options["trained"][0]["name"] == "run"
            body = {"action": "request", "model": "unsloth/Qwen3.5-0.8B",
                    "dataset": "unsloth/alpaca-cleaned", "max_steps": 60,
                    "by": "app", "output_dir": "C:\\Windows"}  # only known fields get through
            r = (await c.post("/api/training", json=body)).json()
            assert r["state"] == "waiting_for_user" and r["by"] == "user"
            assert "output_dir" not in r["run"] and r["run"]["max_steps"] == 60
            assert not fake.running and fake.log == []
            r = await c.post("/api/training", json={"action": "start", "request_id": r["id"]})
            assert r.status_code == 200 and fake.running
            fake.running = False
            r = await c.post("/api/training", json={
                "action": "export", "checkpoint": "D:\\out\\run", "name": "run"})
            assert r.json()["started"]
    run(go)


def test_the_tool_and_the_panel_share_their_defaults(rig):
    _, _, mcp = rig

    async def go():
        tool = next(t for t in await mcp.list_tools() if t.name == "start_training")
        props = tool.input_schema["properties"]
        assert {k: props[k].get("default") for k in studio.DEFAULTS} == studio.DEFAULTS
    run(go)
