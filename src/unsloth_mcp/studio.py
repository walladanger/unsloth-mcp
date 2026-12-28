"""Fine-tuning through a running Unsloth Studio: watch, request, stop and export runs.

Training happens inside the Studio app, so this talks to Studio's own HTTP API with an API
key. An MCP client can only *request* a run; the user starts it in the control panel.
"""

from __future__ import annotations

import asyncio
import os
import re
import time
import uuid
from typing import Any
from urllib.parse import quote, urlparse

import httpx

from .config import StudioConfig, save_studio_key

SERVICE = "Unsloth UI Backend"  # what Studio's /api/health calls itself
PORTS = range(8888, 8909)  # the ports Studio's own launcher looks at
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
REQUEST_TTL_S = 24 * 3600
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._-]{0,79}$")
TRAINING_TYPES = ("LoRA/QLoRA", "Full Finetuning", "Continued Pretraining")
FORMATS = ("auto", "alpaca", "chatml", "sharegpt", "conversational", "raw")
EXPORTS = ("gguf", "merged", "lora")
NO_KEY = ("unsloth-mcp is not connected to Unsloth Studio yet. The user can connect it in the "
          "control panel's Fine-tuning card, which shows each step.")
KEY = re.compile(r"^sk-unsloth-[\w-]{4,200}$")
# What a run uses unless told otherwise; the start_training tool and the panel share these.
DEFAULTS: dict[str, Any] = {
    "gguf_variant": "", "dataset": "", "local_dataset": "", "project_name": "",
    "training_type": "LoRA/QLoRA", "dataset_format": "auto", "subset": "", "train_split": "train",
    "max_seq_length": 1024, "num_epochs": 1, "max_steps": None, "learning_rate": 2e-4,
    "batch_size": 1, "gradient_accumulation_steps": 4, "load_in_4bit": True,
    "lora_r": 16, "lora_alpha": 16}
PANEL_FIELDS = {"model", "gguf_variant", "dataset", "local_dataset", "project_name", "max_steps"}


class StudioError(RuntimeError):
    """Studio refused a request, or is not reachable."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class StudioTimeout(StudioError):
    """Studio took the request but has not answered yet."""


def _detail(r: httpx.Response) -> str:
    try:
        data = r.json()
    except ValueError:
        return r.text[:500]
    detail = data.get("detail", data) if isinstance(data, dict) else data
    if isinstance(detail, dict):
        detail = detail.get("message") or detail
    if isinstance(detail, list):  # a field check failed
        detail = "; ".join(f"{'.'.join(str(p) for p in d.get('loc', [])[1:])}: {d.get('msg')}"
                           if isinstance(d, dict) else str(d) for d in detail)
    return str(detail)[:1000]


class StudioClient:
    def __init__(self, cfg: StudioConfig, own_ports=lambda: set(), transport=None):
        self.cfg = cfg
        self._own_ports = own_ports  # `unsloth run` answers like Studio, so skip our own models
        self._transport = transport  # tests
        self._found: str | None = None

    def _http(self, timeout: float) -> httpx.AsyncClient:
        # trust_env=False: a system proxy must never see the key or a localhost call
        return httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=2.0), trust_env=False,
                                 transport=self._transport)

    async def _is_studio(self, base: str) -> bool:
        try:
            async with self._http(3.0) as c:
                r = await c.get(f"{base}/api/health")
            return r.status_code == 200 and r.json().get("service") == SERVICE
        except (httpx.HTTPError, ValueError, AttributeError):
            return False

    async def base_url(self) -> str:
        """The configured address, or the first Studio found on this PC. The key is only ever
        sent to an address that answers as Studio."""
        url = (self.cfg.url or os.environ.get("UNSLOTH_STUDIO_URL", "")).strip().rstrip("/")
        if url:
            u = urlparse(url)
            if u.scheme != "https" and u.hostname not in LOCAL_HOSTS:
                raise StudioError("[studio] url must be on this PC, or use https.")
            if not await self._is_studio(url):
                raise StudioError(f"Unsloth Studio is not answering at {url}. Is it running?")
            return url
        own = self._own_ports()
        if self._found and urlparse(self._found).port not in own \
                and await self._is_studio(self._found):
            return self._found
        # All at once: on Windows each closed port can take two seconds to say so.
        bases = [f"http://127.0.0.1:{p}" for p in PORTS if p not in own]
        hits = await asyncio.gather(*(self._is_studio(b) for b in bases))
        self._found = next((b for b, hit in zip(bases, hits) if hit), None)
        if self._found:
            return self._found
        raise StudioError("Unsloth Studio is not running on this PC (looked at ports 8888 to 8908). "
                          "Open it, or set [studio] url in config.toml.")

    async def call(self, method: str, path: str, *, json: Any = None, params: Any = None,
                   timeout: float = 30.0, key: str | None = None) -> dict[str, Any]:
        key = key or self.cfg.api_key
        if not key:
            raise StudioError(NO_KEY)
        base = await self.base_url()
        try:
            async with self._http(timeout) as c:
                r = await c.request(method, base + path, json=json, params=params,
                                    headers={"Authorization": f"Bearer {key}"})
        except httpx.ReadTimeout as exc:
            raise StudioTimeout("Studio has not answered yet.") from exc
        except httpx.HTTPError as exc:
            raise StudioError(f"Lost the connection to Unsloth Studio: {exc}") from exc
        if r.status_code in (401, 403):
            raise StudioError("Studio refused the key. It needs a token with Full access, from "
                              f"Settings > API & Deploy. ({_detail(r)})", r.status_code)
        if r.status_code >= 300:
            raise StudioError(f"Studio: {_detail(r)}", r.status_code)
        try:
            data = r.json()
        except ValueError as exc:
            raise StudioError("Studio sent an answer that is not JSON.") from exc
        return data if isinstance(data, dict) else {"result": data}


def build_run(*, model: str, dataset: str = "", local_dataset: str = "", gpu_ids: list[int],
              **o: Any) -> dict[str, Any]:
    """Check a requested run and turn it into Studio's training request."""
    if not model.strip():
        raise ValueError("Give a model to train.")
    if bool(dataset.strip()) == bool(local_dataset.strip()):
        raise ValueError("Give either dataset (a Hugging Face id) or local_dataset, not both.")
    if o["training_type"] not in TRAINING_TYPES:
        raise ValueError(f"training_type must be one of: {', '.join(TRAINING_TYPES)}.")
    if o["dataset_format"] not in FORMATS:
        raise ValueError(f"dataset_format must be one of: {', '.join(FORMATS)}.")
    if o["project_name"] and not NAME.match(o["project_name"]):
        raise ValueError("project_name: up to 80 letters, numbers, spaces, dots, dashes.")
    for key, low, high in (("max_seq_length", 128, 1048576), ("num_epochs", 1, 1000),
                           ("batch_size", 1, 1024), ("gradient_accumulation_steps", 1, 1024),
                           ("lora_r", 1, 1024), ("lora_alpha", 1, 4096)):
        if not low <= o[key] <= high:
            raise ValueError(f"{key} must be {low} to {high}.")
    if o["max_steps"] is not None and o["max_steps"] < 1:
        raise ValueError("max_steps must be 1 or more; leave it out to train whole epochs.")
    if not 0 < o["learning_rate"] <= 1:
        raise ValueError("learning_rate must be above 0 and at most 1.")
    body: dict[str, Any] = {
        "model_name": model.strip(), "training_type": o["training_type"],
        "format_type": o["dataset_format"], "train_split": o["train_split"] or "train",
        "learning_rate": f"{o['learning_rate']:g}", "gpu_ids": gpu_ids,
    }
    for key in ("max_seq_length", "num_epochs", "batch_size", "gradient_accumulation_steps",
                "load_in_4bit", "lora_r", "lora_alpha"):
        body[key] = o[key]
    if dataset.strip():
        body["hf_dataset"] = dataset.strip()
    else:
        body["local_datasets"] = [local_dataset.strip()]
    for key, value in (("gguf_variant", o["gguf_variant"]), ("subset", o["subset"]),
                       ("max_steps", o["max_steps"]), ("project_name", o["project_name"])):
        if value:
            body[key] = value
    return body


def summarize(st: dict[str, Any]) -> dict[str, Any]:
    """Studio's training status, flattened, with a percentage."""
    d = st.get("details") or {}
    step, total = d.get("step"), d.get("total_steps")
    out = {"running": bool(st.get("is_training_running")), "phase": st.get("phase"),
           "job_id": st.get("job_id"), "message": st.get("message"), "error": st.get("error"),
           "warnings": st.get("warnings") or []}
    for key in ("epoch", "step", "total_steps", "loss", "learning_rate", "elapsed_seconds",
                "eta_seconds", "output_dir"):
        out[key] = d.get(key)
    out["percent"] = round(100 * step / total, 1) if step is not None and total else None
    return out


def loss_curve(st: dict[str, Any], limit: int) -> list[list[float]]:
    """[step, loss] pairs, thinned evenly to at most `limit`, always keeping the last."""
    h = st.get("metric_history") or {}
    pts = [[s, v] for s, v in zip(h.get("steps") or [], h.get("loss") or [])
           if isinstance(s, (int, float)) and isinstance(v, (int, float)) and v == v]
    if len(pts) <= limit:
        return pts
    stride = (len(pts) - 1) / (limit - 1)
    return [pts[round(i * stride)] for i in range(limit)]


class StudioRuns:
    """Training runs in Studio, plus the one request that waits for the user."""

    def __init__(self, client: StudioClient):
        self.client = client
        self.request: dict[str, Any] | None = None  # the latest, whatever became of it
        self.started: dict[str, Any] | None = None  # the last run started here: its job and GPUs

    # ---- set up ----------------------------------------------------------------------
    async def setup(self) -> dict[str, Any]:
        """How far the connection to Studio is: no_studio, no_key, key_refused or ready."""
        try:
            url = await self.client.base_url()
        except StudioError as exc:
            return {"stage": "no_studio", "url": None, "message": str(exc)}
        if not self.client.cfg.api_key:
            return {"stage": "no_key", "url": url, "message": NO_KEY}
        return {"stage": "ready", "url": url, "message": ""}

    async def connect(self, key: str) -> None:
        """Try a key on Studio and keep it only if Studio accepts it."""
        key = key.strip()
        if not KEY.match(key):
            raise ValueError("That does not look like a Studio token. It starts with sk-unsloth-.")
        await self.client.call("GET", "/api/train/status", key=key)
        save_studio_key(key)
        self.client.cfg.api_key = key

    def disconnect(self) -> None:
        save_studio_key("")
        self.client.cfg.api_key = ""

    # ---- read ------------------------------------------------------------------------
    async def status(self, points: int = 20) -> dict[str, Any]:
        st = await self.client.call("GET", "/api/train/status")
        return {**summarize(st), "loss_curve": loss_curve(st, max(2, min(points, 500))),
                "request": self.request_view()}

    async def runs(self, limit: int = 20, run_id: str | None = None) -> dict[str, Any]:
        if run_id:
            r = await self.client.call("GET", f"/api/train/runs/{quote(run_id, safe='')}")
            m = r.pop("metrics", None) or {}
            curve = loss_curve({"metric_history": {
                "steps": m.get("loss_step_history"), "loss": m.get("loss_history")}}, 50)
            return {**r, "loss_curve": curve}
        r = await self.client.call("GET", "/api/train/runs",
                                   params={"limit": max(1, min(limit, 100)), "offset": 0})
        return {"total": r.get("total"), "runs": [
            {k: v for k, v in run.items() if k != "loss_sparkline"} for run in r.get("runs", [])]}

    async def datasets(self, check: str | None = None, subset: str | None = None,
                       split: str = "train") -> dict[str, Any]:
        if check:
            body = {"dataset_name": check, "train_split": split}
            if subset:
                body["subset"] = subset
            r = await self.client.call("POST", "/api/hub/datasets/check-format", json=body,
                                       timeout=180)
            r["preview_samples"] = (r.get("preview_samples") or [])[:2]
            return r
        local = await self.client.call("GET", "/api/hub/datasets/local")
        cached = await self.client.call("GET", "/api/hub/datasets/cached")
        return {"local": [{k: d.get(k) for k in ("label", "path", "source", "rows")}
                          for d in local.get("datasets", [])],
                "downloaded": [{k: d.get(k) for k in ("repo_id", "size_bytes", "partial")}
                               for d in cached.get("cached", [])],
                "note": "Pass a local dataset's path as local_dataset, or a repo_id (or any "
                        "Hugging Face dataset id) as dataset."}

    # ---- ask, start, stop --------------------------------------------------------------
    def request_view(self) -> dict[str, Any] | None:
        r = self.request
        if r and r["state"] == "waiting_for_user" and time.time() - r["created"] > REQUEST_TTL_S:
            r["state"], r["message"] = "expired", "Nobody started it within a day."
        return r

    async def ask(self, run: dict[str, Any], will_unload: list[str],
                  by: str = "app") -> dict[str, Any]:
        """Keep a run for the user to start. Starts nothing."""
        now = self.request_view()
        if now and now["state"] in ("waiting_for_user", "starting"):
            raise ValueError("Another training request is already waiting for the user. They can "
                             "start or decline it in the control panel, or withdraw it with "
                             "stop_training(withdraw_request=true).")
        if (await self.status())["running"]:
            raise ValueError("A training run is already in progress.")
        plan = await self.preview(run)
        self.request = {
            "id": f"mcp-{uuid.uuid4().hex}", "state": "waiting_for_user", "created": time.time(),
            "message": "Waiting for the user to press Start in the control panel.",
            "by": by, "run": run, "plan": plan, "will_unload": will_unload, "job_id": None,
        }
        return self.request

    async def preview(self, run: dict[str, Any]) -> dict[str, Any]:
        """Studio's own estimate of the GPU layout and memory. Advice only."""
        keys = ("model_name", "gguf_variant", "training_type", "load_in_4bit", "batch_size",
                "max_seq_length", "lora_r", "gpu_ids")
        try:
            p = await self.client.call("POST", "/api/train/parallel/plan", timeout=90,
                                       json={k: run[k] for k in keys if k in run})
        except StudioError as exc:
            return {"note": f"Studio could not estimate this run: {exc}"}
        err = p.get("error")
        return {"layout": p.get("mode"), "gpu_ids": p.get("gpu_ids"), "reason": p.get("reason"),
                "estimate": p.get("estimate"), "warnings": p.get("warnings") or [],
                "error": err.get("message") if isinstance(err, dict) else err}

    def waiting(self, request_id: str) -> dict[str, Any]:
        r = self.request_view()
        if not r or r["id"] != request_id or r["state"] != "waiting_for_user":
            raise ValueError("That training request is no longer waiting. Refresh the page.")
        return r

    def close(self, request_id: str, state: str, message: str) -> dict[str, Any]:
        r = self.waiting(request_id)
        r["state"], r["message"] = state, message
        return r

    async def start(self, request_id: str, free_gpus) -> dict[str, Any]:
        """The user pressed Start: check Studio is idle, free the GPUs, then start the run."""
        r = self.waiting(request_id)
        r["state"], r["message"] = "starting", "Starting."
        try:
            if (await self.status())["running"]:
                raise StudioError("A training run is already in progress in Studio.")
            await free_gpus(r["run"]["gpu_ids"])
            try:
                res = await self.client.call(
                    "POST", "/api/train/start", timeout=180,
                    json={**r["run"], "start_request_id": r["id"]})
            except StudioTimeout:
                # It may well be running: say so rather than invite a second start.
                self.started = {"job_id": None, "gpu_ids": r["run"]["gpu_ids"]}
                r["state"] = "started"
                r["message"] = "Studio is still setting the run up. Watch the training status."
                return r
            if res.get("status") == "error":
                await self._acknowledge(r["id"])
                raise StudioError(res.get("error") or res.get("message") or "Studio refused the run.")
        except BaseException as exc:
            r["state"], r["message"] = "failed", str(exc) or exc.__class__.__name__
            raise
        self.started = {"job_id": res.get("job_id"), "gpu_ids": r["run"]["gpu_ids"]}
        r.update(state="started", job_id=res.get("job_id"),
                 message=res.get("message") or "Training started.")
        return r

    async def _acknowledge(self, request_id: str) -> None:
        try:  # otherwise Studio keeps showing the refused start
            await self.client.call("POST", f"/api/train/start-requests/{request_id}/acknowledge")
        except StudioError:
            pass

    async def stop(self, job_id: str | None = None) -> dict[str, Any]:
        """Stop the run in progress and save it. Naming the job means a newer run is never
        stopped instead."""
        job = job_id or (await self.status())["job_id"]
        if not job:
            raise ValueError("No training run is in progress.")
        return await self.client.call("POST", "/api/train/stop", timeout=120,
                                      json={"save": True, "expected_job_id": job})

    async def busy_gpus(self) -> list[int] | None:
        """GPUs a run started here is using now ([] = all of them), or None."""
        if not self.started:
            return None
        try:
            st = await self.status()
        except StudioError:
            return None  # Studio is closed, so nothing is training
        job = self.started["job_id"]
        if st["running"] and (job is None or st["job_id"] == job):
            return self.started["gpu_ids"]
        if job is not None:
            self.started = None
        return None

    # ---- export ----------------------------------------------------------------------
    async def checkpoints(self) -> dict[str, Any]:
        r = await self.client.call("GET", "/api/models/checkpoints", timeout=60)
        return {"runs": [{"name": m.get("name"), "base_model": m.get("base_model"),
                          "checkpoints": m.get("checkpoints") or []} for m in r.get("models", [])]}

    async def export_status(self) -> dict[str, Any]:
        r = await self.client.call("GET", "/api/export/status")
        return {"active": bool(r.get("is_export_active")), "doing": r.get("active_op_kind"),
                "run": r.get("run")}

    async def export(self, checkpoint: str, name: str, kind: str = "gguf",
                     quantization: str = "Q4_K_M", max_seq_length: int = 2048) -> dict[str, Any]:
        """Export a trained checkpoint to a folder inside Studio's exports. Never uploads."""
        if kind not in EXPORTS:
            raise ValueError(f"kind must be one of: {', '.join(EXPORTS)}.")
        if not NAME.match(name) or ".." in name or name.endswith((".", " ")):
            raise ValueError("name must be a plain folder name (letters, numbers, dots, dashes).")
        known = {c.get("path") for run in (await self.checkpoints())["runs"]
                 for c in run["checkpoints"]}
        if checkpoint not in known:
            raise ValueError("checkpoint must be a path from list_checkpoints.")
        if (await self.export_status())["active"]:
            raise ValueError("Studio is already exporting. Check export_status.")
        if (await self.status())["running"]:
            raise ValueError("A training run is in progress. Export once it has finished.")
        op = f"mcp-{uuid.uuid4().hex}"
        name = f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"  # never writes over an earlier export
        out: dict[str, Any] = {"save_directory": name, "push_to_hub": False}
        if kind == "gguf":
            out["quantization_method"] = quantization
        body = {"op_id": op, "load": {"checkpoint_path": checkpoint,
                                      "max_seq_length": max_seq_length},
                kind: [out] if kind == "merged" else out}
        try:
            run = await self.client.call("POST", "/api/export/run", json=body, timeout=8)
        except StudioTimeout:  # expected: Studio carries on and reports through export_status
            return {"started": True, "export_id": op, "folder": name, "note": "Poll export_status."}
        return {"started": True, "export_id": op, "folder": name, "run": run}

    async def cancel_export(self, export_id: str) -> dict[str, Any]:
        return await self.client.call("POST", "/api/export/cancel",
                                      json={"expected_op_id": export_id})
