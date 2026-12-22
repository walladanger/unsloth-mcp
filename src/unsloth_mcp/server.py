"""MCP server (plus a browser control panel) to run and query local Unsloth engines."""

from __future__ import annotations

import functools
import json
import socket
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import anyio
import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from . import diagnostics as diag
from . import fit as fitmod
from .config import Config
from .coding import coding_system
from .models import resolve_model, scan_model_dirs
from .presets import choose_preset, fits, free_memory
from .supervisor import EngineSupervisor, LoadOptions, list_gpus, resolve_gpus

INSTRUCTIONS = """\
Controls local Unsloth (llama.cpp) inference engines. Up to a configured number of models
can be loaded at once; each is a named "instance" (default "main") with its own API port.
Call server_status first. load_model (re)starts an instance with a model and a preset
("auto" picks "full" or "lean" from free VRAM/RAM). Loading a large model can take minutes,
so poll server_status until its state is "ready". chat and complete send a request to an
instance. Apps that need a normal OpenAI- or Anthropic-style endpoint should use
connection_info instead of chat.
"""


def user_errors(fn):
    """Show our own error messages to the client (the SDK hides unexpected exceptions)."""

    @functools.wraps(fn)
    async def wrapper(*args, **kwargs):
        try:
            with diag.span("mcp." + fn.__name__, quiet=fn.__name__ in {"server_status", "get_diagnostics"}):
                return await fn(*args, **kwargs)
        except (RuntimeError, ValueError, TimeoutError, OSError, httpx.HTTPError) as exc:
            raise ToolError(str(exc) or exc.__class__.__name__) from exc

    return wrapper


class EngineManager:
    """Named engine instances, each on its own port."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._instances: dict[str, EngineSupervisor] = {}
        self._lock = threading.RLock()

    def get(self, name: str) -> EngineSupervisor:
        sup = self._instances.get(name)
        if sup is None or not sup.active:
            loaded = [n for n, s in self._instances.items() if s.active]
            raise ValueError(f"No model is loaded as '{name}'. Loaded: {loaded or 'none'}.")
        return sup

    def find(self, name: str) -> EngineSupervisor | None:
        return self._instances.get(name)

    def all(self) -> list[EngineSupervisor]:
        return list(self._instances.values())

    def acquire(self, name: str) -> EngineSupervisor:
        """Return the supervisor for `name`, creating it on a free port if needed."""
        with self._lock:
            sup = self._instances.get(name)
            if sup is not None and sup.active:
                return sup
            active = [s for s in self._instances.values() if s.active]
            if len(active) >= self.cfg.mcp.max_models:
                names = ", ".join(s.name for s in active)
                raise RuntimeError(
                    f"{len(active)} models are already loaded ({names}); the limit is "
                    f"{self.cfg.mcp.max_models}. Unload one first, or reuse its instance name."
                )
            for n in [n for n, s in self._instances.items() if not s.active]:
                del self._instances[n]  # free idle names so their ports can be reused
            used = {s.port for s in self._instances.values()}
            host = self.cfg.engine.host
            for port in range(self.cfg.engine.port, min(65536, self.cfg.engine.port + 100)):
                if port in used:
                    continue
                try:
                    with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET) as probe:
                        probe.bind((host, port))
                    break
                except OSError:
                    continue
            else:
                raise RuntimeError("No free engine port in the configured range.")
            sup = EngineSupervisor(self.cfg, name=name, port=port)
            self._instances[name] = sup
            return sup

    def gpu_conflicts(self, name: str, gpu_indices: list[int]) -> list[str]:
        out = []
        for s in self._instances.values():
            if s.name == name or not s.active:
                continue
            if not gpu_indices or not s.gpu_indices or set(gpu_indices) & set(s.gpu_indices):
                out.append(s.name)
        return out

    def stop_all(self) -> None:
        for s in self.all():
            s.stop()


LAST_PROFILE = Path.home() / ".unsloth-mcp" / "per_gpu_last.json"


def save_last_profile(assignments: list[dict]) -> None:
    """Remember the last per-GPU setup that loaded, for the tray's one-click reload."""
    try:
        LAST_PROFILE.parent.mkdir(parents=True, exist_ok=True)
        LAST_PROFILE.write_text(json.dumps(assignments, indent=2), encoding="utf-8")
    except OSError as exc:
        diag.event("profile.save_failed", error=exc)


def load_last_profile() -> list[dict] | None:
    try:
        data = json.loads(LAST_PROFILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, list) and 2 <= len(data) <= 3 else None


class Controller:
    """The operations shared by the MCP tools and the control panel."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.mgr = EngineManager(cfg)
        self._mutation = anyio.Lock()

    def default_opts(self, model: str) -> LoadOptions:
        d = self.cfg.defaults
        return LoadOptions(
            model=model, context_length=d.context_length, cache_type_k=d.cache_type_k,
            cache_type_v=d.cache_type_v, parallel=d.parallel, mtp=d.mtp,
            offload_engram=d.offload_engram, flash_attn=d.flash_attn, gpus=list(d.gpus),
            n_cpu_moe=d.n_cpu_moe, tensor_split=d.tensor_split,
        )

    # ---- read ----------------------------------------------------------------------
    async def status(self) -> dict[str, Any]:
        instances = [await anyio.to_thread.run_sync(s.status) for s in self.mgr.all()]
        mem = await anyio.to_thread.run_sync(free_memory, list(self.cfg.defaults.gpus))
        return {
            "max_models": self.cfg.mcp.max_models,
            "instances": instances,
            "gpus": await anyio.to_thread.run_sync(list_gpus),
            "free_vram_gb": mem["free_vram_gb"],
            "free_ram_gb": mem["free_ram_gb"],
        }

    async def presets(self, gpus: list[str] | None = None) -> dict[str, Any]:
        wanted = list(self.cfg.defaults.gpus) if gpus is None else gpus
        mem = await anyio.to_thread.run_sync(free_memory, wanted)
        picked, reason = choose_preset(self.cfg, mem["free_vram_gb"], mem["free_ram_gb"])
        out = []
        for p in self.cfg.presets.values():
            ok, why = fits(p, mem["free_vram_gb"], mem["free_ram_gb"])
            out.append({"name": p.name, "description": p.description,
                        "min_free_vram_gb": p.min_free_vram_gb,
                        "min_free_ram_gb": p.min_free_ram_gb,
                        "settings": p.settings, "fits_now": ok, "why": why})
        return {"default": self.cfg.defaults.preset, "auto_would_pick": picked.name if picked else None,
                "auto_reason": reason, "memory": mem, "presets": out,
                "note": "Free memory counts the chosen GPUs only. A model that is already "
                        "loaded in the same instance is unloaded before 'auto' measures."}

    async def fit(self, gpus: list[str] | None = None, model: str | None = None) -> dict[str, Any]:
        """Grade every local model for the chosen cards; with `model`, also pick its cards."""
        cards = await anyio.to_thread.run_sync(list_gpus) or []
        ram = (await anyio.to_thread.run_sync(free_memory, []))["free_ram_gb"]
        chosen_idx = resolve_gpus(list(gpus or []), cards) if gpus else []
        chosen = [g for g in cards if g["index"] in chosen_idx]
        models = (await self.models())["models"]
        out: dict[str, Any] = {
            "gpus": [{**g, "slow": fitmod.is_slow(g), "budget_gb": round(fitmod.budget_gib(g), 1)}
                     for g in cards],
            "chosen": chosen_idx,
            "free_ram_gb": ram,
            "rule": "Unsloth Studio's estimate: file size + 15% + 1 GB for context, 3% of each "
                    "card kept free; +0.5 GB per extra card in a split.",
        }
        if chosen:
            out["grade"] = fitmod.grade_models(models, chosen, ram)
        if model:
            m = next((x for x in models if model in (x["path"], x["name"])), None)
            if m is None:
                raise ValueError(f"'{model}' is not one of the local models.")
            out["pick"] = {"model": m["path"],
                           **fitmod.pick_cards(int(m["size_gb"] * 1e9), cards, ram)}
        return out

    async def models(self) -> dict[str, Any]:
        models = await anyio.to_thread.run_sync(scan_model_dirs, self.cfg.model_dirs)
        return {"folders": self.cfg.model_dirs, "default_model": self.cfg.defaults.model,
                "models": [m.as_dict() for m in models]}

    async def connection_info(self) -> dict[str, Any]:
        out = []
        for s in self.mgr.all():
            if not s.active:
                continue
            st = await anyio.to_thread.run_sync(s.status)
            out.append({
                "instance": s.name,
                "state": st["state"],
                "openai_base_url": f"{s.base_url}/v1",
                "anthropic_base_url": s.base_url,
                "model_id": (st["served_models"] or [None])[0],
                "api_key_known": bool(s.api_key),
            })
        return {"models": out,
                "note": "Use the engine's API key (sk-unsloth-...) as the Bearer token / API key."}

    def logs(self, instance: str, lines: int) -> dict[str, Any]:
        sup = self.mgr.find(instance)
        if sup is None:
            return {"instance": instance, "lines": [], "note": "No such instance."}
        return {"instance": instance, "log_file": sup.log_path,
                "lines": sup.logs(max(1, min(lines, 2000)))}

    # ---- change --------------------------------------------------------------------
    async def load(self, **kwargs: Any) -> dict[str, Any]:
        async with self._mutation:
            return await self._load(**kwargs)

    async def triple(self, assignments: list[dict], preview: bool = True) -> dict:
        """One local GGUF per GPU: two rows (one model on each 3090) or three (plus the 4070)."""
        async with self._mutation:
            n = len(assignments) if isinstance(assignments, list) else 0
            if not 2 <= n <= 3:
                raise ValueError("Select two or three devices, one model each.")
            if self.cfg.mcp.max_models < n:
                raise ValueError(f"Set [mcp] max_models = {n} and restart the controller.")
            if any(s.active for s in self.mgr.all()):
                raise ValueError("An instance is active. Drain it before applying this profile.")
            devices = {g["uuid"]: g for g in (await anyio.to_thread.run_sync(list_gpus) or [])}
            models = {m["path"]: m for m in (await self.models())["models"]}
            single = "single" if "single" in self.cfg.presets else ""
            plan = []
            for slot, row in zip("abc", assignments):
                if not isinstance(row, dict) or set(row) != {"uuid", "model", "context"}:
                    raise ValueError("Each assignment requires uuid, model and context.")
                gpu = devices.pop(row["uuid"], None)
                model = models.get(row["model"])
                if not gpu or not model:
                    raise ValueError("Missing or repeated GPU, or model outside local inventory.")
                ctx = row["context"]
                if type(ctx) is not int or not 512 <= ctx <= 1048576:
                    raise ValueError("Context must be 512 to 1048576 tokens.")
                free = gpu["total_mib"] - gpu["used_mib"]
                reserve = 2560 if "4070" in gpu["name"] else 2048
                if model["size_gb"] * 1e9 > (free - reserve) * 1048576:
                    raise ValueError(f"GPU {slot.upper()} lacks weight headroom.")
                # the "single" preset supplies the KV cache type; these stay fixed per card
                plan.append(dict(instance=f"gpu-{slot}", model=row["model"], gpus=[gpu["uuid"]],
                                 context_length=ctx, parallel=1, mtp=False, offload_engram=False,
                                 n_cpu_moe=0, tensor_split="", preset=single))
            if preview:
                return {"plan": plan, "note": "Weight screen only. KV and runtime buffers vary."}
            started = []
            try:
                for item in plan:
                    started.append(item["instance"])
                    result = await self._load(**item, wait_seconds=240)
                    if result["status"]["state"] != "ready":
                        raise RuntimeError(f"{item['instance']} failed readiness. Check logs.")
                save_last_profile(assignments)
                return await self.connection_info()
            except BaseException:
                diag.event("profile.rollback", count=len(started))
                with anyio.CancelScope(shield=True):
                    for name in reversed(started):
                        worker = self.mgr.find(name)
                        if worker and worker.active:
                            await anyio.to_thread.run_sync(worker.stop)
                raise

    async def _load(self, *, model: str | None = None, instance: str = "main",
                   preset: str | None = None, wait_seconds: int = 60,
                   **overrides: Any) -> dict[str, Any]:
        cfg = self.cfg
        spec = await anyio.to_thread.run_sync(resolve_model, model or cfg.defaults.model,
                                              cfg.model_dirs)
        opts = self.default_opts(spec)
        if overrides.get("gpus") is not None:
            opts.gpus = list(overrides["gpus"])

        sup = self.mgr.acquire(instance)
        # Unload first, so its memory counts as free when choosing a preset.
        if sup.active:
            await anyio.to_thread.run_sync(sup.stop)
            await anyio.sleep(2)  # give the driver a moment to release VRAM

        preset_name = cfg.defaults.preset if preset is None else preset
        result: dict[str, Any] = {"instance": instance}
        if preset_name == "auto":
            mem = await anyio.to_thread.run_sync(free_memory, opts.gpus)
            chosen, reason = choose_preset(cfg, mem["free_vram_gb"], mem["free_ram_gb"])
            result["preset_reason"] = reason
        elif preset_name:
            chosen = cfg.presets.get(preset_name)
            if chosen is None:
                raise ValueError(f"Unknown preset '{preset_name}'. "
                                 f"Presets: {', '.join(cfg.presets)}, or 'auto'.")
        else:
            chosen = None
        if chosen is not None:
            for k, v in chosen.settings.items():
                setattr(opts, k, list(v) if isinstance(v, list) else v)
            result["preset"] = chosen.name

        for key, val in overrides.items():  # explicit arguments win over the preset
            if val is not None and key != "gpus":
                setattr(opts, key, val)

        with diag.span("engine.spawn"):
            cmd = await anyio.to_thread.run_sync(sup.start, opts)
            diag.event("engine.started", port=sup.port, context=opts.context_length,
                       gpu_count=len(sup.gpu_indices))
        result["command"] = cmd
        if shared := self.mgr.gpu_conflicts(instance, sup.gpu_indices):
            result["warning"] = (f"This model shares GPUs with {shared}. Both may not fit; "
                                 "give each model its own GPU with the gpus option.")
        if wait_seconds > 0:
            try:
                await anyio.to_thread.run_sync(sup.wait_ready, float(wait_seconds))
            except TimeoutError:
                diag.event("engine.wait_timeout", port=sup.port)
                pass  # still loading; reported below
            except RuntimeError as exc:
                diag.event("engine.failed", error=exc, port=sup.port)
                result["error"] = str(exc)
        result["status"] = await anyio.to_thread.run_sync(sup.status)
        diag.event("engine." + result["status"]["state"], port=sup.port)
        return result

    async def unload(self, instance: str | None = None) -> dict[str, Any]:
        async with self._mutation:
            return await self._unload(instance)

    async def _unload(self, instance: str | None) -> dict[str, Any]:
        targets = [self.mgr.get(instance)] if instance else [s for s in self.mgr.all() if s.active]
        stopped = []
        for s in targets:
            if await anyio.to_thread.run_sync(s.stop):
                stopped.append(s.name)
        return {"stopped": stopped}

    async def post(self, instance: str, path: str, body: dict[str, Any]) -> dict[str, Any]:
        sup = self.mgr.get(instance)
        async with httpx.AsyncClient(timeout=httpx.Timeout(3600.0, connect=10.0)) as client:
            r = await client.post(f"{sup.base_url}{path}", json=body, headers=sup.headers())
        if r.status_code >= 400:
            raise RuntimeError(f"Engine returned {r.status_code}: {r.text[:2000]}")
        return r.json()


def _sampling(body: dict[str, Any], **kw: Any) -> dict[str, Any]:
    for k, v in kw.items():
        if v is not None:
            body[k] = v
    return body


def build_server(cfg: Config) -> tuple[MCPServer, Controller]:
    ctl = Controller(cfg)

    @asynccontextmanager
    async def lifespan(_server: MCPServer):
        diag.event("lifespan.start")
        if cfg.mcp.autoload_on_start:
            await ctl.load(wait_seconds=0)
        try:
            diag.event("lifespan.ready")
            yield {}
        finally:
            with diag.span("shutdown.workers"):
                await anyio.to_thread.run_sync(ctl.mgr.stop_all)

    mcp = MCPServer(name="unsloth", instructions=INSTRUCTIONS, lifespan=lifespan)

    @mcp.tool()
    @user_errors
    async def three_gpu_profile(assignments: list[dict[str, Any]], preview: bool = True) -> dict:
        """One model per GPU. Plan or apply two rows (one model on each 3090) or three (plus
        the 4070), each with uuid, model (local path) and context (tokens). Preview first."""
        return await ctl.triple(assignments, preview)

    @mcp.tool()
    @user_errors
    async def check_fit(gpus: list[str] | None = None, model: str | None = None) -> dict[str, Any]:
        """Which local models fit on which GPUs. Give `gpus` (numbers or names) to grade every
        local model for those cards (fits, tight, partial = spills to RAM, oom); give `model`
        to get the cards it should go on (the fewest fast cards that hold it). Cards on a slow
        PCIe slot (x4 or narrower) are flagged and never picked alongside faster ones."""
        return await ctl.fit(gpus, model)

    @mcp.tool()
    @user_errors
    async def get_diagnostics(limit: int = 100) -> dict[str, Any]:
        """Read bounded, metadata-only events from this controller run."""
        return diag.snapshot(limit)

    @mcp.tool()
    @user_errors
    async def server_status() -> dict[str, Any]:
        """Each loaded model (instance): state, settings, port, GPUs, load time; plus GPU
        memory and free VRAM/RAM."""
        return await ctl.status()

    @mcp.tool()
    @user_errors
    async def list_presets(gpus: list[str] | None = None) -> dict[str, Any]:
        """Show the load presets (e.g. "full" and "lean"), whether each fits in the memory
        that is free right now, and which one "auto" would pick."""
        return await ctl.presets(gpus)

    @mcp.tool()
    @user_errors
    async def list_local_models() -> dict[str, Any]:
        """List GGUF model files found in the configured model folders."""
        return await ctl.models()

    @mcp.tool()
    @user_errors
    async def load_model(
        model: str | None = None,
        instance: str = "main",
        preset: str | None = None,
        context_length: int | None = None,
        gpus: list[str] | None = None,
        cache_type_k: str | None = None,
        cache_type_v: str | None = None,
        n_cpu_moe: int | None = None,
        tensor_split: str | None = None,
        parallel: int | None = None,
        mtp: bool | None = None,
        offload_engram: bool | None = None,
        extra_args: list[str] | None = None,
        wait_seconds: int = 60,
    ) -> dict[str, Any]:
        """Load a model into a named instance, replacing what that instance had loaded.

        model: a name from list_local_models, a path to a .gguf file, or a Hugging Face
          spec such as "unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL". Omit for the configured default.
        instance: a name for this loaded model ("main" by default). Use a second name,
          e.g. "small", to load another model alongside it; each gets its own API port.
        preset: "auto" (pick from free VRAM/RAM), a preset name such as "full" or "lean"
          (see list_presets), or "" for none. Omit for the configured default.
        The remaining settings override the preset when given:
        context_length: total context in tokens, e.g. 524288 for 512K.
        gpus: GPUs to use, by name fragment or nvidia-smi number, e.g. ["3090"] or ["1"].
        cache_type_k / cache_type_v: KV cache type f16, q8_0 or q4_0.
        n_cpu_moe: number of MoE layers whose experts stay in system RAM.
        tensor_split: how to split layers across the chosen GPUs, e.g. "1,1".
        parallel: requests served at once; each gets context_length / parallel.
        mtp: multi-token-prediction draft decoding (faster on Qwen4).
        offload_engram: keep Qwen4's engram embeddings in system RAM to save VRAM.
        extra_args: more llama-server flags, passed through as given.
        wait_seconds: how long to wait for the model to be ready before returning.
          The load continues in the background after that; poll server_status.
        """
        return await ctl.load(
            model=model, instance=instance, preset=preset, wait_seconds=wait_seconds,
            context_length=context_length, gpus=gpus, cache_type_k=cache_type_k,
            cache_type_v=cache_type_v, n_cpu_moe=n_cpu_moe, tensor_split=tensor_split,
            parallel=parallel, mtp=mtp, offload_engram=offload_engram, extra_args=extra_args,
        )

    @mcp.tool()
    @user_errors
    async def unload_model(instance: str | None = None) -> dict[str, Any]:
        """Stop one instance (by name), or every loaded model if no name is given."""
        return await ctl.unload(instance)

    @mcp.tool()
    @user_errors
    async def chat(
        prompt: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        system: str | None = None,
        instance: str = "main",
        max_tokens: int = 4096,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        enable_thinking: bool | None = None,
        coding_role: str | None = None,
    ) -> dict[str, Any]:
        """Send a chat request to a loaded model and return its reply.

        Give either prompt (one user message) or messages (OpenAI-style list of
        {"role", "content"}). enable_thinking turns Qwen's reasoning mode on or off.
        Leave sampling settings empty to use the model's recommended ones.
        Optional coding_role: gui, engine or packaging. Supply a focused prompt only.
        Returns a proposed patch or BLOCKED. The caller reviews, applies and tests it.
        """
        if not prompt and not messages:
            raise ValueError("Give prompt or messages.")
        msgs: list[dict[str, Any]] = []
        if coding_role is not None:
            if messages is not None or system is not None:
                raise ValueError("Use coding_role with prompt only.")
            system = coding_system(coding_role)
        if system:
            msgs.append({"role": "system", "content": system})
        msgs += messages or []
        if prompt:
            msgs.append({"role": "user", "content": prompt})
        body = _sampling({"messages": msgs, "max_tokens": max_tokens, "stream": False},
                         temperature=temperature, top_p=top_p, top_k=top_k)
        if enable_thinking is not None:
            body["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
        t0 = time.time()
        data = await ctl.post(instance, "/v1/chat/completions", body)
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message", {})
        return {
            "content": msg.get("content"),
            "reasoning": msg.get("reasoning_content"),
            "finish_reason": choice.get("finish_reason"),
            "usage": data.get("usage"),
            "model": data.get("model"),
            "seconds": round(time.time() - t0, 2),
        }

    @mcp.tool()
    @user_errors
    async def complete(
        prompt: str,
        instance: str = "main",
        max_tokens: int = 1024,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        stop: list[str] | None = None,
    ) -> dict[str, Any]:
        """Raw text completion (no chat template) from a loaded model."""
        body = _sampling({"prompt": prompt, "max_tokens": max_tokens, "stream": False},
                         temperature=temperature, top_p=top_p, top_k=top_k, stop=stop)
        data = await ctl.post(instance, "/v1/completions", body)
        choice = (data.get("choices") or [{}])[0]
        return {"text": choice.get("text"), "finish_reason": choice.get("finish_reason"),
                "usage": data.get("usage")}

    @mcp.tool()
    @user_errors
    async def get_logs(instance: str = "main", lines: int = 100) -> dict[str, Any]:
        """Return an instance's most recent engine output (useful when a load fails)."""
        return ctl.logs(instance, lines)

    @mcp.tool()
    @user_errors
    async def connection_info() -> dict[str, Any]:
        """How other apps reach each loaded model directly over the OpenAI or Anthropic API."""
        return await ctl.connection_info()

    from .panel import add_panel_routes  # noqa: E402  (avoids an import cycle)

    add_panel_routes(mcp, ctl)
    return mcp, ctl


__all__ = ["build_server", "Controller", "EngineManager"]
