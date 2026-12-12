"""MCP server: tools that let other apps run and query a local Unsloth engine."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Any

import anyio
import httpx
from mcp.server.mcpserver import MCPServer

from .config import Config
from .models import resolve_model, scan_model_dirs
from .supervisor import EngineSupervisor, LoadOptions, gpu_memory

INSTRUCTIONS = """\
Controls a local Unsloth (llama.cpp) inference engine that serves one model at a time.
Call server_status first. load_model restarts the engine with a model and context size;
loading a large model can take minutes, so poll server_status until state is "ready".
chat and complete send a request to the loaded model. Apps that need a normal
OpenAI- or Anthropic-style endpoint should use connection_info instead of chat.
"""


def build_server(cfg: Config) -> tuple[MCPServer, EngineSupervisor]:
    sup = EngineSupervisor(cfg)

    @asynccontextmanager
    async def lifespan(_server: MCPServer):
        if cfg.mcp.autoload_on_start:
            d = cfg.defaults
            opts = LoadOptions(
                model=resolve_model(d.model, cfg.model_dirs), context_length=d.context_length,
                cache_type_k=d.cache_type_k, cache_type_v=d.cache_type_v, parallel=d.parallel,
                mtp=d.mtp, offload_engram=d.offload_engram, flash_attn=d.flash_attn,
            )
            await anyio.to_thread.run_sync(sup.start, opts)
        try:
            yield {}
        finally:
            await anyio.to_thread.run_sync(sup.stop)

    mcp = MCPServer(name="unsloth", instructions=INSTRUCTIONS, lifespan=lifespan)

    @mcp.tool()
    async def server_status() -> dict[str, Any]:
        """Report whether a model is loaded and ready, which one, its settings, and GPU memory."""
        status = await anyio.to_thread.run_sync(sup.status)
        status["gpus"] = await anyio.to_thread.run_sync(gpu_memory)
        return status

    @mcp.tool()
    async def list_local_models() -> dict[str, Any]:
        """List GGUF model files found in the configured model folders."""
        models = await anyio.to_thread.run_sync(scan_model_dirs, cfg.model_dirs)
        return {"folders": cfg.model_dirs, "default_model": cfg.defaults.model,
                "models": [m.as_dict() for m in models]}

    @mcp.tool()
    async def load_model(
        model: str | None = None,
        context_length: int | None = None,
        cache_type_k: str | None = None,
        cache_type_v: str | None = None,
        parallel: int | None = None,
        mtp: bool | None = None,
        offload_engram: bool | None = None,
        extra_args: list[str] | None = None,
        wait_seconds: int = 60,
    ) -> dict[str, Any]:
        """Load a model, replacing whatever is loaded now (the engine restarts).

        model: a name from list_local_models, a path to a .gguf file, or a Hugging Face
          spec such as "unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL". Omit for the configured default.
        context_length: total context in tokens, e.g. 524288 for 512K. Shared by all slots.
        cache_type_k / cache_type_v: KV cache type: f16, q8_0 or q4_0 ("" for f16).
          Quantized cache cuts KV memory at long context.
        parallel: number of requests served at once; each gets context_length / parallel.
        mtp: multi-token-prediction draft decoding (faster on Qwen4).
        offload_engram: keep Qwen4's engram embeddings in system RAM to save VRAM.
        extra_args: more llama-server flags, passed through as given.
        wait_seconds: how long to wait for the model to be ready before returning.
          The load continues in the background after that; poll server_status.
        """
        d = cfg.defaults
        spec = await anyio.to_thread.run_sync(resolve_model, model or d.model, cfg.model_dirs)
        opts = LoadOptions(
            model=spec,
            context_length=context_length or d.context_length,
            cache_type_k=d.cache_type_k if cache_type_k is None else cache_type_k,
            cache_type_v=d.cache_type_v if cache_type_v is None else cache_type_v,
            parallel=parallel or d.parallel,
            mtp=d.mtp if mtp is None else mtp,
            offload_engram=d.offload_engram if offload_engram is None else offload_engram,
            flash_attn=d.flash_attn,
            extra_args=extra_args or [],
        )
        cmd = await anyio.to_thread.run_sync(sup.start, opts)
        result: dict[str, Any] = {"command": cmd}
        if wait_seconds > 0:
            try:
                await anyio.to_thread.run_sync(sup.wait_ready, float(wait_seconds))
            except TimeoutError:
                pass  # still loading; reported below
            except RuntimeError as exc:
                result["error"] = str(exc)
        result["status"] = await anyio.to_thread.run_sync(sup.status)
        return result

    @mcp.tool()
    async def unload_model() -> dict[str, Any]:
        """Stop the engine and free GPU and system memory."""
        stopped = await anyio.to_thread.run_sync(sup.stop)
        return {"stopped": stopped, "status": await anyio.to_thread.run_sync(sup.status)}

    async def _post(path: str, body: dict[str, Any]) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=httpx.Timeout(3600.0, connect=10.0)) as client:
            r = await client.post(f"{cfg.engine_base_url}{path}", json=body, headers=sup.headers())
        if r.status_code >= 400:
            raise RuntimeError(f"Engine returned {r.status_code}: {r.text[:2000]}")
        return r.json()

    def _sampling(body: dict[str, Any], **kw: Any) -> dict[str, Any]:
        for k, v in kw.items():
            if v is not None:
                body[k] = v
        return body

    @mcp.tool()
    async def chat(
        prompt: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        system: str | None = None,
        max_tokens: int = 4096,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        enable_thinking: bool | None = None,
    ) -> dict[str, Any]:
        """Send a chat request to the loaded model and return its reply.

        Give either prompt (one user message) or messages (OpenAI-style list of
        {"role", "content"}). enable_thinking turns Qwen's reasoning mode on or off.
        Leave sampling settings empty to use the model's recommended ones.
        """
        if not prompt and not messages:
            raise ValueError("Give prompt or messages.")
        msgs: list[dict[str, Any]] = []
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
        data = await _post("/v1/chat/completions", body)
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
    async def complete(
        prompt: str,
        max_tokens: int = 1024,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        stop: list[str] | None = None,
    ) -> dict[str, Any]:
        """Raw text completion (no chat template) from the loaded model."""
        body = _sampling({"prompt": prompt, "max_tokens": max_tokens, "stream": False},
                         temperature=temperature, top_p=top_p, top_k=top_k, stop=stop)
        data = await _post("/v1/completions", body)
        choice = (data.get("choices") or [{}])[0]
        return {"text": choice.get("text"), "finish_reason": choice.get("finish_reason"),
                "usage": data.get("usage")}

    @mcp.tool()
    async def get_logs(lines: int = 100) -> dict[str, Any]:
        """Return the engine's most recent output lines (useful when a load fails)."""
        return {"log_file": sup.log_path, "lines": sup.logs(max(1, min(lines, 2000)))}

    @mcp.tool()
    async def connection_info() -> dict[str, Any]:
        """How other apps reach the loaded model directly over the OpenAI or Anthropic API."""
        status = await anyio.to_thread.run_sync(sup.status)
        model_id = (status["served_models"] or [None])[0]
        base = cfg.engine_base_url
        return {
            "openai_base_url": f"{base}/v1",
            "anthropic_base_url": base,
            "model_id": model_id,
            "api_key_known": bool(sup.api_key),
            "note": "Use the engine's API key (sk-unsloth-...) as the Bearer token / API key.",
        }

    return mcp, sup
