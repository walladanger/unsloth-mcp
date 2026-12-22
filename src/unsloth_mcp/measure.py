"""`unsloth-mcp measure`: load each preset once on this PC and report what it really used.

The preset thresholds (how much free VRAM and RAM 'full' needs) start as estimates.
This command loads the model with each preset in turn, records free memory before and
after, times one short reply, unloads, and suggests thresholds from what it saw.
It also lists the GGUF files it finds, so you can see which folder holds the model.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from .config import Config
from .models import resolve_model, scan_model_dirs
from .presets import free_memory
from .server import Controller
from .supervisor import EngineSupervisor, list_gpus

# Folders worth checking on this user's PC even when the config names others.
CANDIDATE_DIRS = [r"D:\Models", r"D:\Unsloth"] if sys.platform == "win32" else []

PROMPT = ("Write a short story of about 250 words about a lighthouse keeper who "
          "finds a message in a bottle. Plain prose, no title.")


def _say(msg: str = "") -> None:
    print(msg, flush=True)


def find_models(cfg: Config) -> dict[str, Any]:
    dirs = list(cfg.model_dirs)
    for d in CANDIDATE_DIRS:
        if d.lower() not in (x.lower() for x in dirs):
            dirs.append(d)
    found = []
    for d in dirs:
        exists = os.path.isdir(d)
        models = [m.as_dict() for m in scan_model_dirs([d])] if exists else []
        found.append({"folder": d, "exists": exists, "in_config": d in cfg.model_dirs,
                      "models": models})
    return {"folders": found}


def _bench(sup: EngineSupervisor, max_tokens: int) -> dict[str, Any]:
    body = {"messages": [{"role": "user", "content": PROMPT}], "max_tokens": max_tokens,
            "temperature": 0.7, "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.time()
    r = httpx.post(f"{sup.base_url}/v1/chat/completions", json=body, headers=sup.headers(),
                   timeout=httpx.Timeout(900.0, connect=10.0))
    elapsed = time.time() - t0
    r.raise_for_status()
    data = r.json()
    usage = data.get("usage") or {}
    timings = data.get("timings") or {}
    tokens = usage.get("completion_tokens") or 0
    tps = timings.get("predicted_per_second")
    return {
        "completion_tokens": tokens,
        "seconds": round(elapsed, 2),
        "tokens_per_second": round(float(tps), 1) if tps else
        (round(tokens / elapsed, 1) if tokens and elapsed > 0 else None),
        "source": "engine timings" if tps else "wall clock (includes prompt time)",
    }


def _gpu_snapshot() -> list[dict] | None:
    gpus = list_gpus()
    if gpus is None:
        return None
    return [{"index": g["index"], "name": g["name"],
             "used_gb": round(g["used_mib"] / 1024, 1),
             "total_gb": round(g["total_mib"] / 1024, 1)} for g in gpus]


def measure_preset(cfg: Config, ctl: Controller, name: str, model: str,
                   max_tokens: int) -> dict[str, Any]:
    preset = cfg.presets[name]
    opts = ctl.default_opts(model)
    for k, v in preset.settings.items():
        setattr(opts, k, list(v) if isinstance(v, list) else v)
    before = free_memory(opts.gpus)
    out: dict[str, Any] = {"preset": name, "settings": preset.settings,
                           "configured_min_free_vram_gb": preset.min_free_vram_gb,
                           "configured_min_free_ram_gb": preset.min_free_ram_gb,
                           "before": before}
    sup = EngineSupervisor(cfg, name="measure", port=cfg.engine.port)
    try:
        out["command"] = sup.start(opts)
        _say("  loading (this can take several minutes at long context) ...")
        try:
            sup.wait_ready()
        except (RuntimeError, TimeoutError) as exc:
            out["loaded"] = False
            out["error"] = str(exc).splitlines()[0]
            out["last_log_lines"] = sup.logs(40)
            return out
        out["loaded"] = True
        out["load_seconds"] = sup.status().get("load_seconds")
        time.sleep(3)  # let allocations settle before reading memory
        after = free_memory(opts.gpus)
        out["after"] = after
        out["gpus_after"] = _gpu_snapshot()
        if before["free_vram_gb"] is not None and after["free_vram_gb"] is not None:
            out["vram_used_gb"] = round(before["free_vram_gb"] - after["free_vram_gb"], 1)
        out["ram_used_gb"] = round(before["free_ram_gb"] - after["free_ram_gb"], 1)
        _say("  timing one reply ...")
        try:
            out["speed"] = _bench(sup, max_tokens)
        except httpx.HTTPError as exc:
            out["speed"] = {"error": str(exc)}
        return out
    finally:
        sup.stop()
        time.sleep(3)  # give the driver a moment to release VRAM before the next preset


def suggest(results: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Thresholds with headroom: what the load used plus 1 GB VRAM and 2 GB RAM."""
    out = {}
    for r in results:
        if not r.get("loaded"):
            continue
        s = {}
        if r.get("vram_used_gb") is not None:
            s["min_free_vram_gb"] = float(math.ceil(r["vram_used_gb"] + 1.0))
        s["min_free_ram_gb"] = float(max(0, math.ceil(r["ram_used_gb"] + 2.0)))
        out[r["preset"]] = s
    return out


def run_measure(cfg: Config, *, presets: list[str] | None, model: str | None,
                max_tokens: int, report_dir: str | None, scan_only: bool) -> int:
    report: dict[str, Any] = {"when": datetime.now().isoformat(timespec="seconds"),
                              "platform": sys.platform}
    _say("unsloth-mcp measure")
    _say("=" * 60)

    report["gpus"] = _gpu_snapshot()
    if report["gpus"] is None:
        _say("nvidia-smi was not found, so VRAM cannot be measured.")
    else:
        for g in report["gpus"]:
            _say(f"GPU {g['index']}: {g['name']}  {g['used_gb']} / {g['total_gb']} GB used")
    mem = free_memory(list(cfg.defaults.gpus))
    report["free_now"] = mem
    _say(f"Free now on GPUs {mem['gpu_indices']}: {mem['free_vram_gb']} GB VRAM, "
         f"{mem['free_ram_gb']} GB RAM")
    _say()

    report["model_folders"] = find_models(cfg)
    _say("Model folders")
    for f in report["model_folders"]["folders"]:
        tag = "in config" if f["in_config"] else "not in config"
        if not f["exists"]:
            _say(f"  {f['folder']}: does not exist ({tag})")
            continue
        _say(f"  {f['folder']}: {len(f['models'])} GGUF model(s) ({tag})")
        for m in f["models"]:
            tag = "  [helper: MTP/DFlash draft]" if m.get("helper") else ""
            _say(f"    - {m['name']}  ({m.get('size_gb', '?')} GB)  {m['path']}{tag}")
    _say()

    results: list[dict[str, Any]] = []
    if not scan_only:
        try:
            spec = resolve_model(model or cfg.defaults.model, cfg.model_dirs)
        except ValueError as exc:
            _say(f"Model: {exc}")
            spec = None
        if spec is None or not os.path.exists(spec):
            _say("Skipping the load test until one model is named exactly." if spec is None else
                 "Skipping the load test: the model was not found in the configured "
                 "folders, and measure never downloads a model. Add the folder that holds "
                 "it to [models] dirs in config.toml, or pass --model with its path.")
        else:
            report["model_path"] = spec
            names = presets or [n for n, p in cfg.presets.items() if p.auto]  # "single" is per-card
            unknown = [n for n in names if n not in cfg.presets]
            if unknown:
                _say(f"Unknown preset(s): {', '.join(unknown)}. Presets: {', '.join(cfg.presets)}")
                return 2
            ctl = Controller(cfg)
            for name in names:
                _say(f"Preset '{name}' {cfg.presets[name].settings}")
                r = measure_preset(cfg, ctl, name, spec, max_tokens)
                results.append(r)
                if r.get("loaded"):
                    sp = r.get("speed", {})
                    _say(f"  loaded in {r.get('load_seconds')} s, used "
                         f"{r.get('vram_used_gb')} GB VRAM and {r.get('ram_used_gb')} GB RAM, "
                         f"{sp.get('tokens_per_second')} tok/s")
                else:
                    _say(f"  did not load: {r.get('error')}")
                _say()
    report["results"] = results
    report["suggested_thresholds"] = suggest(results)

    if report["suggested_thresholds"]:
        _say("Suggested thresholds (paste into config.toml, or send this report back):")
        for name, s in report["suggested_thresholds"].items():
            _say(f"  [presets.{name}]")
            for k, v in s.items():
                _say(f"  {k} = {v:g}")
        _say()

    folder = Path(report_dir) if report_dir else Path.home() / ".unsloth-mcp"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"measure-{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _say(f"Report saved to {path}")
    return 0
