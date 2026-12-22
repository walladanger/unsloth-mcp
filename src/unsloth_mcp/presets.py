"""Pick a load preset from how much VRAM and RAM is free right now."""

from __future__ import annotations

from typing import Any

import psutil

from .config import Config, Preset
from .supervisor import list_gpus, resolve_gpus


def free_memory(gpu_wanted: list[str]) -> dict[str, Any]:
    """Free VRAM (on the chosen GPUs) and free system RAM, in GB (GiB)."""
    gpus = list_gpus()
    vram: float | None = None
    chosen: list[int] = []
    if gpus is not None:
        chosen = resolve_gpus(gpu_wanted, gpus) or [g["index"] for g in gpus]
        vram = sum((g["total_mib"] - g["used_mib"]) for g in gpus if g["index"] in chosen) / 1024
    ram = psutil.virtual_memory().available / 1024**3
    return {
        "free_vram_gb": round(vram, 1) if vram is not None else None,
        "free_ram_gb": round(ram, 1),
        "gpu_indices": chosen,
    }


def fits(preset: Preset, free_vram_gb: float | None, free_ram_gb: float) -> tuple[bool, str]:
    if preset.min_free_vram_gb > 0:
        if free_vram_gb is None:
            return False, "free VRAM unknown (nvidia-smi not found)"
        if free_vram_gb < preset.min_free_vram_gb:
            return False, f"needs {preset.min_free_vram_gb} GB free VRAM, {free_vram_gb} GB free"
    if free_ram_gb < preset.min_free_ram_gb:
        return False, f"needs {preset.min_free_ram_gb} GB free RAM, {free_ram_gb} GB free"
    return True, "enough free memory"


def choose_preset(cfg: Config, free_vram_gb: float | None, free_ram_gb: float
                  ) -> tuple[Preset | None, str]:
    """First preset (in config order) that fits; the last one if none does."""
    candidates = [p for p in cfg.presets.values() if p.auto]
    if not candidates:
        return None, "no presets defined for auto"
    reasons = []
    for p in candidates:
        ok, why = fits(p, free_vram_gb, free_ram_gb)
        if ok:
            return p, f"auto picked '{p.name}': {why}" + (
                f" (skipped: {'; '.join(reasons)})" if reasons else "")
        reasons.append(f"{p.name}: {why}")
    last = candidates[-1]
    return last, f"no preset fits ({'; '.join(reasons)}); using the leanest, '{last.name}'"
