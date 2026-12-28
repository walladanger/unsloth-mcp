"""Configuration: a TOML file plus a few environment overrides."""

from __future__ import annotations

import json
import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

Backend = Literal["unsloth", "llama-server"]


@dataclass
class EngineConfig:
    # "unsloth" runs `unsloth run ...`; "llama-server" runs llama.cpp's server directly
    # (a fallback if `unsloth run` will not take a local GGUF path).
    backend: Backend = "unsloth"
    command: str | list[str] = "unsloth"  # path to unsloth(.exe) or llama-server(.exe)
    host: str = "127.0.0.1"
    port: int = 8888  # first model's API port; then 8889 and 8890, and so on
    api_key: str = ""  # empty: picked up from the engine's startup output, if it prints one
    extra_args: list[str] = field(default_factory=lambda: ["--disable-tools"])
    startup_timeout_s: float = 1800.0
    log_file: str = ""  # empty: <temp>/unsloth-mcp-engine.log


@dataclass
class LoadDefaults:
    model: str = "unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL"
    context_length: int = 524288
    cache_type_k: str = "q8_0"  # "" leaves llama.cpp's default (f16)
    cache_type_v: str = "q8_0"
    parallel: int = 1  # llama.cpp slots; context is shared between them
    mtp: bool = True  # Qwen4 multi-token-prediction draft decoding
    offload_engram: bool = True  # keep Qwen4 engram embeddings off the GPU
    flash_attn: bool = True
    gpus: list[str] = field(default_factory=list)  # e.g. ["3090"]; empty = every GPU
    n_cpu_moe: int = 0  # MoE layers whose experts stay in system RAM (0 = none)
    tensor_split: str = ""
    preset: str = "auto"  # "auto", a preset name, or "" for none


# Settings a preset may override, besides its memory requirements.
PRESET_KEYS = {"context_length", "cache_type_k", "cache_type_v", "n_cpu_moe", "parallel",
               "mtp", "offload_engram", "tensor_split", "extra_args"}


@dataclass
class Preset:
    name: str
    description: str = ""
    min_free_vram_gb: float = 0.0  # free VRAM needed on the chosen GPUs, in total
    min_free_ram_gb: float = 0.0
    settings: dict[str, Any] = field(default_factory=dict)
    auto: bool = True  # False: only used when named, never picked (or fallen back to) by "auto"


def default_presets() -> dict[str, Preset]:
    # Starting points for 2x RTX 3090 + 64GB RAM with Qwen4-35B-A3B UD-Q8_K_XL.
    # The thresholds are estimates; tune them in config.toml after a real run.
    return {
        "full": Preset(
            name="full",
            description="512K context, q8 KV cache, everything else on the GPUs (fastest).",
            min_free_vram_gb=46.0, min_free_ram_gb=24.0,
            settings={"context_length": 524288, "cache_type_k": "q8_0", "cache_type_v": "q8_0",
                      "n_cpu_moe": 0},
        ),
        "lean": Preset(
            name="lean",
            description="256K context, q4 KV cache, 4 MoE layers' experts in RAM "
                        "(for when the GPUs or RAM are partly in use).",
            settings={"context_length": 262144, "cache_type_k": "q4_0", "cache_type_v": "q4_0",
                      "n_cpu_moe": 4},
        ),
        "single": Preset(
            name="single",
            description="A smaller model on one card: 64K context, q8 KV cache, no MTP or "
                        "engram offload. Used for one-model-per-GPU loads; never picked by auto.",
            auto=False,
            settings={"context_length": 65536, "cache_type_k": "q8_0", "cache_type_v": "q8_0",
                      "n_cpu_moe": 0, "mtp": False, "offload_engram": False, "parallel": 1},
        ),
    }


@dataclass
class McpConfig:
    host: str = "127.0.0.1"
    port: int = 8765
    max_request_mb: int = 64
    autoload_on_start: bool = False
    panel_style: str = "unsloth"  # or unsloth-light, unsloth-dark; each browser can pick its own
    max_models: int = 3  # models loaded at once; each gets its own port from [engine] port up
    # status-light colour per GPU (nvidia-smi index): dim while a model loads there, lit when ready
    notifications: bool = True  # tray toasts when a model loads, is ready, fails or unloads
    gpu_colors: dict = field(default_factory=lambda: {"0": "#22D3EE", "1": "#A78BFA", "2": "#F87171"})
    pulse: bool = True  # a slight pulse on lit status lights (tray, popup and panel)


@dataclass
class OnlineConfig:
    enabled: bool = True  # list Hugging Face models in the panel and the list_online_models tool
    authors: list[str] = field(default_factory=lambda: ["unsloth"])  # whose GGUF repos to list
    # MCP clients (agents) may start a download themselves. Off: they can only plan one, and
    # the user starts it in the panel after seeing its size and folder.
    allow_agent_downloads: bool = False


@dataclass
class StudioConfig:
    # The Unsloth Studio app that does the fine-tuning. Runs always wait for the user to press
    # Start in the control panel, whatever an MCP client asks for.
    url: str = ""  # empty: find it on this PC (ports 8888 to 8908)
    api_key: str = field(default="", repr=False)  # a full-access key from Studio's Settings > API


@dataclass
class Config:
    engine: EngineConfig = field(default_factory=EngineConfig)
    defaults: LoadDefaults = field(default_factory=LoadDefaults)
    model_dirs: list[str] = field(default_factory=list)
    mcp: McpConfig = field(default_factory=McpConfig)
    online: OnlineConfig = field(default_factory=OnlineConfig)
    studio: StudioConfig = field(default_factory=StudioConfig)
    presets: dict[str, Preset] = field(default_factory=default_presets)


def _apply(obj: Any, data: dict[str, Any], section: str) -> None:
    for key, value in data.items():
        if not hasattr(obj, key):
            raise ValueError(f"Unknown setting [{section}] {key}")
        setattr(obj, key, value)


_HEX = re.compile(r"^#[0-9a-fA-F]{6}$")


def _gpu_colors(raw: Any) -> dict[str, str]:
    if not isinstance(raw, dict):
        raise ValueError(  # noqa: TRY004  reported as a config error
            "[mcp] gpu_colors must be a table, e.g. { \"1\" = \"#22D3EE\" }")
    out = {}
    for k, v in raw.items():
        if not str(k).isdigit() or not isinstance(v, str) or not _HEX.match(v):
            raise ValueError(f"[mcp] gpu_colors: use a GPU index and a #RRGGBB colour, got {k} = {v!r}")
        out[str(int(k))] = v.upper()
    return out


def colors_path() -> Path:
    """Colours picked in the panel; they override [mcp] gpu_colors without touching config.toml."""
    return Path.home() / ".unsloth-mcp" / "gpu_colors.json"


def load_user_colors() -> dict:
    """{"colors": {"0": "#RRGGBB", ...}, "saved": ["#RRGGBB", ...]} from the panel, or empty."""
    try:
        raw = json.loads(colors_path().read_text(encoding="utf-8"))
        colors = _gpu_colors(raw.get("colors") or {})
        saved = [c.upper() for c in raw.get("saved") or [] if isinstance(c, str) and _HEX.match(c)]
        pulse = raw.get("pulse")
        return {"colors": colors, "saved": saved[:24], "pulse": pulse if isinstance(pulse, bool) else None}
    except (OSError, ValueError, AttributeError):
        return {"colors": {}, "saved": [], "pulse": None}


def save_user_colors(colors: dict, saved: list, pulse: bool | None = None) -> dict:
    """Check and store the panel's colours (and the pulse switch); returns what was stored."""
    data = {"colors": _gpu_colors(colors),
            "saved": list(dict.fromkeys(c.upper() for c in saved if isinstance(c, str) and _HEX.match(c)))[:24],
            "pulse": pulse if isinstance(pulse, bool) else None}
    path = colors_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return data


def studio_key_path() -> Path:
    """The Studio key pasted in the panel; it wins over config.toml and the environment."""
    return Path.home() / ".unsloth-mcp" / "studio_key.json"


def load_studio_key() -> str:
    try:
        key = json.loads(studio_key_path().read_text(encoding="utf-8")).get("api_key")
    except (OSError, ValueError, AttributeError):
        return ""
    return key if isinstance(key, str) else ""


def save_studio_key(key: str) -> None:
    """Keep the key for the next start; an empty key forgets it."""
    path = studio_key_path()
    if not key:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # Only this user may read it. (Windows ignores the mode; the home folder is private there.)
    with open(path, "w", encoding="utf-8",
              opener=lambda p, flags: os.open(p, flags, 0o600)) as f:
        json.dump({"api_key": key}, f)


def gpu_color(cfg: Config, index: int | str) -> str | None:
    """The configured status colour for a GPU index, or None."""
    return cfg.mcp.gpu_colors.get(str(index))


def default_config_path() -> Path:
    env = os.environ.get("UNSLOTH_MCP_CONFIG")
    if env:
        return Path(env)
    return Path.home() / ".unsloth-mcp" / "config.toml"


def load_config(path: str | Path | None = None) -> Config:
    cfg = Config()
    p = Path(path) if path else default_config_path()
    if p.exists():
        with p.open("rb") as f:
            data = tomllib.load(f)
        _apply(cfg.engine, data.get("engine", {}), "engine")
        _apply(cfg.defaults, data.get("defaults", {}), "defaults")
        _apply(cfg.mcp, data.get("mcp", {}), "mcp")
        _apply(cfg.online, data.get("online", {}), "online")
        _apply(cfg.studio, data.get("studio", {}), "studio")
        cfg.mcp.gpu_colors = _gpu_colors(cfg.mcp.gpu_colors)
        cfg.model_dirs = list(data.get("models", {}).get("dirs", cfg.model_dirs))
        if "presets" in data:
            cfg.presets = {}  # presets in the file replace the built-in ones, in file order
            for name, raw in data["presets"].items():
                raw = dict(raw)
                pr = Preset(name=name, description=str(raw.pop("description", "")),
                            min_free_vram_gb=float(raw.pop("min_free_vram_gb", 0)),
                            min_free_ram_gb=float(raw.pop("min_free_ram_gb", 0)),
                            auto=bool(raw.pop("auto", True)))
                unknown = set(raw) - PRESET_KEYS
                if unknown:
                    raise ValueError(f"Unknown setting(s) in [presets.{name}]: {sorted(unknown)}")
                pr.settings = raw
                cfg.presets[name] = pr
    elif path:
        raise FileNotFoundError(f"Config file not found: {p}")

    if key := os.environ.get("UNSLOTH_API_KEY"):
        cfg.engine.api_key = key
    if key := os.environ.get("UNSLOTH_STUDIO_API_KEY"):
        cfg.studio.api_key = key
    if cfg.defaults.preset not in ("", "auto") and cfg.defaults.preset not in cfg.presets:
        raise ValueError(f"[defaults] preset '{cfg.defaults.preset}' is not defined")
    if cfg.engine.backend not in ("unsloth", "llama-server"):
        raise ValueError("[engine] backend must be 'unsloth' or 'llama-server'")
    if key := load_studio_key():
        cfg.studio.api_key = key
    user = load_user_colors()  # the panel's picks win over config.toml
    cfg.mcp.gpu_colors = {**cfg.mcp.gpu_colors, **user["colors"]}
    if user["pulse"] is not None:
        cfg.mcp.pulse = user["pulse"]
    return cfg
