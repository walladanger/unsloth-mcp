"""Opt-in local coding defaults and stateless worker instructions."""

from dataclasses import replace
from pathlib import Path
import re

from .config import Config


def apply_coding_defaults(cfg: Config, model: str, devices: str | None = None) -> None:
    """Override only this launch. Preserve configured GPU visibility unless specified."""
    path = Path(model).expanduser()
    if path.suffix.lower() != ".gguf" or not path.is_file():
        raise ValueError("Coding model must be an existing local GGUF file")
    defaults = cfg.defaults
    if devices is not None:
        gpus = [value.strip() for value in devices.split(",")]
        if any(not re.fullmatch(r"0|[1-9][0-9]*", value) for value in gpus):
            raise ValueError("Expected comma-separated GPU indices")
        if len(set(gpus)) != len(gpus):
            raise ValueError("Duplicate GPU indices")
        split = ",".join("1" for _ in gpus) if len(gpus) > 1 else ""
        defaults = replace(defaults, gpus=gpus, tensor_split=split)
    cfg.defaults = replace(
        defaults, model=str(path.resolve()), preset="", mtp=False, offload_engram=False,
        parallel=1, context_length=32768, cache_type_k="f16", cache_type_v="f16", n_cpu_moe=0,
    )


def coding_system(role: str) -> str:
    """Give each local worker a scoped assignment and an explicit handoff."""
    roles = {
        "gui": "Implement the user interface and interaction logic.",
        "engine": "Implement backend integration and resource management.",
        "packaging": "Implement packaging, build automation and tests.",
    }
    if role not in roles:
        raise ValueError("Choose gui, engine or packaging")
    return (
        f"You are a local coding worker. {roles[role]} "
        "Return a focused patch for the caller to review. You cannot access files or run tests. "
        "Use only the supplied context. Do not invent results or include secrets. "
        "If blocked, start with BLOCKED and state the missing input or required handoff."
    )
