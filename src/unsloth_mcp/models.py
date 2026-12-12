"""Find GGUF models in local folders."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_SHARD = re.compile(r"^(?P<stem>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)


@dataclass
class LocalModel:
    name: str
    path: str  # the file to pass to the engine (first shard for split models)
    size_gb: float
    shards: int
    folder: str

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "path": self.path,
            "size_gb": self.size_gb,
            "shards": self.shards,
            "folder": self.folder,
        }


def _is_aux(name: str) -> bool:
    # vision projectors and similar side files are not loadable on their own
    lower = name.lower()
    return lower.startswith("mmproj") or "-mmproj" in lower


def scan_model_dirs(dirs: list[str], max_depth: int = 4) -> list[LocalModel]:
    found: dict[str, LocalModel] = {}
    for d in dirs:
        root = Path(d)
        if not root.is_dir():
            continue
        for f in root.rglob("*.gguf"):
            try:
                rel_depth = len(f.relative_to(root).parts)
            except ValueError:
                continue
            if rel_depth > max_depth or _is_aux(f.name) or not f.is_file():
                continue
            m = _SHARD.match(f.name)
            if m:
                key = str(f.parent / m.group("stem"))
                first = f.parent / f"{m.group('stem')}-00001-of-{m.group('total')}.gguf"
                entry = found.get(key)
                size = f.stat().st_size / 1e9
                if entry is None:
                    found[key] = LocalModel(
                        name=m.group("stem"),
                        path=str(first),
                        size_gb=size,
                        shards=1,
                        folder=str(f.parent),
                    )
                else:
                    entry.size_gb += size
                    entry.shards += 1
            else:
                key = str(f)
                found[key] = LocalModel(
                    name=f.stem,
                    path=str(f),
                    size_gb=f.stat().st_size / 1e9,
                    shards=1,
                    folder=str(f.parent),
                )
    out = sorted(found.values(), key=lambda m: m.name.lower())
    for m in out:
        m.size_gb = round(m.size_gb, 2)
    return out


def resolve_model(spec: str, dirs: list[str]) -> str:
    """Turn a short name into a local path when it matches a scanned model.

    Anything else (a full path, or a Hugging Face `repo:quant` spec) is returned unchanged.
    """
    if Path(spec).is_file():
        return spec
    models = scan_model_dirs(dirs)
    exact = [m for m in models if m.name.lower() == spec.lower()]
    if len(exact) == 1:
        return exact[0].path
    partial = [m for m in models if spec.lower() in m.name.lower()]
    if len(partial) == 1:
        return partial[0].path
    if len(partial) > 1 and "/" not in spec:
        names = ", ".join(m.name for m in partial)
        raise ValueError(f"'{spec}' matches several local models: {names}")
    return spec
