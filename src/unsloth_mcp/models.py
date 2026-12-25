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
    helper: bool = False  # an MTP head or DFlash draft: loaded beside a model, not on its own
    missing_shards: int = 0  # shard files the -of-NNNNN part promises but the folder lacks

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "path": self.path,
            "size_gb": self.size_gb,
            "shards": self.shards,
            "folder": self.folder,
            "helper": self.helper,
            "missing_shards": self.missing_shards,
        }


def _is_aux(name: str) -> bool:
    # vision projectors and similar side files are not loadable on their own
    lower = name.lower()
    return lower.startswith("mmproj") or "-mmproj" in lower


_HELPER = re.compile(r"(^|[-_.])(mtp|dflash\d*)([-_.]|$)", re.IGNORECASE)


def is_helper(name: str) -> bool:
    """Speculative-decoding side files (mtp-*, dflash-*, *-DFlash2-*), not standalone models."""
    return bool(_HELPER.search(name))


def scan_model_dirs(dirs: list[str], max_depth: int = 4) -> list[LocalModel]:
    found: dict[str, LocalModel] = {}
    totals: dict[str, int] = {}  # key -> how many shards the -of-NNNNN part promises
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
                totals[key] = int(m.group("total"))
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
    out: list[LocalModel] = []
    for key, m in found.items():
        m.size_gb = round(m.size_gb, 2)
        m.helper = is_helper(m.name)
        # an unfinished download holds fewer files than the shard names promise
        m.missing_shards = max(0, totals.get(key, 0) - m.shards)
        out.append(m)
    out.sort(key=lambda m: m.name.lower())
    return out


def _unique(models: list[LocalModel]) -> list[LocalModel]:
    """One entry per distinct model: the same file name and size in two folders
    (e.g. a copy under lmstudio-community) counts once, keeping the shallowest path."""
    best: dict[tuple[str, float], LocalModel] = {}
    for m in models:
        key = (m.name.lower(), m.size_gb)
        cur = best.get(key)
        if cur is None or (len(Path(m.path).parts), m.path) < (len(Path(cur.path).parts), cur.path):
            best[key] = m
    return sorted(best.values(), key=lambda m: m.name.lower())


def _check_shards(m: LocalModel, spec: str) -> None:
    """A split model whose download never finished is not loadable: say so by name."""
    if m.missing_shards:
        raise ValueError(f"'{spec}' -> '{m.name}' is missing {m.missing_shards} shard file(s) "
                         f"of {m.shards + m.missing_shards} in {m.folder}; finish the download")


def resolve_model(spec: str, dirs: list[str]) -> str:
    """Turn a short name into a local path when it matches a scanned model.

    Anything else (a full path, or a Hugging Face `repo:quant` spec) is returned unchanged.
    """
    if Path(spec).is_file():
        return spec
    models = _unique(scan_model_dirs(dirs))
    want = spec.lower()
    exact = [m for m in models if m.name.lower() == want]
    if len(exact) == 1:
        _check_shards(exact[0], spec)
        return exact[0].path
    # helper files only match when named exactly
    partial = [m for m in models if want in m.name.lower() and not m.helper]
    if len(partial) == 1:
        _check_shards(partial[0], spec)
        return partial[0].path
    if len(partial) > 1 and "/" not in spec:
        names = "\n".join(f"  {m.name}  ({m.size_gb} GB)  {m.path}" for m in partial)
        raise ValueError(f"'{spec}' matches {len(partial)} local models; name one exactly "
                         f"(--model NAME, or [defaults] model in config.toml):\n{names}")
    return spec
