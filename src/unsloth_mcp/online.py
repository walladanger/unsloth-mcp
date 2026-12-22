"""Unsloth's GGUF models on Hugging Face: list them, grade them for the chosen cards, and
download one only after the user has seen its size and destination.

Nothing here downloads on its own. `plan_download` says what a download would fetch, where
it would go and whether the disk has room; `Downloader.start` begins it only when given the
exact byte count from that plan, so a client cannot start a download the user never saw.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from . import diagnostics as diag
from .models import _is_aux, is_helper

HF = "https://huggingface.co"
_SHARD = re.compile(r"^(?P<stem>.+)-(?P<part>\d{5})-of-(?P<total>\d{5})$")
_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
CACHE_SECONDS = 600
DISK_MARGIN = 1024 ** 3  # keep 1 GiB free on the drive after a download
_cache: dict[str, tuple[float, Any]] = {}
_cache_lock = threading.Lock()


def _headers() -> dict[str, str]:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return {"Authorization": f"Bearer {token}"} if token else {}


def _get_json(url: str, params: dict | None = None, client: httpx.Client | None = None) -> Any:
    key = url + "?" + "&".join(f"{k}={v}" for k, v in sorted((params or {}).items()))
    with _cache_lock:
        hit = _cache.get(key)
        if hit and time.time() - hit[0] < CACHE_SECONDS:
            return hit[1]
    c = client or httpx.Client(timeout=30, follow_redirects=True, headers=_headers())
    try:
        r = c.get(url, params=params)
        r.raise_for_status()
        data = r.json()
    finally:
        if client is None:
            c.close()
    with _cache_lock:
        _cache[key] = (time.time(), data)
    return data


def check_repo(repo: str, authors: list[str]) -> str:
    if not isinstance(repo, str) or not _REPO.match(repo) or ".." in repo:
        raise ValueError(f"'{repo}' is not a Hugging Face repo id like unsloth/Qwen3-8B-GGUF.")
    if authors and repo.split("/")[0].lower() not in {a.lower() for a in authors}:
        raise ValueError(f"Only models from {', '.join(authors)} can be listed or downloaded "
                         "([online] authors in config.toml).")
    return repo


def search(query: str = "", authors: list[str] | None = None, limit: int = 30,
           client: httpx.Client | None = None) -> list[dict]:
    """GGUF repos by the given authors, most downloaded first."""
    out: list[dict] = []
    for author in authors or ["unsloth"]:
        params = {"author": author, "filter": "gguf", "sort": "downloads",
                  "limit": max(1, min(int(limit), 100))}
        if query.strip():
            params["search"] = query.strip()
        for m in _get_json(f"{HF}/api/models", params, client):
            out.append({"repo": m["id"], "downloads": m.get("downloads", 0),
                        "likes": m.get("likes", 0)})
    return sorted(out, key=lambda r: -(r["downloads"] or 0))[:limit]


@dataclass
class Quant:
    quant: str                    # e.g. "UD-Q4_K_XL"
    files: list[dict] = field(default_factory=list)  # {"path", "size", "sha256"}
    helper: bool = False          # an MTP head or DFlash draft, not a model on its own

    @property
    def size(self) -> int:
        return sum(f["size"] for f in self.files)

    def as_dict(self) -> dict:
        return {"quant": self.quant, "size_gb": round(self.size / 1e9, 2), "shards": len(self.files),
                "helper": self.helper, "files": [f["path"] for f in self.files]}


def quants_from_siblings(repo: str, siblings: list[dict]) -> list[Quant]:
    """Group a repo's GGUF files into quants: shards of one model count as one quant."""
    base = repo.split("/")[-1]
    base = re.sub(r"-GGUF$", "", base, flags=re.IGNORECASE)
    groups: dict[str, Quant] = {}
    for s in siblings:
        path = s.get("rfilename", "")
        name = path.rsplit("/", 1)[-1]
        if not name.lower().endswith(".gguf") or _is_aux(name):
            continue
        stem = name[:-5]
        m = _SHARD.match(stem)
        if m:
            stem = m.group("stem")
        quant = stem[len(base) + 1:] if stem.lower().startswith(base.lower() + "-") else stem
        key = (path.rsplit("/", 1)[0] + "/" if "/" in path else "") + stem
        q = groups.setdefault(key, Quant(quant=quant, helper=is_helper(stem)))
        lfs = s.get("lfs") or {}
        q.files.append({"path": path, "size": int(s.get("size") or lfs.get("size") or 0),
                        "sha256": lfs.get("sha256") or lfs.get("oid")})
    for q in groups.values():
        q.files.sort(key=lambda f: f["path"])
    return sorted(groups.values(), key=lambda q: (q.helper, q.size))


def repo_quants(repo: str, client: httpx.Client | None = None) -> list[Quant]:
    data = _get_json(f"{HF}/api/models/{repo}", {"blobs": "true"}, client)
    return quants_from_siblings(repo, data.get("siblings") or [])


def find_quant(repo: str, quant: str, client: httpx.Client | None = None) -> Quant:
    for q in repo_quants(repo, client):
        if q.quant.lower() == quant.lower():
            return q
    raise ValueError(f"{repo} has no quant '{quant}'.")


def destination(folder: str, repo: str) -> Path:
    """Where a repo's files go: <model folder>/<repo name>/<path in the repo>."""
    return Path(folder) / repo.split("/")[-1]


def _target(dest: Path, path: str) -> Path:
    target = (dest / path).resolve()
    if dest.resolve() not in target.parents:
        raise ValueError(f"Unsafe file name in repo: {path}")
    return target


def plan_download(repo: str, quant: str, folder: str, model_dirs: list[str],
                  client: httpx.Client | None = None) -> dict:
    """What a download would fetch and where, and whether the drive has room. Downloads nothing."""
    if not model_dirs:
        raise ValueError("No model folder is configured ([models] dirs in config.toml).")
    folder = folder or model_dirs[0]
    if folder not in model_dirs:
        raise ValueError(f"Download into one of your model folders: {', '.join(model_dirs)}.")
    q = find_quant(repo, quant, client)
    dest = destination(folder, repo)
    have = 0
    for f in q.files:
        t = _target(dest, f["path"])
        if t.is_file() and t.stat().st_size == f["size"]:
            have += f["size"]
        elif (part := t.with_name(t.name + ".part")).is_file():
            have += min(part.stat().st_size, f["size"])
    probe = Path(folder)
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    free = shutil.disk_usage(probe).free if probe.exists() else 0
    need = q.size - have
    return {"repo": repo, "quant": q.quant, "files": [f["path"] for f in q.files],
            "size_bytes": q.size, "size_gb": round(q.size / 1e9, 2),
            "already_have_gb": round(have / 1e9, 2), "to_download_gb": round(need / 1e9, 2),
            "folder": folder, "dest_dir": str(dest), "disk_free_gb": round(free / 1e9, 1),
            "disk_ok": free - need >= DISK_MARGIN, "helper": q.helper,
            "first_file": str(_target(dest, q.files[0]["path"])) if q.files else None,
            "file_list": q.files}


class Downloader:
    """One download at a time, in a background thread, resumable from .part files."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._job: dict[str, Any] | None = None
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._fetched = 0

    def status(self) -> dict:
        with self._lock:
            return dict(self._job) if self._job else {"state": "idle"}

    def start(self, plan: dict, confirm_bytes: int, client_factory=None) -> dict:
        if confirm_bytes != plan["size_bytes"]:
            raise ValueError("The size you confirmed does not match this download; "
                             "check it again and confirm the size shown.")
        if not plan["disk_ok"]:
            raise ValueError(f"Not enough free space in {plan['folder']}: "
                             f"{plan['to_download_gb']} GB needed, {plan['disk_free_gb']} GB free.")
        with self._lock:
            if self._job and self._job["state"] == "downloading":
                raise RuntimeError(f"Already downloading {self._job['repo']} {self._job['quant']}.")
            self._cancel.clear()
            self._job = {"state": "downloading", "repo": plan["repo"], "quant": plan["quant"],
                         "dest_dir": plan["dest_dir"], "first_file": plan["first_file"],
                         "total_bytes": plan["size_bytes"], "done_bytes": 0, "bytes_per_s": 0,
                         "started": time.time(), "error": None, "file": None}
        self._thread = threading.Thread(target=self._run, args=(plan, client_factory),
                                        name="hf-download", daemon=True)
        self._thread.start()
        diag.event("download.start", size_gb=plan["size_gb"])
        return self.status()

    def cancel(self) -> dict:
        self._cancel.set()
        return self.status()

    def wait(self, timeout: float | None = None) -> None:
        if self._thread:
            self._thread.join(timeout)

    def _set(self, **kw: Any) -> None:
        with self._lock:
            if self._job:
                self._job.update(kw)

    def _run(self, plan: dict, client_factory) -> None:
        dest = Path(plan["dest_dir"])
        make = client_factory or (lambda: httpx.Client(timeout=httpx.Timeout(60, connect=20),
                                                       follow_redirects=True, headers=_headers()))
        done_before = 0
        self._fetched = 0  # bytes downloaded in this run, for the speed
        t0 = time.time()
        try:
            with make() as client:
                for f in plan["file_list"]:
                    target = _target(dest, f["path"])
                    self._set(file=f["path"])
                    if target.is_file() and target.stat().st_size == f["size"]:
                        done_before += f["size"]
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    part = target.with_name(target.name + ".part")
                    self._fetch(client, plan["repo"], f, part, done_before, t0)
                    if self._cancel.is_set():
                        self._set(state="cancelled")
                        diag.event("download.cancelled")
                        return
                    if part.stat().st_size != f["size"]:
                        raise RuntimeError(f"{f['path']}: got {part.stat().st_size} bytes, "
                                           f"expected {f['size']}.")
                    if f.get("sha256") and len(f["sha256"]) == 64:
                        self._set(state="verifying")
                        if _sha256(part) != f["sha256"]:
                            part.unlink(missing_ok=True)
                            raise RuntimeError(f"{f['path']} failed its checksum; it was deleted. "
                                               "Try the download again.")
                        self._set(state="downloading")
                    part.replace(target)
                    done_before += f["size"]
            self._set(state="done", done_bytes=plan["size_bytes"], file=None)
            diag.event("download.done", seconds=round(time.time() - t0))
        except Exception as exc:  # noqa: BLE001  reported in the status
            self._set(state="failed", error=str(exc) or exc.__class__.__name__)
            diag.event("download.failed", error=exc)

    def _fetch(self, client: httpx.Client, repo: str, f: dict, part: Path,
               done_before: int, t0: float) -> None:
        have = part.stat().st_size if part.is_file() else 0
        if have >= f["size"]:
            return
        url = f"{HF}/{repo}/resolve/main/{f['path']}"
        headers = {"Range": f"bytes={have}-"} if have else {}
        with client.stream("GET", url, headers=headers) as r:
            if r.status_code == 200 and have:
                have = 0  # the server ignored the range: start the file again
            elif r.status_code not in (200, 206):
                raise RuntimeError(f"Hugging Face returned {r.status_code} for {f['path']}.")
            with part.open("ab" if have else "wb") as out:
                last = time.time()
                for chunk in r.iter_bytes(1 << 20):
                    if self._cancel.is_set():
                        return
                    out.write(chunk)
                    have += len(chunk)
                    self._fetched += len(chunk)
                    now = time.time()
                    if now - last > 0.5:
                        last = now
                        done = done_before + have
                        self._set(done_bytes=done, bytes_per_s=int(self._fetched / max(0.001, now - t0)))
        self._set(done_bytes=done_before + have)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()
