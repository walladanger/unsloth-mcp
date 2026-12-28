"""Start, watch and stop the inference engine process (`unsloth run` or `llama-server`).

Unsloth's public API has no load/unload endpoint, so changing the model or the context
size means restarting the engine with new flags. This module owns that process.
"""

from __future__ import annotations

import collections
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import httpx
import psutil

from .config import Config

State = Literal["stopped", "starting", "ready", "failed", "external"]

_KEY_RE = re.compile(r"\bsk-unsloth-[A-Za-z0-9_\-]{8,}")


@dataclass
class LoadOptions:
    model: str
    context_length: int
    cache_type_k: str = ""
    cache_type_v: str = ""
    parallel: int = 1
    mtp: bool = False
    offload_engram: bool = False
    flash_attn: bool = True
    gpus: list[str] = field(default_factory=list)  # names ("3090") or nvidia-smi indices
    n_cpu_moe: int = 0  # MoE layers whose experts stay in system RAM
    tensor_split: str = ""  # e.g. "1,1" to split evenly across the chosen GPUs
    extra_args: list[str] = field(default_factory=list)


GPU_FIELDS = "index,name,memory.used,memory.total,utilization.gpu,uuid,pci.bus_id"


CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
CREATE_NEW_PROCESS_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)


def _no_window() -> dict:
    """On Windows, run a console program without opening a console window.

    The tray starts the server without a console, so every console program the server runs
    (nvidia-smi on each panel refresh, the engine) would otherwise flash a window of its own.
    """
    return {"creationflags": CREATE_NO_WINDOW} if sys.platform == "win32" else {}


def list_gpus() -> list[dict] | None:
    """GPUs as nvidia-smi numbers them (PCI bus order), or None without nvidia-smi.

    Each GPU also gets `link_width`, the widest PCIe link its slot allows (16, 8, 4, 1),
    when nvidia-smi reports it; fit.py treats x4 or narrower as a slow slot.
    """
    out = None
    for fields in (GPU_FIELDS + ",pcie.link.width.max", GPU_FIELDS):
        try:
            out = subprocess.run(
                ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=True, **_no_window(),
            ).stdout
            break
        except subprocess.CalledProcessError:
            continue  # an older nvidia-smi without the link field: ask again without it
        except (OSError, subprocess.SubprocessError):
            return None
    if out is None:
        return None
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) in (7, 8):
            gpu = {"index": int(parts[0]), "name": parts[1], "used_mib": int(parts[2]),
                   "total_mib": int(parts[3]), "util_pct": int(parts[4]) if parts[4].isdigit() else None,
                   "uuid": parts[5], "bus": parts[6]}
            if len(parts) == 8 and parts[7].isdigit():
                gpu["link_width"] = int(parts[7])
            gpus.append(gpu)
    return gpus


def resolve_gpus(wanted: list[str], available: list[dict] | None) -> list[int]:
    """Turn ["3090"] or ["0", "2"] into nvidia-smi indices. Empty list means "all GPUs"."""
    if not wanted:
        return []
    out: list[int] = []
    for w in wanted:
        w = str(w).strip()
        # Short numbers are GPU numbers; anything else ("3090", "RTX 3090") matches names.
        if w.isdigit() and len(w) <= 2:
            out.append(int(w))
            continue
        if available is None:
            raise RuntimeError(f"Cannot match GPU name '{w}': nvidia-smi is not available. "
                               "Use GPU numbers instead.")
        hits = [g["index"] for g in available if (w == g.get("uuid") if w.startswith("GPU-") else w.lower() in g["name"].lower())]
        if not hits:
            names = ", ".join(f"{g['index']}: {g['name']}" for g in available)
            raise RuntimeError(f"No GPU matches '{w}'. GPUs: {names}")
        out += hits
    return sorted(set(out))


def build_env(gpu_indices: list[int]) -> dict[str, str]:
    env = dict(os.environ)
    if gpu_indices:
        # Make CUDA number GPUs like nvidia-smi does, then expose only the chosen ones.
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpu_indices)
    return env


def build_command(cfg: Config, opts: LoadOptions, port: int) -> list[str]:
    e = cfg.engine
    is_local = Path(opts.model).is_file()
    base = list(e.command) if isinstance(e.command, list) else [e.command]
    if e.backend == "unsloth":
        cmd = base + ["run", "--model", opts.model, "-c", str(opts.context_length),
                      "-H", e.host, "-p", str(port)]
    else:
        cmd = base + ["-m" if is_local else "-hf", opts.model,
                      "-c", str(opts.context_length), "--host", e.host, "--port", str(port),
                      "--jinja"]
        if e.api_key:
            cmd += ["--api-key", e.api_key]
    # llama.cpp runtime flags; `unsloth run` passes these through to llama-server.
    if opts.cache_type_k:
        cmd += ["--cache-type-k", opts.cache_type_k]
    if opts.cache_type_v:
        cmd += ["--cache-type-v", opts.cache_type_v]
    if opts.parallel and opts.parallel != 1:
        cmd += ["--parallel", str(opts.parallel)]
    if opts.flash_attn:
        cmd += ["--flash-attn", "on"]
    if opts.mtp:
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
    if opts.offload_engram:
        cmd += ["-ot", "per_layer_token_embd=CPU"]
    if opts.n_cpu_moe:
        cmd += ["--n-cpu-moe", str(opts.n_cpu_moe)]
    if opts.tensor_split:
        cmd += ["--tensor-split", opts.tensor_split]
    cmd += list(e.extra_args) + list(opts.extra_args)
    return cmd


class EngineSupervisor:
    def __init__(self, cfg: Config, name: str = "main", port: int | None = None):
        self.cfg = cfg
        self.name = name
        self.port = port if port is not None else cfg.engine.port
        self.gpu_indices: list[int] = []
        self._proc: subprocess.Popen | None = None
        self._state: State = "stopped"
        self._error: str = ""
        self._opts: LoadOptions | None = None
        self._started_at: float | None = None
        self._ready_at: float | None = None
        self._logs: collections.deque[str] = collections.deque(maxlen=2000)
        self._lock = threading.RLock()
        self._discovered_key: str = ""
        log = cfg.engine.log_file or os.path.join(tempfile.gettempdir(), "unsloth-mcp-engine.log")
        root, ext = os.path.splitext(log)
        self.log_path = log if name == "main" else f"{root}-{name}{ext or '.log'}"

    @property
    def base_url(self) -> str:
        e = self.cfg.engine
        host = "127.0.0.1" if e.host in ("0.0.0.0", "::") else e.host
        return f"http://{host}:{self.port}"

    @property
    def active(self) -> bool:
        return self._proc is not None

    def reload_body(self) -> dict | None:
        """The /api/load request that would load this model again, or None if it isn't running."""
        if self._opts is None or self._proc is None or self._proc.poll() is not None:
            return None
        body = asdict(self._opts)
        body.pop("flash_attn")  # comes from config.toml
        return {**body, "instance": self.name, "preset": ""}  # the values already include it

    @property
    def maybe_starting(self) -> bool:
        return self._state == "starting"

    # ---- helpers -------------------------------------------------------------------
    @property
    def api_key(self) -> str:
        return self.cfg.engine.api_key or self._discovered_key

    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def _reader(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        with open(self.log_path, "a", encoding="utf-8", errors="replace") as logf:
            logf.write(f"\n===== engine start {time.ctime()} =====\n")
            for raw in proc.stdout:
                line = raw.rstrip("\r\n")
                self._logs.append(line)
                logf.write(line + "\n")
                logf.flush()
                if not self._discovered_key and (m := _KEY_RE.search(line)):
                    self._discovered_key = m.group(0)

    def probe(self, timeout: float = 3.0) -> tuple[bool, list[str]]:
        """Return (answers, model ids) for the engine's /v1/models."""
        try:
            r = httpx.get(f"{self.base_url}/v1/models",
                          headers=self.headers(), timeout=timeout)
        except httpx.HTTPError:
            return False, []
        if r.status_code != 200:
            return True, []
        try:
            data = r.json().get("data", []) or []
            return True, [m.get("id", "") for m in data]
        except ValueError:
            return True, []

    def _port_busy(self) -> bool:
        try:
            httpx.get(self.base_url, timeout=1.5)
            return True
        except httpx.HTTPError:
            return False

    # ---- lifecycle -----------------------------------------------------------------
    def start(self, opts: LoadOptions) -> list[str]:
        with self._lock:
            self.stop()
            if self._port_busy():
                raise RuntimeError(
                    f"Something else is already listening on {self.base_url}. "
                    "Close Unsloth Studio (or whatever uses that port), or change [engine] port."
                )
            gpu_indices = resolve_gpus(opts.gpus, list_gpus() if opts.gpus else None)
            cmd = build_command(self.cfg, opts, self.port)
            env = build_env(gpu_indices)
            if opts.gpus and all(g.startswith("GPU-") for g in opts.gpus):
                env["CUDA_VISIBLE_DEVICES"] = ",".join(opts.gpus)
            kwargs: dict = {"env": env}
            if sys.platform == "win32":
                kwargs["creationflags"] = CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
            self._logs.clear()
            self._error = ""
            self._proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                text=True, encoding="utf-8", errors="replace", bufsize=1, **kwargs,
            )
            threading.Thread(target=self._reader, args=(self._proc,), daemon=True).start()
            self._opts = opts
            self.gpu_indices = gpu_indices
            self._state = "starting"
            self._started_at = time.time()
            self._ready_at = None
            return cmd

    def wait_ready(self, timeout: float | None = None) -> None:
        timeout = timeout if timeout is not None else self.cfg.engine.startup_timeout_s
        deadline = time.time() + timeout
        while time.time() < deadline:
            proc = self._proc
            if proc is None:
                raise RuntimeError("Engine is not running.")
            if proc.poll() is not None:
                self._state = "failed"
                tail = "\n".join(list(self._logs)[-40:])
                self._error = f"Engine exited with code {proc.returncode}."
                raise RuntimeError(f"{self._error}\nLast output:\n{tail}")
            answers, ids = self.probe()
            if answers and ids:
                self._state = "ready"
                self._ready_at = time.time()
                return
            time.sleep(1.0)
        self._state = "failed"
        self._error = f"Engine was not ready after {timeout:.0f}s."
        raise TimeoutError(self._error + " It may still be loading; check get_logs.")

    def stop(self) -> bool:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._opts = None
            self.gpu_indices = []
            self._state = "stopped"
            self._started_at = self._ready_at = None
            if proc is None or proc.poll() is not None:
                return False
            # `unsloth run` starts llama-server as a child: stop the whole tree.
            try:
                parent = psutil.Process(proc.pid)
                procs = parent.children(recursive=True) + [parent]
            except psutil.NoSuchProcess:
                return True
            for p in procs:
                try:
                    p.terminate()
                except psutil.NoSuchProcess:
                    pass
            _, alive = psutil.wait_procs(procs, timeout=15)
            for p in alive:
                try:
                    p.kill()
                except psutil.NoSuchProcess:
                    pass
            psutil.wait_procs(alive, timeout=5)
            return True

    # ---- reporting -----------------------------------------------------------------
    def status(self) -> dict:
        proc = self._proc
        state = self._state
        if proc is not None and proc.poll() is not None and state in ("starting", "ready"):
            state = self._state = "failed"
            self._error = self._error or f"Engine exited with code {proc.returncode}."
        answers, ids = self.probe(timeout=2.0)
        if state == "starting" and answers and ids:
            state = self._state = "ready"
            self._ready_at = time.time()
        if proc is None and answers:
            state = "external"  # a server we did not start (e.g. Unsloth Studio opened by hand)
        return {
            "instance": self.name,
            "state": state,
            "error": self._error or None,
            "managed_pid": proc.pid if proc is not None else None,
            "served_models": ids,
            "load_options": asdict(self._opts) if self._opts else None,
            "seconds_since_start": round(time.time() - self._started_at, 1) if self._started_at else None,
            "load_seconds": round(self._ready_at - self._started_at, 1)
            if self._ready_at and self._started_at else None,
            "engine_url": self.base_url,
            "gpu_indices": self.gpu_indices or None,
            "api_key_known": bool(self.api_key),
            "log_file": self.log_path,
        }

    def logs(self, lines: int = 100) -> list[str]:
        return list(self._logs)[-lines:]
