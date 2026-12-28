"""Live GPU, CPU and RAM readings for the monitor.

GPUs are read through NVIDIA's own library (NVML, from the optional nvidia-ml-py package) in this
process, which avoids starting nvidia-smi for every reading. Without it, nvidia-smi is used and
asked less often. A reading that is missing or impossible is None, never 0, so the monitor can
show that it is unknown. docs/monitor-verification.md says how to check the numbers.
"""

from __future__ import annotations

import math
import subprocess
import threading
import time
from typing import Any

import psutil

from . import supervisor

MIB = 1024 * 1024
NVML_EVERY = 0.9  # seconds a reading is shared between everyone who asks
SMI_EVERY = 2.0
STALE = 5.0  # CPU use is an average since the last reading; after a gap this long, take a fresh one
SMI_FIELDS = ("index", "name", "utilization.gpu", "memory.used", "memory.total", "temperature.gpu",
              "power.draw", "power.limit", "clocks.sm")
# what a reading can be on real hardware; anything else is a fault in the reading
LIMITS = {"util_pct": (0, 100), "used_mib": (0, 1 << 24), "total_mib": (1, 1 << 24), "temp_c": (-20, 130),
          "power_w": (0, 2000), "power_limit_w": (1, 2000), "clock_mhz": (0, 10000)}


def clean(gpu: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """The reading with every impossible value set to None, and the names of those values."""
    out, bad = dict(gpu), []
    for key, (low, high) in LIMITS.items():
        v = out.get(key)
        if v is None:
            out[key] = None
        elif not isinstance(v, (int, float)) or not math.isfinite(v) or not low <= v <= high:
            out[key] = None
            bad.append(key)
    if out["used_mib"] is not None and out["total_mib"] is not None and out["used_mib"] > out["total_mib"]:
        out["used_mib"] = None
        bad.append("used_mib")
    return out, bad


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:  # "[N/A]", "[Not Supported]"
        return None


def read_smi() -> list[dict[str, Any]] | None:
    try:
        out = supervisor.subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(SMI_FIELDS)}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True, **supervisor._no_window()).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    rows = []
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == len(SMI_FIELDS) and p[0].isdigit():
            keys = ("util_pct", "used_mib", "total_mib", "temp_c", "power_w", "power_limit_w", "clock_mhz")
            rows.append({"index": int(p[0]), "name": p[1], **dict(zip(keys, map(_number, p[2:]), strict=True))})
    return rows


class Nvml:
    """NVML through nvidia-ml-py. Raises when the package or the driver is missing."""

    def __init__(self) -> None:
        import pynvml
        self.n = pynvml
        pynvml.nvmlInit()
        self.handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]

    def _ask(self, call, *args) -> Any:
        try:
            return call(*args)
        except self.n.NVMLError as exc:
            # one missing sensor is normal; a lost driver means every handle is dead
            if getattr(exc, "value", None) in (self.n.NVML_ERROR_UNINITIALIZED, self.n.NVML_ERROR_GPU_IS_LOST,
                             self.n.NVML_ERROR_DRIVER_NOT_LOADED):
                raise
            return None

    def read(self) -> list[dict[str, Any]]:
        n, rows = self.n, []
        for i, h in enumerate(self.handles):
            # version 2 counts used memory as nvidia-smi does, without what the driver reserves
            mem = self._ask(lambda h=h: n.nvmlDeviceGetMemoryInfo(h, version=n.nvmlMemory_v2))
            name = self._ask(n.nvmlDeviceGetName, h) or f"GPU {i}"
            use = self._ask(n.nvmlDeviceGetUtilizationRates, h)
            power, limit = self._ask(n.nvmlDeviceGetPowerUsage, h), self._ask(n.nvmlDeviceGetEnforcedPowerLimit, h)
            rows.append({
                "index": i, "name": name.decode() if isinstance(name, bytes) else name,
                "util_pct": use.gpu if use else None,
                "used_mib": mem.used / MIB if mem else None, "total_mib": mem.total / MIB if mem else None,
                "temp_c": self._ask(n.nvmlDeviceGetTemperature, h, n.NVML_TEMPERATURE_GPU),
                "power_w": power / 1000 if power is not None else None,
                "power_limit_w": limit / 1000 if limit is not None else None,
                "clock_mhz": self._ask(n.nvmlDeviceGetClockInfo, h, n.NVML_CLOCK_SM)})
        return rows


def cpu_counters() -> list[tuple[float, float]]:
    """(busy, total) seconds since start for each thread of the CPU."""
    out = []
    for t in psutil.cpu_times(percpu=True):
        # Linux counts guest time inside user time already
        total = sum(t) - getattr(t, "guest", 0) - getattr(t, "guest_nice", 0)
        out.append((total - t.idle - getattr(t, "iowait", 0), total))
    return out


def cpu_use(before: list[tuple[float, float]], after: list[tuple[float, float]]) -> list[float | None]:
    """Percent busy between two sets of counters; None where the clock did not move."""
    out: list[float | None] = []
    for (b0, t0), (b1, t1) in zip(before, after, strict=True):
        out.append(round(min(100.0, max(0.0, 100 * (b1 - b0) / (t1 - t0))), 1) if t1 > t0 else None)
    return out


class Sampler:
    """One shared reading for every open monitor. It does nothing while nobody asks."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last: dict[str, Any] | None = None
        self._at = 0.0
        self._cpu_at = 0.0
        self._cpu_was: list[tuple[float, float]] = []
        self._nvml: Nvml | None = None
        self._tried = False
        self._seq = 0

    def _gpus(self) -> tuple[list[dict[str, Any]] | None, str]:
        if not self._tried:
            self._tried = True
            try:
                self._nvml = Nvml()
            except Exception:  # noqa: BLE001  no package, no driver or no NVIDIA card
                self._nvml = None
        if self._nvml is not None:
            try:
                return self._nvml.read(), "nvml"
            except Exception:  # noqa: BLE001  the driver restarted: look for it again next time
                self._nvml, self._tried = None, False
        rows = read_smi()
        return rows, "nvidia-smi" if rows is not None else "none"

    def _cpu(self) -> tuple[list[float | None], float]:
        # psutil.cpu_percent() remembers its last reading per thread, and requests are answered from a
        # pool of threads, so it would often say 0. The counters are compared here instead.
        if time.monotonic() - self._cpu_at > STALE or len(self._cpu_was) != psutil.cpu_count():
            self._cpu_was, self._cpu_at = cpu_counters(), time.monotonic()
            time.sleep(0.25)
        now, at = cpu_counters(), time.monotonic()
        cores, gap = cpu_use(self._cpu_was, now) if len(now) == len(self._cpu_was) else [], at - self._cpu_at
        self._cpu_was, self._cpu_at = now, at
        return cores, gap

    def read(self) -> dict[str, Any]:
        with self._lock:
            every = NVML_EVERY if self._nvml is not None else SMI_EVERY
            if self._last is not None and time.monotonic() - self._at < every:
                return self._last
            cores, window = self._cpu()
            started = time.time()
            rows, source = self._gpus()
            took = time.time() - started
            gpus, rejected = [], []
            for row in rows or []:
                good, bad = clean(row)
                gpus.append({k: round(v, 1) if isinstance(v, float) else v for k, v in good.items()})
                rejected += [f"GPU {row['index']} {key}" for key in bad]
            known = [c for c in cores if c is not None]
            ram = psutil.virtual_memory()
            self._seq += 1
            self._at = time.monotonic()
            self._last = {
                "seq": self._seq, "at": round(started * 1000), "every_ms": round(every * 1000),
                "gpu_source": source, "gpu_read_ms": round(took * 1000, 1), "gpus": gpus, "rejected": rejected,
                "cpu": {"util_pct": round(sum(known) / len(known), 1) if known else None, "cores": cores,
                        "window_ms": round(window * 1000)},
                "ram": {"used_mib": round((ram.total - ram.available) / MIB), "total_mib": round(ram.total / MIB)},
            }
            return self._last
