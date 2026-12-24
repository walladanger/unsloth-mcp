"""Launch the real MCP server with a platform-independent fake nvidia-smi."""

import math
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

from unsloth_mcp.__main__ import main
from unsloth_mcp import supervisor


def fake_engine_alloc_mib() -> int:
    """VRAM per GPU claimed by fake engines that are still running (see fake_engine.py)."""
    alloc_dir = os.environ.get("FAKE_GPU_ALLOC_DIR")
    if not alloc_dir or not os.path.isdir(alloc_dir):
        return 0
    import psutil

    total = 0
    for name in os.listdir(alloc_dir):
        if name.isdigit() and psutil.pid_exists(int(name)):
            try:
                if psutil.Process(int(name)).status() == psutil.STATUS_ZOMBIE:
                    continue
                total += int(Path(alloc_dir, name).read_text() or 0)
            except (OSError, ValueError, psutil.Error):
                pass
    return total


def run_fake_smi(used_file: Path, args, **kwargs):
    used = int(used_file.read_text()) + fake_engine_alloc_mib()
    if any("temperature.gpu" in str(a) for a in args):  # the monitor's reading (telemetry.SMI_FIELDS)
        phase = time.time() / 9
        out = ""
        for i, name, mem, total, watts in ((0, "4070", 900, 12282, 200), (1, "3090", used, 24576, 350),
                                           (2, "3090", used, 24576, 350)):
            load = round(50 + 45 * math.sin(phase + i * 1.7)) if i else 4
            out += (f"{i}, NVIDIA GeForce RTX {name}, {load}, {mem}, {total}, {38 + load // 3}, "
                    f"{25 + load * watts / 110:.2f}, {watts}.00, {300 + load * 15}\n")
        return subprocess.CompletedProcess(args, 0, stdout=out, stderr="")
    rows = [
        ("0, NVIDIA GeForce RTX 4070, 900, 12282, 3, GPU-C, 07:00", "1"),  # display card, x1 slot
        (f"1, NVIDIA GeForce RTX 3090, {used}, 24576, 0, GPU-A, 01:00", "8"),
        (f"2, NVIDIA GeForce RTX 3090, {used}, 24576, 0, GPU-B, 03:00", "8"),
    ]
    link = any("pcie.link.width" in str(a) for a in args)  # asked for the slot's link width
    output = "".join(f"{row}, {width}\n" if link else f"{row}\n" for row, width in rows)
    return subprocess.CompletedProcess(args, 0, stdout=output, stderr="")


class FakeSmiSubprocess:
    """Override the one process call used for GPU enumeration, not engine launch."""

    def __init__(self, used_file: Path):
        self.used_file = used_file

    def __getattr__(self, name):
        return getattr(subprocess, name)

    def run(self, args, **kwargs):
        if args[0] == "nvidia-smi":
            return run_fake_smi(self.used_file, args, **kwargs)
        return subprocess.run(args, **kwargs)


if __name__ == "__main__":
    with patch.object(supervisor, "subprocess", FakeSmiSubprocess(Path(sys.argv[1]))):
        raise SystemExit(main(sys.argv[2:]))
