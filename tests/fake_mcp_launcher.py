"""Launch the real MCP server with a platform-independent fake nvidia-smi."""

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from unsloth_mcp.__main__ import main
from unsloth_mcp import supervisor


def run_fake_smi(used_file: Path, args, **kwargs):
    used = int(used_file.read_text())
    output = (
        "0, NVIDIA GeForce RTX 4070, 900, 12282, 3\n"
        f"1, NVIDIA GeForce RTX 3090, {used}, 24576, 0\n"
        f"2, NVIDIA GeForce RTX 3090, {used}, 24576, 0\n"
    )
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
