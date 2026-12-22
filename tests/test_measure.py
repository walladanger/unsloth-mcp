"""`unsloth-mcp measure` against the fake engine and a fake nvidia-smi."""

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

FAKE = Path(__file__).with_name("fake_engine.py")
FAKE_MCP = Path(__file__).with_name("fake_mcp_launcher.py")  # fakes nvidia-smi


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def setup(tmp_path: Path, with_model: bool = True):
    models = tmp_path / "Models"
    models.mkdir()
    if with_model:
        (models / "Qwen4-35B-A3B-UD-Q8_K_XL.gguf").write_bytes(b"x" * 100)
    q = json.dumps
    cmd = "[" + ", ".join(q(x) for x in [sys.executable, str(FAKE)]) + "]"
    cfg = tmp_path / "config.toml"
    cfg.write_text(f"""
[engine]
command = {cmd}
port = {free_port()}
startup_timeout_s = 30
log_file = {q(str(tmp_path / "engine.log"))}
[defaults]
model = "Qwen4"
gpus = ["3090"]
[models]
dirs = [{q(str(models))}]
[presets.full]
min_free_vram_gb = 46
context_length = 524288
[presets.lean]
context_length = 262144
[presets.broken]
context_length = 1024
extra_args = ["--crash"]
""")
    used = tmp_path / "gpu_used_mib"
    used.write_text("10")
    env = dict(os.environ, FAKE_GPU_ALLOC_DIR=str(tmp_path / "gpu_alloc"),
               FAKE_LOAD_DELAY="0.5")
    return cfg, env, used


def run(cfg: Path, env: dict, used: Path, tmp_path: Path, *extra: str) -> tuple[str, dict]:
    out = subprocess.run(
        [sys.executable, str(FAKE_MCP), str(used), "measure", "--config", str(cfg),
         "--report-dir", str(tmp_path / "reports"), *extra],
        capture_output=True, text=True, env=env, timeout=120)
    assert out.returncode == 0, out.stdout + out.stderr
    reports = sorted((tmp_path / "reports").glob("measure-*.json"))
    assert reports, out.stdout
    return out.stdout, json.loads(reports[-1].read_text())


def test_measure_each_preset(tmp_path: Path):
    cfg, env, used = setup(tmp_path)
    text, rep = run(cfg, env, used, tmp_path)
    by = {r["preset"]: r for r in rep["results"]}
    assert list(by) == ["full", "lean", "broken"]

    # 512K: fake uses 8192 MiB on each of the two 3090s -> about 16 GB
    assert by["full"]["loaded"] and by["full"]["vram_used_gb"] == 16.0
    assert by["lean"]["loaded"] and by["lean"]["vram_used_gb"] == 8.0
    assert by["full"]["before"]["gpu_indices"] == [1, 2]  # the 4070 is never counted
    assert by["full"]["speed"]["tokens_per_second"] is not None
    assert "--crash" in by["broken"]["command"]
    assert by["broken"]["loaded"] is False and "exited" in by["broken"]["error"]

    sug = rep["suggested_thresholds"]
    assert sug["full"]["min_free_vram_gb"] == 17.0
    assert sug["lean"]["min_free_vram_gb"] == 9.0
    assert "broken" not in sug
    assert "[presets.full]" in text and "min_free_vram_gb = 17" in text
    assert rep["free_now"]["free_vram_gb"] == by["full"]["before"]["free_vram_gb"]
    assert by["lean"]["before"]["free_vram_gb"] == by["full"]["before"]["free_vram_gb"]  # stopped
    folder = rep["model_folders"]["folders"][0]
    assert folder["exists"] and folder["models"][0]["name"].startswith("Qwen4")


def test_measure_one_preset_and_scan_only(tmp_path: Path):
    cfg, env, used = setup(tmp_path)
    _, rep = run(cfg, env, used, tmp_path, "--preset", "lean")
    assert [r["preset"] for r in rep["results"]] == ["lean"]
    _, rep = run(cfg, env, used, tmp_path, "--scan-only")
    assert rep["results"] == [] and rep["free_now"]["free_vram_gb"] is not None


def test_measure_never_downloads(tmp_path: Path):
    cfg, env, used = setup(tmp_path, with_model=False)
    text, rep = run(cfg, env, used, tmp_path)
    assert rep["results"] == [] and "never downloads" in text


def test_measure_with_all_three_gpus(tmp_path: Path):
    # --gpus and --tensor-split change this run only; the 4070 joins the 3090s
    cfg, env, used = setup(tmp_path)
    _, rep = run(cfg, env, used, tmp_path, "--preset", "lean", "--gpus", "3090,4070",
                 "--tensor-split", "24,24,9")
    r = rep["results"][0]
    assert r["loaded"] and sorted(r["before"]["gpu_indices"]) == [0, 1, 2]
    assert "--tensor-split" in r["command"] and "24,24,9" in r["command"]
    assert sorted(rep["free_now"]["gpu_indices"]) == [0, 1, 2]
    assert 'gpus = ["3090"]' in cfg.read_text()  # config.toml untouched
