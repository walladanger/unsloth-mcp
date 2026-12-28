import re
from pathlib import Path

import pytest

from unsloth_mcp.config import Config, load_config
from unsloth_mcp.models import resolve_model, scan_model_dirs
from unsloth_mcp.supervisor import LoadOptions, build_command, build_env, resolve_gpus


def test_build_command_unsloth_defaults():
    cfg = Config()
    opts = LoadOptions(model="unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL", context_length=524288,
                       cache_type_k="q8_0", cache_type_v="q8_0", mtp=True, offload_engram=True)
    cmd = build_command(cfg, opts, 8888)
    assert cmd[:4] == ["unsloth", "run", "--model", "unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL"]
    s = " ".join(cmd)
    assert "-c 524288" in s and "-p 8888" in s and "-H 127.0.0.1" in s
    assert "--cache-type-k q8_0 --cache-type-v q8_0" in s
    assert "--spec-type draft-mtp" in s and "-ot per_layer_token_embd=CPU" in s
    assert cmd[-1] == "--disable-tools"
    assert "--parallel" not in s


def test_build_command_llama_server_local(tmp_path: Path):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"x")
    cfg = Config()
    cfg.engine.backend = "llama-server"
    cfg.engine.command = "llama-server"
    cfg.engine.api_key = "k"
    cfg.engine.extra_args = []
    cmd = build_command(cfg, LoadOptions(model=str(f), context_length=1000, parallel=4,
                                         n_cpu_moe=12, tensor_split="1,1"), 8889)
    assert cmd[:3] == ["llama-server", "-m", str(f)]
    assert "--api-key" in cmd and "--jinja" in cmd and "--parallel" in cmd
    s = " ".join(cmd)
    assert "--port 8889" in s and "--n-cpu-moe 12" in s and "--tensor-split 1,1" in s


def test_scan_groups_shards_and_skips_mmproj(tmp_path: Path):
    d = tmp_path / "Qwen4"
    d.mkdir()
    for i in (1, 2):
        (d / f"Qwen4-35B-A3B-UD-Q8_K_XL-0000{i}-of-00002.gguf").write_bytes(b"x" * 1000)
    (d / "mmproj-F16.gguf").write_bytes(b"x")
    (tmp_path / "small.gguf").write_bytes(b"x" * 10)
    models = scan_model_dirs([str(tmp_path), "Z:/does/not/exist"])
    names = [m.name for m in models]
    assert names == ["Qwen4-35B-A3B-UD-Q8_K_XL", "small"]
    q = models[0]
    assert q.shards == 2 and q.path.endswith("-00001-of-00002.gguf")
    assert resolve_model("qwen4", [str(tmp_path)]) == q.path
    assert resolve_model("unsloth/x-GGUF:Q4", [str(tmp_path)]) == "unsloth/x-GGUF:Q4"


def test_resolve_ambiguous(tmp_path: Path):
    (tmp_path / "qwen-a.gguf").write_bytes(b"x")
    (tmp_path / "qwen-b.gguf").write_bytes(b"x")
    with pytest.raises(ValueError):
        resolve_model("qwen", [str(tmp_path)])


def test_load_config(tmp_path: Path, monkeypatch):
    p = tmp_path / "c.toml"
    p.write_text('[engine]\nport = 9000\n[defaults]\ncontext_length = 1024\n'
                 '[models]\ndirs = ["D:\\\\Models"]\n[mcp]\nport = 9100\n')
    monkeypatch.setenv("UNSLOTH_API_KEY", "sk-unsloth-env")
    cfg = load_config(p)
    assert cfg.engine.port == 9000 and cfg.defaults.context_length == 1024
    assert cfg.model_dirs == ["D:\\Models"] and cfg.mcp.port == 9100
    assert cfg.engine.api_key == "sk-unsloth-env"
    p.write_text("[engine]\nbogus = 1\n")
    with pytest.raises(ValueError):
        load_config(p)


GPUS = [
    {"index": 0, "name": "NVIDIA GeForce RTX 4070"},
    {"index": 1, "name": "NVIDIA GeForce RTX 3090"},
    {"index": 2, "name": "NVIDIA GeForce RTX 3090"},
]


def test_resolve_gpus_by_name_excludes_4070():
    assert resolve_gpus(["3090"], GPUS) == [1, 2]
    assert resolve_gpus(["2"], None) == [2]
    assert resolve_gpus([], None) == []
    with pytest.raises(RuntimeError):
        resolve_gpus(["4090"], GPUS)
    with pytest.raises(RuntimeError):
        resolve_gpus(["3090"], None)


def test_build_env():
    env = build_env([1, 2])
    assert env["CUDA_VISIBLE_DEVICES"] == "1,2" and env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"


def test_presets_from_config_and_choice(tmp_path: Path):
    from unsloth_mcp.presets import choose_preset

    cfg = Config()
    assert list(cfg.presets) == ["full", "lean", "single"]  # built-in
    assert not cfg.presets["single"].auto  # per-card only: auto never picks it
    assert choose_preset(cfg, 47.5, 40)[0].name == "full"
    assert choose_preset(cfg, 40.0, 40)[0].name == "lean"
    assert choose_preset(cfg, 47.5, 10)[0].name == "lean"  # not enough RAM for full
    assert choose_preset(cfg, None, 40)[0].name == "lean"  # VRAM unknown

    p = tmp_path / "c.toml"
    p.write_text('[presets.big]\nmin_free_vram_gb = 40\ncontext_length = 1000\n'
                 '[presets.small]\nmin_free_vram_gb = 30\ncontext_length = 500\n'
                 '[defaults]\npreset = "small"\n')
    cfg = load_config(p)
    assert list(cfg.presets) == ["big", "small"]
    pick, why = choose_preset(cfg, 10, 10)
    assert pick.name == "small" and "no preset fits" in why
    # a preset marked auto = false is never the fallback either
    p.write_text('[presets.big]\nmin_free_vram_gb = 40\n[presets.card]\nauto = false\n'
                 'context_length = 500\n')
    cfg = load_config(p)
    assert not cfg.presets["card"].auto and choose_preset(cfg, 10, 10)[0].name == "big"
    p.write_text('[presets.x]\ncontext = 5\n')
    with pytest.raises(ValueError):
        load_config(p)
    p.write_text('[defaults]\npreset = "missing"\n')
    with pytest.raises(ValueError):
        load_config(p)


def test_panel_is_unsloth_in_light_dark_or_system():
    from unsloth_mcp.panel import _LOOKS, STATIC
    page, look, css = ((STATIC / f).read_text(encoding="utf-8") for f in ("panel.html", "look.js", "panel.css"))
    assert re.findall(r'name="look" value="([\w-]+)"', page) == ["unsloth-light", "unsloth-dark", "unsloth"]
    assert all(f'"{x}"' in look for x in _LOOKS)
    assert "[data-style=unsloth-light]" in css and "[data-style=unsloth-dark]" in css
    fonts = re.findall(r"url\((fonts/[^)]+)\)", css)
    assert fonts and all((STATIC / f).is_file() for f in fonts)
    assert not (STATIC / "brand").exists()  # Unsloth's logo is never shipped


def test_fetch_unsloth_logo(tmp_path, monkeypatch):
    import threading
    from http.server import HTTPServer, SimpleHTTPRequestHandler

    from unsloth_mcp import brand

    src = tmp_path / "src"
    for path in brand.FILES.values():
        (src / path).parent.mkdir(parents=True, exist_ok=True)
        (src / path).write_bytes(b"\x89PNG fake")

    class H(SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(src), **k)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("UNSLOTH_MCP_BRAND_DIR", str(tmp_path / "brand"))
    try:
        assert brand.brand_file("sticker-96.png") is None
        saved = brand.fetch(f"http://127.0.0.1:{srv.server_port}/")
    finally:
        srv.shutdown()
    assert sorted(p.name for p in saved) == sorted(brand.FILES)
    assert brand.brand_file("sticker-96.png") is not None
    assert brand.brand_file("../config.toml") is None


def test_gpu_colors_config(tmp_path: Path):
    from unsloth_mcp.config import gpu_color
    p = tmp_path / "c.toml"
    p.write_text('[mcp]\ngpu_colors = { "1" = "#ff8800", "02" = "#00AA00" }\n')
    cfg = load_config(p)
    assert cfg.mcp.gpu_colors == {"1": "#FF8800", "2": "#00AA00"}
    assert gpu_color(cfg, 2) == "#00AA00" and gpu_color(cfg, 0) is None
    assert Config().mcp.gpu_colors == {"0": "#22D3EE", "1": "#A78BFA", "2": "#F87171"}
    for bad in ('{ "1" = "red" }', '{ "a" = "#112233" }', '"#112233"'):
        p.write_text(f"[mcp]\ngpu_colors = {bad}\n")
        with pytest.raises(ValueError, match="gpu_colors"):
            load_config(p)


def _small(path: Path, gb: float) -> None:
    # a few KB standing for `gb`: real sizes would fill the CI disk (NTFS isn't sparse)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * int(gb * 100))


def test_resolve_skips_helpers_and_duplicate_copies(tmp_path: Path):
    # the layout `unsloth-mcp measure` found on the real PC (tiny stand-in files)
    from unsloth_mcp.models import resolve_model, scan_model_dirs
    files = {
        "Qwen4/dflash-Qwen4-35B-A3B-Q4_K_M.gguf": 0.24,
        "Qwen4/qwen4-35b-a3b-q4_K_M.gguf": 36.08,
        "Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q8_0.gguf": 2.01,
        "Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf": 30,
        "Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf": 29.99,
        "lmstudio-community/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q8_0.gguf": 2.01,
        "lmstudio-community/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf": 30,
        "lmstudio-community/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf": 29.99,
        "Qwen4- Uncensored/mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf": 2.02,
        "Qwen3.8-27B-GGUF/Qwen3.8-27B-DFlash-Q8_0.gguf": 1.91,
        "Qwen3.8-27B-GGUF/Qwen3.8-27B-Q8_0.gguf": 29.05,
    }
    for rel, gb in files.items():
        _small(tmp_path / rel, gb)
    dirs = [str(tmp_path)]
    helpers = {m.name for m in scan_model_dirs(dirs) if m.helper}
    assert helpers == {"dflash-Qwen4-35B-A3B-Q4_K_M", "mtp-Qwen4-35B-A3B-Q8_0",
                       "mtp-Qwen4-35B-A3B-Uncensored-Q8_0", "Qwen3.8-27B-DFlash-Q8_0"}
    q8 = str(tmp_path / "Qwen4-35B-A3B-GGUF" / "Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf")
    # the duplicate lmstudio-community copy no longer makes the exact name ambiguous
    assert resolve_model("Qwen4-35B-A3B-Q8_0", dirs) == q8
    assert resolve_model("Qwen3.8-27B", dirs).endswith("Qwen3.8-27B-Q8_0.gguf")  # DFlash skipped
    # Q4 and Q8 are genuinely different models: say which, with sizes and paths
    with pytest.raises(ValueError) as e:
        resolve_model("Qwen4-35B-A3B", dirs)
    msg = str(e.value)
    assert "matches 2 local models" in msg and "mtp-" not in msg and "dflash" not in msg
    assert "lmstudio-community" not in msg and "Qwen4-35B-A3B-Q8_0  (" in msg


def test_missing_shards_are_counted_and_refused(tmp_path: Path):
    d = tmp_path / "Qwen4"
    d.mkdir()
    _small(d / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00003.gguf", 10)
    _small(d / "Qwen4-35B-A3B-UD-Q4_K_XL-00003-of-00003.gguf", 10)  # 00002 never arrived
    _small(tmp_path / "Qwen3.8-27B-Q8_0.gguf", 29)
    dirs = [str(tmp_path)]
    by_name = {m.name: m for m in scan_model_dirs(dirs)}
    part = by_name["Qwen4-35B-A3B-UD-Q4_K_XL"]
    assert part.shards == 2 and part.missing_shards == 1
    assert part.path.endswith("-00001-of-00003.gguf")
    assert part.as_dict()["missing_shards"] == 1
    assert by_name["Qwen3.8-27B-Q8_0"].missing_shards == 0  # single file
    assert resolve_model("qwen3.8", dirs).endswith("Qwen3.8-27B-Q8_0.gguf")
    with pytest.raises(ValueError) as e:  # named exactly
        resolve_model("Qwen4-35B-A3B-UD-Q4_K_XL", dirs)
    msg = str(e.value)
    assert "missing" in msg and "Qwen4-35B-A3B-UD-Q4_K_XL" in msg
    with pytest.raises(ValueError, match="missing"):
        resolve_model("qwen4-35b-a3b-ud", dirs)  # matched by partial name


def test_panel_colours_are_saved_and_override_the_config(tmp_path, monkeypatch):
    from unsloth_mcp import config as c
    monkeypatch.setattr(c, "colors_path", lambda: tmp_path / "gpu_colors.json")
    stored = c.save_user_colors({"1": "#34d399"}, ["#34d399", "#34D399", "nope"], pulse=False)
    assert stored == {"colors": {"1": "#34D399"}, "saved": ["#34D399"], "pulse": False}
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('[mcp]\ngpu_colors = { "0" = "#22D3EE", "1" = "#A78BFA" }\n')
    cfg = c.load_config(cfg_file)
    assert cfg.mcp.gpu_colors == {"0": "#22D3EE", "1": "#34D399"} and cfg.mcp.pulse is False
    with pytest.raises(ValueError):
        c.save_user_colors({"1": "red"}, [])


def test_console_programs_open_no_window_on_windows(monkeypatch):
    """The tray runs the server without a console; nvidia-smi must not flash a window
    on every panel refresh (it did when run without CREATE_NO_WINDOW)."""
    import subprocess as sp

    from unsloth_mcp import supervisor

    seen = {}

    def fake_run(cmd, **kw):
        seen.update(kw)
        return sp.CompletedProcess(cmd, 0, stdout="0, NVIDIA GeForce RTX 3090, 300, 24576, 0, GPU-a, 00000000:01:00.0, 8\n")

    monkeypatch.setattr(supervisor.subprocess, "run", fake_run)
    monkeypatch.setattr(supervisor.sys, "platform", "win32")
    assert supervisor.list_gpus()[0]["link_width"] == 8
    assert seen["creationflags"] & supervisor.CREATE_NO_WINDOW
    monkeypatch.setattr(supervisor.sys, "platform", "linux")
    seen.clear()
    supervisor.list_gpus()
    assert "creationflags" not in seen
