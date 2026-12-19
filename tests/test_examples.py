"""The ready-made client files in examples/clients parse and point at the default ports."""

import json
import tomllib
from pathlib import Path

import pytest

CLIENTS = Path(__file__).resolve().parent.parent / "examples" / "clients"


@pytest.mark.parametrize("name", sorted(p.name for p in CLIENTS.glob("*.json")))
def test_json_examples_parse(name):
    json.loads((CLIENTS / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", sorted(p.name for p in CLIENTS.glob("*.toml")))
def test_toml_examples_parse(name):
    tomllib.loads((CLIENTS / name).read_text(encoding="utf-8"))


def test_addresses_match_defaults():
    from unsloth_mcp.config import Config

    cfg = Config()
    mcp_url = f"http://127.0.0.1:{cfg.mcp.port}/mcp"
    model_url = f"http://127.0.0.1:{cfg.engine.port}/v1"
    assert json.loads((CLIENTS / "claude_desktop_config.json").read_text())[
        "mcpServers"]["unsloth"]["args"][-1] == mcp_url
    assert tomllib.loads((CLIENTS / "codex.toml").read_text())["mcp_servers"]["unsloth"]["url"] == mcp_url
    prov = tomllib.loads((CLIENTS / "codex-unsloth.config.toml").read_text())
    assert prov["model_providers"]["unsloth"]["base_url"] == model_url
    oc = json.loads((CLIENTS / "opencode-provider.json").read_text())
    assert oc["providers"]["unsloth"]["settings"]["baseURL"] == model_url
    text = (CLIENTS / "ufo-mcp.yaml").read_text()
    assert f"port: {cfg.mcp.port}" in text and 'path: "/mcp"' in text


def test_ps1_launchers_use_engine_port():
    for name in ("claude-local.ps1", "codex-local.ps1"):
        text = (CLIENTS / name).read_text(encoding="utf-8")
        assert "[int]$Port = 8888" in text and "UNSLOTH_API_KEY" in text
