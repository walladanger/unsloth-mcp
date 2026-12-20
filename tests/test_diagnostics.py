import json
import os
import subprocess
import sys
from contextlib import closing

from unsloth_mcp import diagnostics as diag


def test_failed_boot(tmp_path):
    config = tmp_path / "broken.toml"
    config.write_text('api_key = "SECRET\n', encoding="utf8")
    env = dict(os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path))
    r = subprocess.run([sys.executable, "-m", "unsloth_mcp", "--config", str(config), "--stdio"],
                       capture_output=True, env=env, timeout=30)
    assert r.returncode and not r.stdout
    data = (tmp_path / ".unsloth-mcp/diagnostics/server.jsonl").read_text()
    assert "SECRET" not in data
    events = [json.loads(line) for line in data.splitlines()]
    assert [e["event"] for e in events] == ["startup", "config.start", "config.failed", "crash"]
    assert events[1]["operation"] == events[2]["operation"]
    assert events[2]["error"] == "TOMLDecodeError"


def test_rotation_and_redaction(tmp_path, monkeypatch):
    path = tmp_path / "test.jsonl"
    with closing(diag._Sink(path, maxBytes=500, backupCount=2)) as sink:
        monkeypatch.setattr(diag, "_sink", sink)
        try:
            for _ in range(330):
                diag.event("test", prompt="SECRET")
            try:
                with diag.span("test"):
                    raise ValueError("SECRET")
            except ValueError:
                pass
            assert len(diag.snapshot(999)["events"]) == 300
            assert diag.snapshot(1)["events"][0]["error"] == "ValueError"
        finally:
            sink.close()
    assert len(list(tmp_path.iterdir())) == 3
    assert all("SECRET" not in f.read_text() for f in tmp_path.iterdir())
