"""The launcher's decisions, with a fake app instead of real installs.

launcher/selfcheck.py covers the same ground with real versions, packages and processes.
"""

import importlib.util
import json
import socket
import sys
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("launcher", ROOT / "launcher" / "launcher.py")
L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L)

FAKE = Path(__file__).with_name("fake_app.py")
OLD, NEW, NEWER = "a" * 40, "b" * 40, "c" * 40


class FakeLauncher(L.Launcher):
    behave: Path

    def app_command(self, sha, load):
        return [sys.executable, str(FAKE), str(self.behave), sha]

    def build(self, dest):
        (dest / "venv").mkdir()

    def preflight(self, sha):
        if (self.folder(sha) / "src" / "unreadable").exists():
            raise L.UpdateError("Setup of that version failed: bad import")


@pytest.fixture
def world(tmp_path, monkeypatch):
    """An install on OLD with NEW on offer, everything in tmp_path."""
    user = tmp_path / "user"
    (user / ".unsloth-mcp").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(user))
    monkeypatch.setenv("USERPROFILE", str(user))
    monkeypatch.delenv("UNSLOTH_MCP_CONFIG", raising=False)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        monkeypatch.setenv("FAKE_APP_PORT", str(s.getsockname()[1]))
    home, source = tmp_path / "app", tmp_path / "source"
    for sha in (OLD, NEW, NEWER):
        (source / sha).mkdir(parents=True)
        (source / sha / "pyproject.toml").write_text(f'[project]\nversion = "{sha[0]}"\n')
    behave = tmp_path / "behave.json"

    class World:
        app = home
        config = user / ".unsloth-mcp" / "config.toml"
        launcher = None

        def offer(self, sha):
            L.write_json(source / "HEAD.json", {"sha": sha, "title": sha[0]})

        def behave(self, **kinds):
            names = {"old": OLD, "new": NEW, "newer": NEWER}
            behave.write_text(json.dumps({names.get(k, k): v for k, v in kinds.items()}))

        def settings(self, **changes):
            L.write_json(home / "settings.json", {
                "source_dir": str(source), "trial_seconds": 5, "start_seconds": 6,
                "dialogs": False, **changes})

        def open(self):
            self.launcher = FakeLauncher(home)
            self.launcher.behave = behave
            return self.launcher

        def install(self, action=True):
            self.launcher._work(self.launcher.settings, action)
            return self.launcher.maybe_switch()

        breaks = staticmethod(lambda sha: (source / sha / "unreadable").touch())

    w = World()
    w.behave()
    w.settings()
    w.offer(OLD)
    w.config.write_text("before")
    la = w.open()
    la.prepare(L.source_for(la.settings), L.source_for(la.settings).latest())
    la.save(current=OLD)
    w.offer(NEW)
    yield w
    w.launcher.stop_app(5)


def start(w):
    w.launcher.start_app(OLD)
    assert w.launcher.wait_healthy(OLD, 15) == ""


def test_good_update_is_kept_and_can_be_undone(world):
    start(world)
    assert world.install()
    la = world.launcher
    assert la.state["current"] == NEW and la.state["previous"] == OLD and not la.state["pending"]
    assert la.state["last_result"]["ok"]
    assert la.healthy(NEW, full=True) == ""

    assert la.go_back()
    assert la.state["current"] == OLD and la.healthy(OLD) == ""
    world.settings(mode="auto")  # automatic updates must not bring it straight back
    la.settings = L.load_settings(world.app)
    world.install(action=False)
    assert la.state["current"] == OLD and "went back" in la.state["bad"][NEW]


@pytest.mark.parametrize("kind", ["exit", "silent", "fades"])
def test_bad_version_is_undone(world, kind):
    world.behave(new=kind)
    start(world)
    world.launcher.trial = trial_that_edits_settings(world)
    assert world.install()
    la = world.launcher
    assert la.state["current"] == OLD and not la.state.get("pending")
    assert not la.state["last_result"]["ok"] and NEW in la.state["bad"]
    assert la.healthy(OLD, full=True) == ""
    assert world.config.read_text() == "before"
    assert not la.installed(NEW)


def trial_that_edits_settings(w):
    real = w.launcher.trial

    def trial(*args):
        w.config.write_text("changed by the new version")
        return real(*args)
    return trial


def test_version_that_cannot_be_installed_changes_nothing(world):
    world.breaks(NEW)
    start(world)
    pid = world.launcher.app.pid
    assert world.install()
    la = world.launcher
    assert la.app.pid == pid and la.app.poll() is None  # never even restarted
    assert la.state["current"] == OLD and "Nothing was changed" in la.state["last_result"]["message"]


def test_automatic_waits_for_the_model_and_skips_bad_versions(world):
    world.settings(mode="auto")
    world.behave(loaded=[{"instance": "main"}])
    world.open()
    start(world)
    la = world.launcher
    world.install(action=False)
    assert la.state["current"] == OLD and la.ready["sha"] == NEW
    assert la.state["activity"]["step"].startswith("Waiting")
    world.behave()  # unloaded
    la.maybe_switch()
    assert la.state["current"] == NEW

    world.offer(NEWER)
    la.save(bad={NEWER: "It was undone."})
    world.install(action=False)
    assert la.state["current"] == NEW and la.ready is None


def test_automatic_waits_for_a_fine_tuning_request(world, monkeypatch):
    world.settings(mode="auto")
    la = world.open()
    start(world)
    with monkeypatch.context() as m:
        m.setattr(la, "probe", lambda: ("ours", {"asking": True}))
        world.install(action=False)
    assert la.state["current"] == OLD and la.ready["sha"] == NEW


def test_an_old_version_held_open_is_not_kept_as_installed(world, monkeypatch):
    la = world.launcher
    la.prepare(L.source_for(la.settings), {"sha": NEWER, "title": "c", "date": ""})
    monkeypatch.setattr(L.shutil, "rmtree", lambda *a, **k: None)  # Windows: a window still uses it
    la.prune()
    assert la.folder(NEWER).exists() and not la.installed(NEWER) and la.installed(OLD)


def test_the_window_opens_the_version_in_use(world, monkeypatch):
    started = []
    monkeypatch.setattr(L.subprocess, "Popen", lambda cmd, **kw: started.append((cmd, kw["env"])))
    world.settings(app_args=["--config", "my.toml", "--load"])
    assert world.open().open_window() == 0
    (cmd, env), = started
    assert cmd[1:] == ["-m", "unsloth_mcp.app_window", "--config", "my.toml"]
    assert OLD[:12] in cmd[0] and env["UNSLOTH_MCP_COMMIT"] == OLD
    assert world.launcher.home == world.app


def test_click_mode_only_reports(world):
    start(world)
    world.install(action=False)
    la = world.launcher
    assert la.state["available"]["sha"] == NEW
    assert la.state["current"] == OLD and not la.installed(NEW)


def test_interrupted_update_is_undone_and_twice_is_enough(world):
    la = world.launcher
    la.prepare(L.source_for(la.settings), L.source_for(la.settings).latest())
    for times in (1, 2):
        la.back_up(world.app / "backup")
        la.save(pending={"to": NEW, "from": OLD, "kind": "update", "loaded": [], "quit": False})
        world.config.write_text("half way")
        la = world.open()  # as after a power cut
        la.recover()
        assert la.state["current"] == OLD and la.state["pending"] is None
        assert world.config.read_text() == "before"
        assert (NEW in la.state["bad"]) == (times == 2)


def test_quitting_during_the_check_repeats_it_next_time(world):
    world.behave(new="quits")
    start(world)
    assert world.install() is False
    la = world.open()
    la.recover()
    assert la.state["pending"]["quit"] and la.state["current"] == OLD
    world.behave()
    assert la.finish(la.trial(NEW, []))
    assert la.state["current"] == NEW


def test_another_program_on_the_port_stops_the_update(world):
    start(world)
    la = world.launcher
    app, la.app = la.app, None
    L.write_json(world.app / "stop.json", {})
    app.wait(10)
    base = la.state["base"]
    (world.app / "health.json").unlink()

    class Other(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_error(404)

    server = HTTPServer(("127.0.0.1", int(base.rsplit(":", 1)[1])), Other)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        world.install()
        assert "using its port" in la.state["last_result"]["message"]
        assert la.state["current"] == OLD and not la.state.get("pending")
    finally:
        server.shutdown()
        server.server_close()


def test_only_one_launcher(world):
    assert world.launcher.only_one()
    other = FakeLauncher(world.app)
    assert not other.only_one()


def test_damaged_state_file_falls_back(world):
    world.launcher.state_path.write_text("{ cut off")
    assert world.open().state["current"] == OLD


def test_download_is_checked(tmp_path):
    def archive(entry, comment):
        path = tmp_path / f"{time.monotonic_ns()}.zip"
        with zipfile.ZipFile(path, "w") as z:
            z.comment = comment.encode()
            z.writestr(entry, "x")
        return path

    L.unpack(archive("top/src/a.py", NEW), NEW, tmp_path / "ok")
    assert (tmp_path / "ok" / "src" / "a.py").read_text() == "x"
    with pytest.raises(L.UpdateError, match="different version"):
        L.unpack(archive("top/a.py", OLD), NEW, tmp_path / "no")
    with pytest.raises(L.UpdateError, match="unsafe path"):
        L.unpack(archive("top/../../evil.py", NEW), NEW, tmp_path / "no")
    assert not (tmp_path.parent / "evil.py").exists()


def test_repo_and_branch_names():
    for repo, branch in (("a/b", "main"), ("walladanger/unsloth-mcp", "feat/x_1.2")):
        L.GitHub(repo, branch)
    for repo, branch in (("a", "main"), ("a/b/c", "main"), ("a/b", "../x"), ("a/b", "x?y"),
                         ("a/b", ""), ("a/b", "-x")):
        with pytest.raises(L.UpdateError):
            L.GitHub(repo, branch)
