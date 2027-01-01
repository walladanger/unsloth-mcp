"""The app's side of updates: the panel's route and the notices."""

import json

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from unsloth_mcp import updates
from unsloth_mcp.config import Config
from unsloth_mcp.panel import add_panel_routes
from unsloth_mcp.server import Controller

SHA, NEW = "a" * 40, "b" * 40


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MCP_APP_HOME", str(tmp_path))
    monkeypatch.setenv("UNSLOTH_MCP_COMMIT", SHA)
    (tmp_path / "settings.json").write_text(json.dumps(
        {"repo": "a/b", "branch": "main", "mode": "click", "app_args": ["--load"]}))
    return tmp_path


def client(host="127.0.0.1") -> TestClient:
    routes = []

    class Mcp:  # collects the panel's routes the way MCPServer.custom_route does
        def custom_route(self, path, methods, include_in_schema):
            from starlette.routing import Route
            return lambda fn: routes.append(Route(path, fn, methods=methods)) or fn

    add_panel_routes(Mcp(), Controller(Config()))
    return TestClient(Starlette(routes=routes), base_url="http://127.0.0.1:8765",
                      client=(host, 50000))


def test_the_version_in_use_is_not_offered(home):
    """Right after an update, the last check still names the version that was just installed."""
    def offered(sha):
        (home / "state.json").write_text(json.dumps({"available": {"sha": sha, "title": "Better"}}))
        return updates.status()["available"]

    assert offered(SHA) is None
    assert offered(NEW)["sha"] == NEW


PANEL = {"Origin": "http://127.0.0.1:8765"}


def test_the_panel_can_ask_for_an_update(home):
    c = client()
    st = c.get("/api/update").json()
    assert st["managed"] and st["commit"] == SHA and st["loaded"] == [] and st["busy"] is False
    assert c.post("/api/update", json={"action": "install"}, headers=PANEL).status_code == 200
    assert json.loads((home / "request.json").read_text())["action"] == "install"

    body = {"repo": "c/d", "branch": "stable", "mode": "auto"}
    assert c.post("/api/update", json=body, headers=PANEL).status_code == 200
    saved = json.loads((home / "settings.json").read_text())
    assert saved == {**body, "app_args": ["--load"]}  # the rest is kept


@pytest.mark.parametrize("body", [{"action": "run"}, {"repo": "a", "branch": "x", "mode": "auto"},
                                  {"repo": "a/b", "branch": "../x", "mode": "auto"},
                                  {"repo": "a/b", "branch": "x", "mode": "always"}])
def test_bad_requests(home, body):
    assert client().post("/api/update", json=body, headers=PANEL).status_code == 400
    assert not (home / "request.json").exists()


def test_only_the_panel_on_this_pc_can_update(home):
    ask = {"json": {"action": "install"}}
    assert client().post("/api/update", **ask).status_code == 403  # not from a page
    assert client().post("/api/update", headers={"Origin": "http://evil.test"}, **ask).status_code == 403
    lan = client("192.168.1.9")
    assert lan.post("/api/update", headers=PANEL, **ask).status_code == 403
    assert lan.get("/api/update").status_code == 403
    assert client().get("/api/update", headers={"Host": "evil.test"}).status_code == 403
    assert not (home / "request.json").exists()


def test_a_copy_installed_by_hand(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MCP_APP_HOME", raising=False)
    assert client().get("/api/update").json()["managed"] is False
    r = client().post("/api/update", json={"action": "install"}, headers=PANEL)
    assert r.status_code == 400 and "install.ps1" in r.json()["error"]
    assert updates.news() == [] and not updates.stop_requested()


def test_nothing_is_accepted_while_a_version_is_checked(home):
    (home / "state.json").write_text(json.dumps({"pending": {"to": NEW}}))
    with pytest.raises(RuntimeError, match="still being checked"):
        updates.request("back")


def test_notices_come_once(home):
    (home / "state.json").write_text(json.dumps({
        "available": {"sha": NEW, "title": "Better"},
        "last_result": {"ok": False, "message": "It was undone.", "time": 5}}))
    assert updates.news() == [("unsloth-mcp update", "It was undone."),
                              ("unsloth-mcp update available", "Better")]
    assert updates.news() == []
