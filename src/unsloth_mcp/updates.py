"""The app's side of self-update: what to show, and how to ask the launcher for something.

launcher/launcher.py does the work (download, install, switch, roll back) from outside the
version folders. The two talk through small files in the launcher's folder. A copy started by
hand, without the launcher, simply has no updates. See docs/updates.md.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

from . import __version__

REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9._-]+$")
BRANCH = re.compile(r"^(?!.*(\.\.|//))[A-Za-z0-9][A-Za-z0-9._/-]*$")
ACTIONS = {"check", "install", "back"}


def app_home() -> Path | None:
    """The launcher's folder, or None when the launcher didn't start this copy."""
    home = os.environ.get("UNSLOTH_MCP_APP_HOME")
    return Path(home) if home and os.environ.get("UNSLOTH_MCP_COMMIT") else None


def commit() -> str:
    return os.environ.get("UNSLOTH_MCP_COMMIT", "") if app_home() else ""


def _read(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # Windows: the launcher is reading it right now
            if attempt == 19:
                raise
            time.sleep(0.05)


def _version(home: Path, sha: str | None) -> dict[str, Any] | None:
    if not sha:
        return None
    meta = _read(home / "versions" / sha[:12] / "installed.json")
    return {"commit": sha, "version": meta.get("version"), "title": meta.get("title", ""),
            "date": meta.get("date", "")} if meta else None


def status() -> dict[str, Any]:
    """Everything the panel shows about updates."""
    home = app_home()
    out: dict[str, Any] = {"managed": home is not None, "version": __version__,
                           "commit": commit(), "pid": os.getpid()}
    if home is None:
        return out
    state, settings = _read(home / "state.json"), _read(home / "settings.json")
    available = state.get("available")
    if available and available.get("sha") == commit():  # just installed, and not checked since
        available = None
    return {**out, "app_home": str(home),
            "repo": settings.get("repo"), "branch": settings.get("branch"),
            "mode": settings.get("mode", "click"), "test": bool(settings.get("test")),
            "current": _version(home, commit()),
            "previous": _version(home, state.get("previous")),
            "available": available,
            "skipped": (state.get("bad") or {}).get((available or {}).get("sha")),
            "activity": state.get("activity"), "checking_update": bool(state.get("pending")),
            "last_check": state.get("last_check"), "last_error": state.get("last_error") or "",
            "last_result": state.get("last_result")}


def _home() -> Path:
    home = app_home()
    if home is None:
        raise RuntimeError("This copy wasn't installed with scripts/install.ps1, so it can't "
                           "update itself.")
    return home


def request(action: str) -> None:
    """Ask the launcher to check, install or go back. It picks this up within a second."""
    if action not in ACTIONS:
        raise ValueError(f"Unknown action '{action}'.")
    home = _home()
    if _read(home / "state.json").get("pending"):
        raise RuntimeError("An update is still being checked. Wait until it finishes.")
    _write(home / "request.json", {"action": action, "time": time.time()})


def save_settings(repo: str, branch: str, mode: str) -> None:
    home = _home()
    if not isinstance(repo, str) or not REPO.match(repo):
        raise ValueError("The repo must look like owner/name.")
    if not isinstance(branch, str) or not BRANCH.match(branch):
        raise ValueError("That isn't a valid branch name.")
    if mode not in ("click", "auto"):
        raise ValueError("mode must be click or auto.")
    old = _read(home / "settings.json")
    _write(home / "settings.json", {**old, "repo": repo, "branch": branch, "mode": mode})
    request("check")


# ---- used by the tray and the app window --------------------------------------------------------------------

def heartbeat(base: str) -> None:
    """Tell the launcher that the tray icon is up and which address the server has."""
    if home := app_home():
        _write(home / "health.json", {"commit": commit(), "visible": True, "base": base,
                                      "pid": os.getpid(), "time": time.time()})


def launcher_command() -> list[str] | None:
    """What starts this install when nothing is running, or None for a copy without the launcher."""
    home = app_home()
    if home is None:
        return None
    # the Python the versions are made with, not this version's own: an update must be able to remove that
    python = Path(getattr(sys, "_base_executable", None) or sys.executable)
    if sys.platform == "win32":
        python = python.with_name("pythonw.exe")
    return [str(python), str(home / "launcher" / "launcher.py")]


def stop_requested() -> bool:
    home = app_home()
    return home is not None and (home / "stop.json").exists()


def news() -> list[tuple[str, str]]:
    """Notices (title, message) the user hasn't seen yet. Each is returned once."""
    home = app_home()
    if home is None:
        return []
    st, seen = status(), _read(home / "seen.json")
    now, out = dict(seen), []
    if (r := st["last_result"]) and r.get("time") != seen.get("result"):
        now["result"] = r.get("time")
        out.append(("unsloth-mcp updated" if r.get("ok") else "unsloth-mcp update", r["message"]))
    a = st["available"]
    if a and st["mode"] == "click" and not st["skipped"] and a["sha"] != seen.get("available"):
        now["available"] = a["sha"]
        out.append(("unsloth-mcp update available", a.get("title") or a["sha"][:7]))
    if now != seen:
        _write(home / "seen.json", now)
    return out
