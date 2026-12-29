"""Starts unsloth-mcp, installs its updates and goes back to the last good version.

    python launcher.py                    run the installed version (Windows does this at sign-in)
    python launcher.py install [...]      first install, or repair (scripts/install.ps1 calls this)
    python launcher.py back               go back to the previous version
    python launcher.py app                open the control panel in its own window

Every version lives in its own folder with its own packages, so an update never touches the
version that is running. This file is copied outside those folders and updates never replace
it. It uses only Python's standard library: it has to work when the version it starts doesn't.
See docs/updates.md.

    ~/.unsloth-mcp-app/          (or UNSLOTH_MCP_APP_HOME)
      launcher/launcher.py       this file
      versions/<commit>/         src/, venv/ and installed.json
      settings.json              repo, branch, click or auto (the control panel writes it)
      state.json                 current and previous version, an unfinished update, results
      request.json, stop.json, health.json, app.json     messages between the app and this file
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import tomllib
import traceback
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

WINDOWS = sys.platform == "win32"
NO_WINDOW = {"creationflags": 0x08000000} if WINDOWS else {}
SHA = re.compile(r"^[0-9a-f]{40}$")
REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9._-]+$")
BRANCH = re.compile(r"^(?!.*(\.\.|//))[A-Za-z0-9][A-Za-z0-9._/-]*$")
MAX_ZIP = 200 * 1024 * 1024

DEFAULTS = {
    "repo": "walladanger/unsloth-mcp",
    "branch": "stable",
    "mode": "click",          # "click": install when asked; "auto": install when nothing is in use
    "check_hours": 6,
    "trial_seconds": 120,     # how long a new version must stay healthy before it is kept
    "start_seconds": 120,     # how long it may take to come up
    "app_args": [],           # extra arguments for the tray, e.g. ["--load"]
    "test": False,            # a test install: stand-in engine, no GPU or model needed
    "dialogs": True,          # Windows message boxes when nothing else can show an error
    "source_dir": "",         # built-in check only: take versions from a folder, not GitHub
}


class UpdateError(Exception):
    """A reason the user can read."""


# ---- files -------------------------------------------------------------------------------

def default_home() -> Path:
    # Not %LOCALAPPDATA%: Python from the Microsoft Store gets a private copy of that folder.
    return Path(os.environ.get("UNSLOTH_MCP_APP_HOME") or Path.home() / ".unsloth-mcp-app")


def read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def write_json(path: Path, data: dict) -> None:
    """Replace the file in one step, so a power cut leaves the old or the new one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # Windows: someone is reading it right now
            if attempt == 19:
                raise
            time.sleep(0.05)


def remove(path: Path) -> None:
    for _ in range(20):
        try:
            path.unlink(missing_ok=True)
            return
        except PermissionError:
            time.sleep(0.05)


def load_settings(home: Path) -> dict:
    raw = read_json(home / "settings.json")
    out = {**DEFAULTS, **{k: v for k, v in raw.items() if k in DEFAULTS}}
    if not REPO.match(str(out["repo"])) or not BRANCH.match(str(out["branch"])):
        out.update(repo=DEFAULTS["repo"], branch=DEFAULTS["branch"])
    return out


def settings_files(app_args: list[str]) -> list[Path]:
    """The app's own settings: what a rollback puts back. Logs and results are left alone."""
    folder = Path.home() / ".unsloth-mcp"
    files = sorted(p for ext in ("*.toml", "*.json") for p in folder.glob(ext)
                   if not p.name.startswith("measure-"))
    if config := config_arg(app_args):
        files.append(Path(config))
    return list(dict.fromkeys(p for p in files if p.is_file()))


def config_arg(app_args: list[str]) -> str:
    if "--config" in app_args[:-1]:
        return app_args[app_args.index("--config") + 1]
    return os.environ.get("UNSLOTH_MCP_CONFIG", "")


# ---- where versions come from ------------------------------------------------------------

def _get(url: str, accept: str = "*/*", timeout: float = 30):
    req = urllib.request.Request(url, headers={"User-Agent": "unsloth-mcp-updater",
                                               "Accept": accept})
    return urllib.request.urlopen(req, timeout=timeout)  # noqa: S310  https URLs built below


class GitHub:
    def __init__(self, repo: str, branch: str):
        if not REPO.match(repo) or not BRANCH.match(branch):
            raise UpdateError("The repo must look like owner/name, and the branch like main.")
        self.repo, self.branch = repo, branch

    def latest(self) -> dict:
        try:
            with _get(f"https://api.github.com/repos/{self.repo}/commits/{self.branch}",
                      "application/vnd.github+json") as r:
                data = json.load(r)
        except urllib.error.HTTPError as exc:
            if exc.code in (404, 422):
                raise UpdateError(f"GitHub has no branch '{self.branch}' in {self.repo} "
                                  "(or the repo is private).") from exc
            if exc.code in (403, 429):
                raise UpdateError("GitHub is limiting requests. Try again in an hour.") from exc
            raise UpdateError(f"GitHub answered with error {exc.code}.") from exc
        except (OSError, ValueError) as exc:
            raise UpdateError(f"Couldn't reach GitHub ({exc}).") from exc
        sha = str(data.get("sha", ""))
        if not SHA.match(sha):
            raise UpdateError("GitHub gave an unexpected answer.")
        commit = data.get("commit") or {}
        return {"sha": sha, "title": str(commit.get("message", "")).split("\n")[0][:120],
                "date": str((commit.get("committer") or {}).get("date", ""))}

    def fetch(self, sha: str, dest: Path) -> None:
        archive = dest.with_suffix(".zip")
        try:
            with _get(f"https://codeload.github.com/{self.repo}/zip/{sha}", timeout=60) as r, \
                    archive.open("wb") as f:
                size = 0
                while chunk := r.read(1 << 20):
                    size += len(chunk)
                    if size > MAX_ZIP:
                        raise UpdateError("The download is far larger than unsloth-mcp should be.")
                    f.write(chunk)
            unpack(archive, sha, dest)
        except (OSError, zipfile.BadZipFile) as exc:
            raise UpdateError(f"The download failed ({exc}).") from exc
        finally:
            remove(archive)


def unpack(archive: Path, sha: str, dest: Path) -> None:
    """GitHub's zip has one top folder and names its commit in the zip comment."""
    with zipfile.ZipFile(archive) as z:
        comment = z.comment.decode("ascii", "replace").strip()
        if SHA.match(comment) and comment != sha:
            raise UpdateError("The download is for a different version.")
        for info in z.infolist():
            parts = info.filename.split("/")[1:]
            if info.is_dir() or not any(parts):
                continue
            target = dest.joinpath(*parts)
            if dest.resolve() not in target.resolve().parents:
                raise UpdateError("The download contains an unsafe path.")
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)


class Folder:
    """Versions from a local folder: HEAD.json names one, <sha>/ holds it (built-in check)."""

    def __init__(self, path: str):
        self.path = Path(path)

    def latest(self) -> dict:
        head = read_json(self.path / "HEAD.json")
        if not SHA.match(str(head.get("sha", ""))):
            raise UpdateError("No version in the test folder.")
        return {"sha": head["sha"], "title": head.get("title", ""), "date": ""}

    def fetch(self, sha: str, dest: Path) -> None:
        shutil.copytree(self.path / sha, dest)


def source_for(settings: dict):
    if settings["source_dir"]:
        return Folder(settings["source_dir"])
    return GitHub(settings["repo"], settings["branch"])


# ---- processes ---------------------------------------------------------------------------

def base_python(windowless: bool = False) -> str:
    exe = Path(getattr(sys, "_base_executable", None) or sys.executable)
    if WINDOWS:
        exe = exe.with_name("pythonw.exe" if windowless else "python.exe")
    return str(exe)


def kill_tree(pid: int) -> None:
    if WINDOWS:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, check=False, **NO_WINDOW)
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pid, sig)  # start_app makes the app its own process group
        except (ProcessLookupError, PermissionError):
            try:
                os.kill(pid, sig)
            except (ProcessLookupError, PermissionError):
                return
        time.sleep(1)


def ask_yes_no(text: str) -> bool:
    import ctypes
    return ctypes.windll.user32.MessageBoxW(None, text, "unsloth-mcp", 0x04 | 0x30) == 6


def tell(text: str) -> None:
    import ctypes
    ctypes.windll.user32.MessageBoxW(None, text, "unsloth-mcp", 0x30)


# ---- the launcher ------------------------------------------------------------------------

class Launcher:
    def __init__(self, home: Path):
        self.home = home
        self.versions = home / "versions"
        self.state_path = home / "state.json"
        self.settings = load_settings(home)
        self.lock = threading.RLock()
        self.state = read_json(self.state_path) or read_json(home / "state.bak.json")
        self.app: subprocess.Popen | None = None
        self.app_log = None
        self.started_at = 0.0
        self.worker: threading.Thread | None = None
        self.ready: dict | None = None  # an installed version waiting for the switch
        self.next_check = time.monotonic() + 20
        self._lock_file = None

    # ---- small helpers ---------------------------------------------------------------
    def log(self, text: str) -> None:
        path = self.home / "launcher.log"
        try:
            if path.exists() and path.stat().st_size > 1_000_000:
                os.replace(path, self.home / "launcher.old.log")
            with path.open("a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")
        except OSError:
            pass

    def save(self, **changes) -> None:
        with self.lock:
            self.state.update(changes)
            write_json(self.state_path, self.state)
            write_json(self.home / "state.bak.json", self.state)

    def result(self, ok: bool, message: str) -> None:
        self.log(message)
        self.save(last_result={"ok": ok, "message": message, "time": time.time()})

    def folder(self, sha: str) -> Path:
        return self.versions / sha[:12]

    def installed(self, sha: str | None) -> bool:
        return bool(sha) and (self.folder(sha) / "installed.json").is_file()

    def name(self, sha: str) -> str:
        v = read_json(self.folder(sha) / "installed.json").get("version")
        return f"{v} ({sha[:7]})" if v else sha[:7]

    def venv_python(self, sha: str, windowless: bool = False) -> Path:
        venv = self.folder(sha) / "venv"
        if WINDOWS:
            return venv / "Scripts" / ("pythonw.exe" if windowless else "python.exe")
        return venv / "bin" / "python"

    # ---- install a version beside the others ------------------------------------------
    def prepare(self, source, meta: dict) -> None:
        """Download and install one version. The running version is not touched."""
        sha = meta["sha"]
        dest = self.folder(sha)
        if not self.installed(sha):
            shutil.rmtree(dest, ignore_errors=True)
            if dest.exists():
                raise UpdateError(f"Couldn't clear an unfinished download in {dest}.")
            dest.mkdir(parents=True)
            try:
                self.step("Downloading", sha)
                source.fetch(sha, dest / "src")
                self.step("Installing", sha)
                self.build(dest)
                with (dest / "src" / "pyproject.toml").open("rb") as f:
                    version = str(tomllib.load(f)["project"]["version"])
            except (OSError, KeyError, ValueError) as exc:
                shutil.rmtree(dest, ignore_errors=True)
                raise UpdateError(f"That version couldn't be installed ({exc}).") from exc
            except UpdateError:
                shutil.rmtree(dest, ignore_errors=True)
                raise
            write_json(dest / "installed.json", {**meta, "version": version,
                                                 "installed_at": time.time()})
        self.preflight(sha)

    def build(self, dest: Path) -> None:
        self.command([base_python(), "-m", "venv", str(dest / "venv")], 300)
        python = dest / "venv" / ("Scripts/python.exe" if WINDOWS else "bin/python")
        extra = "[app]" if WINDOWS else ""  # the panel's own window
        self.command([str(python), "-m", "pip", "install", "--no-input",
                      "--disable-pip-version-check", f"{dest / 'src'}{extra}"], 1800)

    def preflight(self, sha: str) -> None:
        """Catch a version that can't be imported, or can't read the settings, early."""
        self.command([str(self.venv_python(sha)), "-c",
                      "import sys, unsloth_mcp.server, unsloth_mcp.tray, unsloth_mcp.updates\n"
                      "from unsloth_mcp.config import load_config\n"
                      "load_config(sys.argv[1] or None)",
                      config_arg(self.settings["app_args"])], 120)

    def command(self, cmd: list[str], timeout: float) -> None:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                               errors="replace", timeout=timeout, stdin=subprocess.DEVNULL,
                               cwd=self.home, check=False, **NO_WINDOW)
        except subprocess.TimeoutExpired as exc:
            raise UpdateError("Installing took too long and was stopped.") from exc
        if r.returncode:
            out = (r.stderr.strip() or r.stdout.strip())
            self.log(f"command failed ({r.returncode}): {cmd}\n{out[-4000:]}")
            last = out.splitlines()[-1][:200] if out else f"code {r.returncode}"
            raise UpdateError(f"Setup of that version failed: {last}")

    def step(self, text: str | None, sha: str | None = None) -> None:
        self.save(activity={"step": text, "sha": sha} if text else None)

    def prune(self) -> None:
        with self.lock:
            pending = (self.state.get("pending") or {}).get("to")
            keep = {self.folder(s).name for s in
                    (self.state.get("current"), self.state.get("previous"), pending) if s}
            if self.ready:
                keep.add(self.folder(self.ready["sha"]).name)
        for d in self.versions.iterdir() if self.versions.is_dir() else ():
            if d.name not in keep:
                # an open window can still hold files here: a folder cut in half must not count as installed
                remove(d / "installed.json")
                shutil.rmtree(d, ignore_errors=True)

    # ---- run the app ------------------------------------------------------------------
    def app_command(self, sha: str, load: bool) -> list[str]:
        args = [a for a in self.settings["app_args"] if load or a != "--load"]
        return [str(self.venv_python(sha, windowless=True)), "-m", "unsloth_mcp.tray", *args]

    def app_env(self, sha: str) -> dict[str, str]:
        return dict(os.environ, UNSLOTH_MCP_APP_HOME=str(self.home), UNSLOTH_MCP_COMMIT=sha)

    def open_window(self) -> int:
        """Open the control panel's window. It starts this launcher if nothing is running."""
        sha = self.state.get("current")
        if not self.installed(sha):
            return 1
        config = config_arg(self.settings["app_args"])
        subprocess.Popen([str(self.venv_python(sha, windowless=True)), "-m", "unsloth_mcp.app_window",
                          *(["--config", config] if config else [])], stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=self.app_env(sha),
                         cwd=self.home, **NO_WINDOW)
        return 0

    def start_app(self, sha: str, load: bool = True) -> None:
        for name in ("health.json", "stop.json"):
            remove(self.home / name)
        self.close_log()
        self.app_log = (self.home / "app.log").open("wb")
        kwargs = dict(NO_WINDOW) if WINDOWS else {"start_new_session": True}
        self.app = subprocess.Popen(self.app_command(sha, load), stdin=subprocess.DEVNULL,
                                    stdout=self.app_log, stderr=subprocess.STDOUT, env=self.app_env(sha),
                                    cwd=self.home, **kwargs)
        self.started_at = time.monotonic()
        write_json(self.home / "app.json", {"pid": self.app.pid, "sha": sha})
        self.log(f"started {sha[:12]} (process {self.app.pid})")

    def close_log(self) -> None:
        if self.app_log:
            self.app_log.close()
            self.app_log = None

    def stop_app(self, grace: float = 60) -> None:
        """Ask the tray to quit, which unloads the models; then make sure it is gone."""
        app, self.app = self.app, None
        if app is not None and app.poll() is None:
            write_json(self.home / "stop.json", {"time": time.time()})
            try:
                app.wait(grace)
            except subprocess.TimeoutExpired:
                self.log("the app didn't quit in time; stopping it")
        if app is not None:
            kill_tree(app.pid) if app.poll() is None else None
            try:
                app.wait(15)
            except subprocess.TimeoutExpired:
                self.log("the app is still running")
        self.stop_server()
        self.close_log()
        for name in ("stop.json", "health.json"):
            remove(self.home / name)

    def stop_server(self) -> None:
        """A server this launcher's versions started can outlive a crashed tray."""
        kind, info = self.probe()
        if kind == "ours":
            self.log("stopping a server its tray left behind")
            kill_tree(int(info["pid"]))
            time.sleep(1)

    # ---- is it healthy? ----------------------------------------------------------------
    def health(self) -> dict:
        return read_json(self.home / "health.json")

    def base_url(self) -> str:
        return str(self.health().get("base") or self.state.get("base") or "")

    def probe(self) -> tuple[str, dict]:
        """("down" | "ours" | "other", what the server says about itself)."""
        base = self.base_url()
        if not base.startswith("http://"):
            return "down", {}
        try:
            with _get(f"{base}/api/update", timeout=10) as r:
                info = json.load(r)
        except urllib.error.HTTPError:
            return "other", {}  # something answers there, but not a version with updates
        except OSError:
            return "down", {}
        except ValueError:
            return "other", {}
        ours = isinstance(info, dict) and info.get("app_home") == str(self.home)
        return ("ours", info) if ours else ("other", {})

    def healthy(self, sha: str, full: bool = False) -> str:
        """Empty when the tray, server and panel all work; otherwise what is wrong."""
        h = self.health()
        if h.get("commit") != sha or not h.get("visible"):
            return "its tray icon didn't appear"
        if time.time() - float(h.get("time", 0)) > 30:
            return "its tray icon stopped responding"
        kind, info = self.probe()
        if kind == "other":
            return "another program is using its port"
        if kind == "down":
            return "its server isn't answering"
        if info.get("commit") != sha:
            return "an older server is still running"
        base = self.base_url()
        try:
            with _get(f"{base}/", timeout=10) as r:
                if b"<html" not in r.read(4096):
                    return "its control panel didn't open"
        except OSError:
            return "its control panel didn't open"
        if full and not self.mcp_answers(base):
            return "apps can't connect to it"
        return ""

    @staticmethod
    def mcp_answers(base: str) -> bool:
        body = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "unsloth-mcp-launcher", "version": "1"}}}
        req = urllib.request.Request(  # noqa: S310  local http
            f"{base}/mcp", data=json.dumps(body).encode(), method="POST",
            headers={"Content-Type": "application/json",
                     "Accept": "application/json, text/event-stream"})
        try:
            with urllib.request.urlopen(req, timeout=15) as r:  # noqa: S310
                return r.status == 200 and b"serverInfo" in r.read(65536)
        except OSError:
            return False

    def wait_healthy(self, sha: str, timeout: float) -> str:
        why = "it didn't start"
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.app is None or self.app.poll() is not None:
                return "it closed while starting"
            why = self.healthy(sha, full=True)
            if not why:
                self.save(base=self.base_url())
                return ""
            time.sleep(1)
        return why

    def reload_models(self, loaded: list[dict]) -> None:
        for body in loaded:
            try:
                req = urllib.request.Request(  # noqa: S310  local http
                    f"{self.base_url()}/api/load", method="POST",
                    data=json.dumps({**body, "wait_seconds": 0}).encode(),
                    headers={"Content-Type": "application/json"})
                urllib.request.urlopen(req, timeout=120).close()  # noqa: S310
            except OSError as exc:
                self.log(f"couldn't reload {body.get('instance')}: {exc}")

    # ---- switch versions, and back ------------------------------------------------------
    def switch(self, to: str, kind: str) -> bool:
        """Move to another installed version. False when the user quit meanwhile."""
        current = self.state["current"]
        where, info = self.probe()
        if where == "other":
            self.result(False, "Couldn't update: another copy of unsloth-mcp, or another "
                               "program, is using its port. Close it and try again.")
            self.step(None)
            return True
        loaded = info.get("loaded") or []
        self.step("Switching", to)
        self.stop_app()
        backup = self.home / "backup"
        self.back_up(backup)
        self.save(pending={"to": to, "from": current, "kind": kind, "loaded": loaded,
                           "quit": False})
        return self.finish(self.trial(to, loaded))

    def trial(self, to: str, loaded: list[dict]) -> tuple[str, str]:
        """("ok" | "failed" | "quit", why)."""
        try:
            self.start_app(to, load=False)
        except OSError as exc:
            return "failed", f"it couldn't be started ({exc})"
        self.step("Checking the new version", to)
        why = self.wait_healthy(to, self.settings["start_seconds"])
        if why:
            time.sleep(3)  # Windows is perhaps shutting down: then this process ends here too
            return "failed", why
        self.reload_models(loaded)
        misses = 0
        end = time.monotonic() + self.settings["trial_seconds"]
        while time.monotonic() < end:
            code = self.app.poll()
            if code == 0:
                return "quit", ""
            if code is not None:
                time.sleep(3)
                return "failed", "it crashed"
            why = self.healthy(to)
            misses = misses + 1 if why else 0
            if misses >= 3:
                return "failed", why
            time.sleep(2)
        why = self.healthy(to, full=True)
        return ("failed", why) if why else ("ok", "")

    def finish(self, outcome: tuple[str, str]) -> bool:
        verdict, why = outcome
        p = self.state["pending"]
        to, old, back = p["to"], p["from"], p["kind"] == "back"
        if verdict == "quit":  # quitting says nothing about the version: check it next time
            self.save(pending={**p, "quit": True}, activity=None)
            return False
        bad = dict(self.state.get("bad") or {})
        if verdict == "ok":
            bad.pop(to, None)
            if back:
                bad[old] = "You went back from this version."
            self.save(current=to, previous=old, pending=None, activity=None, bad=bad)
            self.result(True, f"{'Went back' if back else 'Updated'} to {self.name(to)}.")
            self.prune()
            return True
        name = self.name(to)
        self.log(f"{to[:12]} failed: {why}; going back to {old[:12]}")
        self.step("Going back", old)
        self.stop_app(grace=20)
        self.undo(bad={**bad, to: f"It was undone because {why}."})
        self.start_app(old, load=False)
        again = self.wait_healthy(old, self.settings["start_seconds"])
        self.result(False, f"{name} was undone because {why}. "
                    + (f"{self.name(old)} is running again." if not again else
                       f"{self.name(old)} was restored, but {again}."))
        self.step(None)
        if not again:
            self.reload_models(p["loaded"])
        self.prune()
        return True

    def back_up(self, backup: Path) -> None:
        shutil.rmtree(backup, ignore_errors=True)
        backup.mkdir(parents=True, exist_ok=True)
        files = {}
        for n, src in enumerate(settings_files(self.settings["app_args"])):
            shutil.copy2(src, backup / f"{n}-{src.name}")
            files[f"{n}-{src.name}"] = str(src)
        write_json(backup / "files.json", files)

    def undo(self, **changes) -> None:
        """Put the settings back, then forget the unfinished update. Safe to repeat."""
        backup = self.home / "backup"
        for name, target in read_json(backup / "files.json").items():
            try:
                shutil.copy2(backup / name, target)
            except OSError as exc:
                self.log(f"couldn't restore {target}: {exc}")
        self.save(pending=None, **changes)

    def recover(self) -> None:
        """At start: an update that never finished (power cut, crash) is undone."""
        p = self.state.get("pending")
        self.state["activity"] = None
        if not p or (p.get("quit") and self.installed(p["to"])):
            return
        to = p["to"]
        cut = dict(self.state.get("interrupted") or {})
        cut[to] = cut.get(to, 0) + 1
        bad = dict(self.state.get("bad") or {})
        if cut[to] >= 2:  # twice is no accident
            bad[to] = "The update was interrupted twice."
        self.undo(bad=bad, interrupted=cut)
        self.result(False, f"The update to {self.name(to)} was interrupted, so "
                           f"{self.name(self.state['current'])} was kept.")

    # ---- background work: check, download, install ----------------------------------------
    def working(self) -> bool:
        return self.worker is not None and self.worker.is_alive()

    def work(self, install: bool) -> None:
        self.next_check = time.monotonic() + max(0.25, float(self.settings["check_hours"])) * 3600
        self.worker = threading.Thread(target=self._work, args=(dict(self.settings), install),
                                       daemon=True)
        self.worker.start()

    def _work(self, settings: dict, install: bool) -> None:
        try:
            self.step("Checking GitHub")
            source = source_for(settings)
            meta = source.latest()
            sha = meta["sha"]
            self.save(last_check=time.time(), last_error="",
                      available=None if sha == self.state["current"] else meta)
            if sha == self.state["current"]:
                self.ready = None
                return
            bad = dict(self.state.get("bad") or {})
            if not install and (settings["mode"] != "auto" or sha in bad):
                return
            if self.ready and self.ready["sha"] == sha:
                self.ready["asked"] = self.ready["asked"] or install
                return
            self.prepare(source, meta)
            self.ready = {"sha": sha, "asked": install, "source": (settings["repo"],
                                                                 settings["branch"])}
        except UpdateError as exc:
            self.save(last_error=str(exc))
            if install:
                self.result(False, f"Couldn't update: {exc} Nothing was changed.")
        except Exception as exc:  # noqa: BLE001  the running version must never be affected
            self.log(traceback.format_exc())
            self.save(last_error=f"Unexpected error: {exc}")
        finally:
            self.step(None)

    def handle_request(self) -> bool:
        """What the user asked for in the panel or tray. False when the user quit meanwhile."""
        path = self.home / "request.json"
        if self.working() or not path.exists():
            return True
        action = read_json(path).get("action")
        remove(path)
        self.log(f"asked to {action}")
        if action == "check":
            self.work(install=False)
        elif action == "install":
            self.work(install=True)
        elif action == "back":
            return self.go_back()
        return True

    def go_back(self) -> bool:
        previous = self.state.get("previous")
        if not self.installed(previous):
            self.result(False, "There is no previous version to go back to.")
            return True
        try:
            self.preflight(previous)
        except UpdateError as exc:
            self.result(False, f"Couldn't go back to {self.name(previous)}: {exc}")
            return True
        self.ready = None
        return self.switch(previous, "back")

    def maybe_switch(self) -> bool:
        ready = self.ready
        if not ready or self.working():
            return True
        if ready["source"] != (self.settings["repo"], self.settings["branch"]):
            self.ready = None  # the user has since chosen another branch
            return True
        if not ready["asked"]:
            if self.settings["mode"] != "auto":
                self.ready = None
                return True
            _, info = self.probe()
            if info.get("loaded") or info.get("busy") or info.get("asking"):
                if (self.state.get("activity") or {}).get("sha") != ready["sha"]:
                    self.step("Waiting until nothing is in use", ready["sha"])
                return True
        self.ready = None
        return self.switch(ready["sha"], "update")

    # ---- main loop ------------------------------------------------------------------------
    def only_one(self) -> bool:
        self.home.mkdir(parents=True, exist_ok=True)
        self._lock_file = (self.home / "launcher.lock").open("a+")
        try:
            if WINDOWS:
                import msvcrt
                self._lock_file.seek(0)
                msvcrt.locking(self._lock_file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        return True

    def clear_leftovers(self) -> None:
        """If this launcher was killed, the app it started may still be running."""
        if time.time() - float(self.health().get("time", 0)) < 30:
            pid = read_json(self.home / "app.json").get("pid")
            if isinstance(pid, int):
                self.log(f"stopping the app a previous launcher left (process {pid})")
                kill_tree(pid)
        self.stop_server()

    def run(self) -> int:
        if not self.only_one():
            return 0
        if not self.installed(self.state.get("current")):
            text = "unsloth-mcp isn't installed properly. Run scripts/install.ps1 again."
            self.log(text)
            if WINDOWS and self.settings["dialogs"]:
                tell(text)
            return 1
        self.clear_leftovers()
        self.recover()
        pending = self.state.get("pending")
        if pending:  # the user quit during the last check: do it again
            if not self.finish(self.trial(pending["to"], [])):
                return 0
        else:
            self.start_app(self.state["current"])
        while True:
            time.sleep(1)
            code = self.app.poll()
            if code is not None:
                if code != 0 and self.offer_back(code):
                    continue
                self.stop_app()
                return code
            fresh = load_settings(self.home)
            if (fresh["repo"], fresh["branch"]) != (self.settings["repo"], self.settings["branch"]):
                self.save(available=None)
            self.settings = fresh
            if not self.handle_request() or not self.maybe_switch():
                return 0
            if not self.working() and time.monotonic() > self.next_check:
                self.work(install=False)

    def offer_back(self, code: int) -> bool:
        """The version in use stopped by itself. With a previous one, offer to go back."""
        soon = time.monotonic() - self.started_at < 120
        self.log(f"the app stopped with code {code}; see app.log")
        if not (soon and WINDOWS and self.settings["dialogs"]):
            return False
        if self.installed(self.state.get("previous")):
            if ask_yes_no("unsloth-mcp couldn't start. Go back to the previous version, "
                          f"{self.name(self.state['previous'])}?"):
                return self.go_back() and self.app is not None and self.app.poll() is None
            return False
        tell(f"unsloth-mcp couldn't start. Details are in {self.home / 'app.log'}")
        return False


# ---- first install -----------------------------------------------------------------------

TEST_CONFIG = """# Test install: a stand-in engine, so no GPU, Unsloth or real model is needed.
[engine]
command = {command}
port = 8888
[models]
dirs = [{models}]
[defaults]
model = "stand-in"
preset = "test"
gpus = []
[presets.test]
description = "Stand-in engine for testing updates."
context_length = 4096
[mcp]
port = {port}
"""


def write_test_setup(home: Path, src: Path, port: int = 8765) -> Path:
    folder = home / "test"
    models = folder / "models"
    models.mkdir(parents=True, exist_ok=True)
    (models / "stand-in-model.gguf").write_bytes(b"not a real model")
    engine = folder / "stand_in_engine.py"
    shutil.copy2(src / "tests" / "fake_engine.py", engine)
    config = folder / "config.toml"
    q = json.dumps  # a JSON string is a valid TOML string
    config.write_text(TEST_CONFIG.format(command=f"[{q(base_python())}, {q(str(engine))}]",
                                         models=q(str(models)), port=port), encoding="utf-8")
    return config


def port_in_use(port: int) -> bool:
    import socket
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def install(home: Path, args: argparse.Namespace) -> int:
    if sys.version_info < (3, 11):
        raise UpdateError("Python 3.11 or newer is needed.")
    launcher = Launcher(home)
    if not launcher.only_one() or (not args.source_dir and port_in_use(8765)):
        raise UpdateError("unsloth-mcp is running. Right-click its tray icon, choose Quit, "
                          "then run this again.")
    given = {"repo": args.repo, "branch": args.branch, "source_dir": args.source_dir}
    settings = {**launcher.settings, **{k: v for k, v in given.items() if v}}
    if args.auto:
        settings["mode"] = "auto"
    repair = settings["test"] == args.test and not args.config and not args.load
    settings["test"] = args.test
    source = source_for(settings)
    print(f"Looking up {settings['repo']}, branch {settings['branch']}...")
    meta = source.latest()
    sha = meta["sha"]
    print(f"Installing {sha[:7]}: {meta['title']}\nThis can take a few minutes.")
    app_args = ["--config", args.config] if args.config else []
    if repair:  # installing again over the same kind of install keeps its options
        app_args = list(settings["app_args"])
    launcher.settings = {**settings, "app_args": app_args}
    launcher.prepare(source, meta)
    if args.test and not config_arg(app_args):
        app_args = ["--config", str(write_test_setup(home, launcher.folder(sha) / "src"))]
    if args.load:
        app_args.append("--load")
    write_json(home / "settings.json", {**settings, "app_args": app_args})
    target = home / "launcher" / "launcher.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.resolve() != Path(__file__).resolve():
        shutil.copy2(__file__, target)
    old = launcher.state.get("current")
    launcher.save(current=sha, previous=old if old and old != sha else launcher.state.get("previous"),
                  pending=None, activity=None, available=None, last_check=time.time())
    launcher.prune()
    print(f"Installed {launcher.name(sha)} in {home}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="verb")
    inst = sub.add_parser("install", help="first install, or repair")
    inst.add_argument("--repo", help="GitHub repo to follow, as owner/name")
    inst.add_argument("--branch", help="branch to follow (default: stable)")
    inst.add_argument("--auto", action="store_true", help="install updates automatically")
    inst.add_argument("--test", action="store_true", help="test install with a stand-in engine")
    inst.add_argument("--load", action="store_true", help="load the default model at sign-in")
    inst.add_argument("--config", help="config.toml to use")
    inst.add_argument("--source-dir", help=argparse.SUPPRESS)
    sub.add_parser("back", help="go back to the previous version")
    sub.add_parser("app", help="open the control panel in its own window")
    args = ap.parse_args(argv)
    home = default_home()
    if args.verb == "install":
        try:
            return install(home, args)
        except UpdateError as exc:
            print(f"Not installed: {exc}", file=sys.stderr)
            return 1
    if args.verb == "app":
        return Launcher(home).open_window()
    if args.verb == "back":  # handled by the running launcher, or by the one started now
        write_json(home / "request.json", {"action": "back", "time": time.time()})
    launcher = Launcher(home)
    try:
        return launcher.run()
    except Exception:
        launcher.log(traceback.format_exc())
        raise


if __name__ == "__main__":
    raise SystemExit(main())
