"""The built-in update check: proves on this PC that updating and rolling back work.

    python launcher/selfcheck.py [--headless] [--keep]

It makes a throwaway install in a temporary folder, with a stand-in engine and its own ports,
and runs the real launcher through: a normal update with a model loaded, a version that is
broken, an update cut off part-way, and going back by hand. It doesn't touch the installed
unsloth-mcp or its settings. Takes a few minutes, mostly installing packages.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import launcher as L



def source_root() -> Path:
    """This repo, or, for the copy a test install makes, the source of the installed version."""
    here = Path(__file__).resolve().parent.parent
    if (here / "pyproject.toml").is_file():
        return here
    return here / "versions" / L.read_json(here / "state.json")["current"][:12] / "src"


ROOT = source_root()
GOOD, BETTER, BROKEN, CUT = "a" * 40, "b" * 40, "c" * 40, "d" * 40


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Check:
    def __init__(self, work: Path, headless: bool):
        self.work, self.home, self.source = work, work / "app", work / "source"
        self.headless = headless
        self.port, self.proc = free_port(), None
        # a separate user folder, so the real settings are never read or changed
        user = work / "user"
        user.mkdir()
        self.env = dict(os.environ, UNSLOTH_MCP_APP_HOME=str(self.home), HOME=str(user),
                        USERPROFILE=str(user))
        self.env.pop("UNSLOTH_MCP_CONFIG", None)

    # ---- versions to update between --------------------------------------------------
    def add_version(self, sha: str, version: str) -> Path:
        dest = self.source / sha
        shutil.copytree(ROOT, dest, ignore=shutil.ignore_patterns(
            ".git", ".venv", "venv", "__pycache__", "*.egg-info", ".pytest_cache"))
        toml = dest / "pyproject.toml"
        lines = [f'version = "{version}"' if x.startswith("version = ") else x
                 for x in toml.read_text(encoding="utf-8").splitlines()]
        toml.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return dest

    def offer(self, sha: str) -> None:
        L.write_json(self.source / "HEAD.json", {"sha": sha, "title": f"Test version {sha[0]}"})

    # ---- running it --------------------------------------------------------------------
    def install(self) -> None:
        config = L.write_test_setup(self.work, ROOT, self.port)
        text = config.read_text(encoding="utf-8").replace("port = 8888", f"port = {free_port()}")
        log = json.dumps(str(self.work / "engine.log"))
        config.write_text(text.replace("[models]", f"log_file = {log}\n[models]"), encoding="utf-8")
        self.config = config
        subprocess.run([sys.executable, str(ROOT / "launcher" / "launcher.py"), "install",
                        "--test", "--config", str(config), "--source-dir", str(self.source)],
                       env=self.env, check=True)
        s = L.read_json(self.home / "settings.json")
        s.update(trial_seconds=8, dialogs=False)
        if self.headless:
            s["app_args"].append("--headless")
        L.write_json(self.home / "settings.json", s)

    def start(self) -> None:
        self.proc = subprocess.Popen(
            [L.base_python(windowless=True), str(self.home / "launcher" / "launcher.py")],
            env=self.env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL)

    def pull_the_plug(self) -> None:
        self.proc.kill()
        self.proc.wait(20)
        L.kill_tree(L.read_json(self.home / "app.json")["pid"])

    def get(self, path: str = "/api/update") -> dict | None:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=10) as r:
                return json.load(r)
        except (OSError, ValueError):
            return None

    def post(self, path: str, body: dict) -> None:
        base = f"http://127.0.0.1:{self.port}"
        req = urllib.request.Request(base + path, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "Origin": base})
        urllib.request.urlopen(req, timeout=60).close()

    @property
    def state(self) -> dict:
        return L.read_json(self.home / "state.json")

    def wait(self, what: str, test, timeout: float = 420):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if got := test():
                return got
            time.sleep(0.3)
        raise AssertionError(f"Timed out waiting for: {what}")

    def settled_on(self, sha: str, models: int = 1) -> None:
        def done():
            up = self.get()
            return (up and up["commit"] == sha and not up["checking_update"]
                    and not up["activity"] and len(up["loaded"]) == models
                    and self.state["current"] == sha)
        self.wait(f"version {sha[0]} running with {models} model(s)", done)

    def update_to(self, sha: str) -> None:
        self.offer(sha)
        self.post("/api/update", {"action": "install"})

    # ---- the check ------------------------------------------------------------------------
    def run(self) -> None:
        for sha, version in ((GOOD, "1.0.1"), (BETTER, "1.0.2"), (CUT, "1.0.4")):
            self.add_version(sha, version)
        # Installs and imports fine, but its server dies at once: only a real start shows it.
        broken = self.add_version(BROKEN, "1.0.3") / "src" / "unsloth_mcp" / "__main__.py"
        broken.write_text("raise SystemExit(3)\n", encoding="utf-8")

        self.offer(GOOD)
        self.install()
        self.start()
        self.settled_on(GOOD, models=0)
        self.post("/api/load", {})
        self.settled_on(GOOD)
        self.passed("Installed and started, with a stand-in model loaded")

        self.update_to(BETTER)
        self.settled_on(BETTER)
        assert self.state["last_result"]["ok"], self.state["last_result"]
        assert self.get()["current"]["version"] == "1.0.2"
        self.passed("Updated, and the model loaded again")

        before = self.config.read_text(encoding="utf-8")
        self.update_to(BROKEN)
        self.wait("the broken version to be tried", lambda: self.state.get("pending"))
        self.config.write_text("changed = by the new version", encoding="utf-8")
        self.wait("the rollback", lambda: BROKEN in (self.state.get("bad") or {}))
        self.settled_on(BETTER)
        assert not self.state["last_result"]["ok"]
        assert self.config.read_text(encoding="utf-8") == before
        self.passed(f"Broken version undone: {self.state['last_result']['message']}")

        self.update_to(CUT)
        self.wait("the switch", lambda: self.state.get("pending"))
        self.pull_the_plug()
        self.start()
        self.settled_on(BETTER, models=0)
        assert "interrupted" in self.state["last_result"]["message"]
        self.passed("Update cut off part-way: the previous version started again")

        self.post("/api/update", {"action": "back"})
        self.settled_on(GOOD, models=0)
        self.passed("Went back by hand")

    @staticmethod
    def passed(text: str) -> None:
        print(f"PASS  {text}", flush=True)

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            L.write_json(self.home / "stop.json", {"time": time.time()})
            try:
                self.proc.wait(40)
            except subprocess.TimeoutExpired:
                self.pull_the_plug()

    def report(self) -> None:
        for name in ("launcher.log", "app.log", "state.json"):
            path = self.home / name
            if path.exists():
                print(f"\n--- {name}\n{path.read_text(encoding='utf-8', errors='replace')[-5000:]}")
        log = self.work / "user" / ".unsloth-mcp" / "server.log"
        if log.exists():
            print(f"\n--- server.log\n{log.read_text(encoding='utf-8', errors='replace')[-3000:]}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--headless", action="store_true", help="no tray icon")
    ap.add_argument("--keep", action="store_true", help="keep the temporary folder")
    ap.add_argument("--pause", action="store_true", help="wait for Enter at the end")
    args = ap.parse_args()
    work = Path(tempfile.mkdtemp(prefix="unsloth-mcp-check-"))
    check, code = Check(work, args.headless), 0
    print("Checking updates and rollback. This takes a few minutes.", flush=True)
    try:
        check.run()
        print("\nAll checks passed.")
    except Exception as exc:  # noqa: BLE001  shown with the logs
        code = 1
        print(f"\nFAILED  {exc!r}")
        check.report()
    finally:
        check.stop()
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)
    if args.pause:
        input("\nPress Enter to close.")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
