"""Hand one small coding job to the local model and get back a patch to review.

  unsloth-mcp delegate --repo DIR --task FILE --edit PATH ... [--read PATH ...] [--test CMD]

The model never touches the caller's checkout. The job runs in a throwaway clone of the
repository's last commit: the model may change only the files named with --edit, the test
command runs there, and a failure goes back to the model for another try. The result is a
patch file plus a short JSON report. The caller (a person or a stronger model) reviews and
applies it; nothing here commits, pushes or edits the real files.

The clone keeps the model's edits apart from your files. It is not a sandbox: --test runs
code the model wrote, with your user's rights.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

import httpx

DEFAULT_API = "http://127.0.0.1:8888/v1"  # Unsloth Studio, or this server's first model
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
OUTPUT_TAIL = 6000  # characters of test output sent back to the model

SYSTEM = """You are a careful programmer doing one small, well-defined job in an existing repository.
Make the smallest change that fully does the job, in the style of the code around it.
Change only the files listed as editable. You cannot run anything; the caller runs the tests.

Reply with edit blocks and nothing else that looks like one. Each block is:

FILE: path/to/file.py
<<<<<<< SEARCH
lines copied exactly from the current file, enough to be unique
=======
the lines to put in their place
>>>>>>> REPLACE

To create a file, leave the SEARCH part empty. Use several blocks for several changes; they
are applied in order. If the job cannot be done from what you were given, reply with one line
that starts with BLOCKED: and says what is missing."""

_BLOCK = re.compile(
    r"^FILE:[ \t]*(?P<path>[^\n]+?)[ \t]*\n(?:```[^\n]*\n)?<{7} SEARCH[ \t]*\n(?P<old>.*?)^={7}[ \t]*\n"
    r"(?P<new>.*?)^>{7} REPLACE[ \t]*$", re.MULTILINE | re.DOTALL)


class EditError(ValueError):
    """The model's reply could not be applied; the message is sent back to it."""


@dataclass
class Report:
    status: str = "failed"  # passed | untested | failed | blocked | error
    rounds: int = 0
    seconds: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""
    files: list[str] = field(default_factory=list)
    patch: str = ""
    note: str = ""


def clean_path(raw: str) -> str:
    """A repository-relative path with forward slashes, or EditError."""
    text = raw.strip().strip("`\"'").replace("\\", "/")
    path = PurePosixPath(text)
    if (not text or path.is_absolute() or ":" in text or ".." in path.parts
            or any(p.lower() == ".git" for p in path.parts)):
        raise EditError(f"'{raw}' is not a path inside the repository.")
    return path.as_posix()


def _inside(root: Path, rel: str) -> Path:
    path = root / rel
    if not path.resolve().is_relative_to(root.resolve()):  # a link that leads out of the clone
        raise EditError(f"'{rel}' leads outside the repository.")
    return path


def apply_edits(root: Path, reply: str, editable: set[str]) -> list[str]:
    """Apply every block in `reply`, or none of them. Returns the paths changed."""
    blocks = list(_BLOCK.finditer(reply.replace("\r\n", "\n")))
    if not blocks:
        raise EditError("Your reply had no edit blocks in the required format.")
    texts: dict[str, str] = {}
    crlf: set[str] = set()  # files that use Windows line endings keep them
    for n, b in enumerate(blocks, 1):
        rel = clean_path(b["path"])
        if rel not in editable:
            raise EditError(f"Block {n}: {rel} is not one of the editable files.")
        path = _inside(root, rel)
        if rel not in texts:
            texts[rel] = path.read_text(encoding="utf-8") if path.exists() else ""
            if path.exists() and b"\r\n" in path.read_bytes():
                crlf.add(rel)
        old, new, text = b["old"], b["new"], texts[rel]
        if not old.strip():
            if text.strip():
                raise EditError(f"Block {n}: {rel} already has content, so SEARCH cannot be empty.")
            texts[rel] = new
            continue
        found = text.count(old)
        if found != 1:
            raise EditError(f"Block {n}: the SEARCH text was found {found} times in {rel}; it must "
                            "match exactly once. Copy it exactly, with enough lines around it.")
        texts[rel] = text.replace(old, new, 1)
    for rel, text in texts.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\r\n" if rel in crlf else "\n")
    return sorted(texts)


def build_prompt(root: Path, task: str, editable: list[str], readable: list[str]) -> str:
    parts = [f"# The job\n\n{task.strip()}\n\n# Editable files\n\n" + "\n".join(editable)]
    for rel in dict.fromkeys([*editable, *readable]):
        path = _inside(root, rel)
        if path.exists():
            parts.append(f"# Current content of {rel}\n\n{path.read_text(encoding='utf-8')}")
        elif rel in editable:
            parts.append(f"# {rel} does not exist yet")
        else:
            raise FileNotFoundError(f"--read {rel}: no such file in the last commit")
    return "\n\n".join(parts)


def _git(cwd: Path, *args: str) -> str:
    try:
        out = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True).stdout
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"git {args[0]}: {exc.stderr.decode('utf-8', 'replace').strip()}") from exc
    return out.decode("utf-8")  # not text mode, which would change the patch's line endings


def run_test(cmd: list[str], cwd: Path, timeout: float) -> tuple[bool, str]:
    # The clone's own code first: after `pip install -e`, Python would otherwise import the
    # caller's real folder and the tests would pass or fail on code the model never touched.
    paths = [str(p) for p in (cwd / "src", cwd) if p.is_dir()]
    # PYTHONDONTWRITEBYTECODE keeps the retry rounds honest: CPython validates
    # __pycache__ against (source mtime in whole seconds, size), so an edit that
    # changes the same number of bytes within the same second as the previous
    # round's test run would otherwise let the OLD bytecode pass for the new
    # source — tests would then run code the model never produced.
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        [*paths, *filter(None, [os.environ.get("PYTHONPATH")])]),
        "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        p = subprocess.run(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        return False, f"The tests did not finish in {timeout:g}s.\n" + _tail(exc.stdout or b"")
    return p.returncode == 0, _tail(p.stdout)


def _tail(raw: bytes) -> str:
    return raw.decode("utf-8", "replace")[-OUTPUT_TAIL:]


def _rmtree(path: Path) -> None:
    def writable(func, name, _exc):  # git marks its object files read-only on Windows
        os.chmod(name, stat.S_IWRITE)
        func(name)
    try:
        shutil.rmtree(path, **{"onexc" if sys.version_info >= (3, 12) else "onerror": writable})
    except OSError:
        pass  # a leftover temporary folder is not worth failing the job for


def delegate(repo: Path, task: str, editable: list[str], readable: list[str] | None = None,
             test: list[str] | None = None, api: str = DEFAULT_API, model: str = "",
             api_key: str = "", rounds: int = 3, max_tokens: int = 16384,
             test_timeout: float = 600.0, timeout: float = 1200.0,
             client: httpx.Client | None = None) -> tuple[Report, str]:
    """Run one job. Returns the report and the patch text (empty if nothing was changed)."""
    editable = [clean_path(p) for p in editable]
    readable = [clean_path(p) for p in readable or []]
    if not editable:
        raise ValueError("Name at least one file the model may edit.")
    started, rep = time.monotonic(), Report()
    base = Path(tempfile.mkdtemp(prefix="unsloth-worker-"))
    root = base / "repo"
    own = client is None
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    client = client or httpx.Client(timeout=httpx.Timeout(timeout, connect=10))
    try:
        top = _git(repo, "rev-parse", "--show-toplevel").strip()
        _git(base, "-c", "core.autocrlf=false", "clone", "--quiet", "--no-hardlinks", top, str(root))
        _git(root, "config", "core.autocrlf", "false")
        if not model:
            r = client.get(f"{api}/models", headers=headers)
            r.raise_for_status()
            listed = [m for m in r.json()["data"] if m.get("loaded", True)]
            if not listed:
                raise RuntimeError(f"No model is loaded at {api}.")
            model = listed[0]["id"]
        rep.model = model
        first = {"role": "user", "content": build_prompt(root, task, editable, readable)}
        history: list[dict] = []
        for rep.rounds in range(1, rounds + 1):
            r = client.post(f"{api}/chat/completions", headers=headers, json={
                "model": model, "max_tokens": max_tokens, "stream": False,
                "messages": [{"role": "system", "content": SYSTEM}, first, *history]})
            r.raise_for_status()
            data = r.json()
            usage = data.get("usage") or {}
            rep.prompt_tokens += usage.get("prompt_tokens") or 0
            rep.completion_tokens += usage.get("completion_tokens") or 0
            choice = data["choices"][0]
            reply = choice["message"].get("content") or ""
            if reply.lstrip().startswith("BLOCKED"):
                rep.status, rep.note = "blocked", reply.strip()[:1000]
                break
            try:
                if choice.get("finish_reason") == "length":
                    raise EditError("Your reply was cut off at the length limit. Think less and "
                                    "send only the edit blocks.")
                apply_edits(root, reply, set(editable))
            except EditError as exc:
                rep.status, rep.note = "failed", str(exc)
                problem = f"None of your blocks were applied. {exc}"
            else:
                if not test:
                    rep.status, rep.note = "untested", "No test command was given."
                    break
                ok, output = run_test(test, root, test_timeout)
                rep.note = output[-1500:]
                if ok:
                    rep.status = "passed"
                    break
                rep.status = "failed"
                problem = f"Your blocks were applied, but the tests fail:\n\n{output}"
            now = "\n\n".join(f"# {p} now\n\n{(root / p).read_text(encoding='utf-8')}"
                              for p in editable if (root / p).exists())
            history = [{"role": "assistant", "content": reply or "(empty)"},
                       {"role": "user", "content": f"{problem}\n\n{now}\n\nSend edit blocks against "
                                                   "the files as they are now."}]
        # only the named files: tests may leave caches and other files behind
        _git(root, "add", "--intent-to-add", "--", *[p for p in editable if (root / p).exists()])
        patch = _git(root, "diff", "--no-ext-diff", "--", *editable)
        rep.files = _git(root, "diff", "--name-only", "--", *editable).split("\n")[:-1]
    finally:
        rep.seconds = round(time.monotonic() - started, 1)
        if own:
            client.close()
        _rmtree(base)
    return rep, patch


def delegate_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="unsloth-mcp delegate",
        description="Give the local model one small coding job. It works in a throwaway clone of "
                    "the last commit and returns a patch to review; your files are not changed.")
    ap.add_argument("--repo", default=".", help="Repository to work from (default: this folder)")
    ap.add_argument("--task", required=True, help="File that describes the job, or - for stdin")
    ap.add_argument("--edit", action="append", required=True, metavar="PATH",
                    help="File the model may change or create (repeat for more)")
    ap.add_argument("--read", action="append", default=[], metavar="PATH",
                    help="File to show the model for context (repeat for more)")
    ap.add_argument("--test", help="Command that must succeed, run in the clone. It runs code the "
                                   "model wrote, with your rights")
    ap.add_argument("--out", help="Where to write the patch (default: <task>.patch)")
    ap.add_argument("--api", default=DEFAULT_API, help=f"OpenAI-style address (default {DEFAULT_API})")
    ap.add_argument("--allow-remote", action="store_true",
                    help="Allow an --api that is not this PC (your code is sent there)")
    ap.add_argument("--model", default="", help="Model id (default: the first one the API lists)")
    ap.add_argument("--rounds", type=int, default=3, help="Tries, counting the first (default 3)")
    args = ap.parse_args(argv)
    if args.rounds < 1:
        ap.error("--rounds must be 1 or more")
    if urlsplit(args.api).hostname not in LOCAL_HOSTS and not args.allow_remote:
        ap.error("--api is not on this PC; add --allow-remote to send your code there")
    if args.task == "-" and not args.out:
        ap.error("--out is needed when the task comes from stdin")
    test = None
    if args.test:
        test = [t.strip("\"'") for t in shlex.split(args.test, posix=os.name != "nt")]
    try:
        task = sys.stdin.read() if args.task == "-" else Path(args.task).read_text(encoding="utf-8")
        rep, patch = delegate(Path(args.repo), task, args.edit, args.read, test, args.api.rstrip("/"),
                              args.model, os.environ.get("UNSLOTH_API_KEY", ""), args.rounds)
        if patch:
            out = Path(args.out) if args.out else Path(args.task).with_suffix(".patch")
            out.write_bytes(patch.encode("utf-8"))
            rep.patch = str(out.resolve())
    except (OSError, ValueError, KeyError, RuntimeError, httpx.HTTPError) as exc:
        rep = Report(status="error", note=f"{type(exc).__name__}: {exc}"[:1000])
    print(json.dumps(asdict(rep), indent=1))
    return 0 if rep.status in ("passed", "untested") else 1
