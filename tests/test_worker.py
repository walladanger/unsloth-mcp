"""The local coding worker: edits stay in a throwaway clone and inside the named files."""

import json
import subprocess
import sys

import httpx
import pytest

from unsloth_mcp import worker
from unsloth_mcp.worker import EditError, apply_edits, clean_path, delegate, delegate_main, run_test


def block(path, old, new):
    return f"FILE: {path}\n<<<<<<< SEARCH\n{old}=======\n{new}>>>>>>> REPLACE\n"


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "calc.py").write_bytes(b"def add(a, b):\n    return a - b\n")
    (root / "other.py").write_bytes(b"x = 1\n")
    (root / "check.py").write_bytes(b"from calc import add\nassert add(2, 3) == 5, 'add is wrong'\n")
    for args in (["init", "-q"], ["add", "."],
                 ["-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "x"]):
        subprocess.run(["git", *args], cwd=root, check=True)
    return root


def model(*replies, finish="stop"):
    """A fake engine that gives these replies in turn, and the requests it was sent."""
    sent, queue = [], list(replies)

    def handler(request):
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "idle", "loaded": False}, {"id": "qwen"}]})
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={
            "choices": [{"message": {"content": queue.pop(0)}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5}})
    return httpx.Client(transport=httpx.MockTransport(handler)), sent


GOOD = block("calc.py", "    return a - b\n", "    return a + b\n")
BAD = block("calc.py", "    return a - b\n", "    return a * b\n")
CHECK = [sys.executable, "check.py"]


def test_passes_and_leaves_the_repo_alone(repo):
    client, sent = model(GOOD)
    rep, patch = delegate(repo, "Fix add", ["calc.py"], ["check.py"], CHECK, client=client)
    assert (rep.status, rep.rounds, rep.model, rep.files) == ("passed", 1, "qwen", ["calc.py"])
    assert "+    return a + b" in patch
    assert "a - b" in (repo / "calc.py").read_text()
    assert "assert add(2, 3)" in sent[0]["messages"][1]["content"]
    subprocess.run(["git", "apply", "-"], cwd=repo, input=patch.encode(), check=True)
    assert "a + b" in (repo / "calc.py").read_text()


def test_run_test_never_reuses_stale_bytecode(repo):
    # CPython validates __pycache__ against (source mtime in whole seconds, size):
    # a same-size edit made within the same second as the previous run would
    # otherwise execute the OLD bytecode. The worker's retry rounds depend on
    # run_test never poisoning the clone with __pycache__.
    import os
    import struct
    (repo / "calc.py").write_text("V = 1\n", encoding="utf-8")
    (repo / "value_check.py").write_text(
        "import calc\nassert calc.V == 2, f'stale bytecode: V={calc.V}'\n", encoding="utf-8")
    ok, out = run_test([sys.executable, "value_check.py"], repo, 60)
    assert not ok and "stale bytecode" in out
    (repo / "calc.py").write_text("V = 2\n", encoding="utf-8")  # same size as "V = 1\n"
    caches = sorted((repo / "__pycache__").glob("calc.*.pyc")) if (repo / "__pycache__").is_dir() else []
    if caches:
        # With the guard in place run_test writes no bytecode, so this branch
        # should never run. If it does, the guard regressed: poison the cache's
        # recorded source mtime so the stale-bytecode failure is deterministic
        # instead of a same-second race.
        mtime, _size = struct.unpack("<II", caches[0].read_bytes()[8:16])
        os.utime(repo / "calc.py", (mtime, mtime))
    ok, out = run_test([sys.executable, "value_check.py"], repo, 60)
    assert ok, out


def test_failure_goes_back_to_the_model(repo):
    client, sent = model(BAD, block("calc.py", "    return a * b\n", "    return a + b\n"))
    rep, patch = delegate(repo, "Fix add", ["calc.py"], test=CHECK, client=client)
    assert (rep.status, rep.rounds, rep.completion_tokens) == ("passed", 2, 10)
    assert "add is wrong" in sent[1]["messages"][-1]["content"]
    assert "return a * b" in sent[1]["messages"][-1]["content"]


def test_gives_up_after_the_last_round(repo):
    client, _ = model(BAD, "no blocks here")
    rep, patch = delegate(repo, "Fix add", ["calc.py"], test=CHECK, client=client, rounds=2)
    assert (rep.status, rep.rounds) == ("failed", 2)
    assert "a * b" in patch  # what it got to, for the reviewer


def test_blocked_cut_off_and_untested(repo):
    client, _ = model("BLOCKED: which file?")
    rep, patch = delegate(repo, "?", ["calc.py"], test=CHECK, client=client)
    assert rep.status == "blocked" and "which file" in rep.note and not patch
    client, _ = model(GOOD, finish="length")
    rep, patch = delegate(repo, "Fix", ["calc.py"], test=CHECK, client=client, rounds=1)
    assert rep.status == "failed" and "cut off" in rep.note and not patch
    client, _ = model(GOOD)
    rep, patch = delegate(repo, "Fix", ["calc.py"], client=client)
    assert rep.status == "untested" and patch


def test_new_file_is_in_the_patch(repo):
    client, _ = model(block("pkg/new.py", "", "y = 2\n"))
    rep, patch = delegate(repo, "Add it", ["pkg/new.py"], client=client)
    assert rep.files == ["pkg/new.py"] and "+y = 2" in patch


def test_windows_line_endings_are_kept(repo):
    (repo / "calc.py").write_bytes(b"def add(a, b):\r\n    return a - b\r\n")
    subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "user.name=t",
                    "-c", "user.email=t@example.com", "commit", "-qam", "crlf"], cwd=repo, check=True)
    client, _ = model(GOOD)
    rep, patch = delegate(repo, "Fix add", ["calc.py"], test=CHECK, client=client)
    assert rep.status == "passed" and "+    return a + b\r\n" in patch
    assert "def add" not in "".join(x for x in patch.split("\n") if x[:1] in "+-")  # one line changed


def test_edits_are_all_or_nothing(repo):
    with pytest.raises(EditError, match="not one of the editable"):
        apply_edits(repo, GOOD + block("other.py", "x = 1\n", "x = 2\n"), {"calc.py"})
    assert "a - b" in (repo / "calc.py").read_text()
    with pytest.raises(EditError, match="found 0 times"):
        apply_edits(repo, block("calc.py", "nope\n", "x\n"), {"calc.py"})
    with pytest.raises(EditError, match="already has content"):
        apply_edits(repo, block("calc.py", "", "x\n"), {"calc.py"})


@pytest.mark.parametrize("bad", ["../x.py", "/etc/x", "C:\\x.py", "C:x.py", "a/../../x", ".git/config",
                                 "sub/.GIT/hooks/x", "..\\x.py", ""])
def test_paths_stay_in_the_repo(bad):
    with pytest.raises(EditError):
        clean_path(bad)


def test_test_timeout_is_a_failure(repo):
    ok, out = worker.run_test([sys.executable, "-c", "import time; time.sleep(30)"], repo, 1)
    assert not ok and "did not finish" in out


def test_tests_import_the_clone_not_an_installed_copy(repo, tmp_path, monkeypatch):
    (tmp_path / "installed").mkdir()
    (tmp_path / "installed" / "calc.py").write_text("def add(a, b):\n    return 0\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "installed"))
    client, _ = model(GOOD)
    rep, _ = delegate(repo, "Fix add", ["calc.py"],
                      test=[sys.executable, "-c", "from calc import add; assert add(2, 3) == 5"],
                      client=client)
    assert rep.status == "passed"


def test_command_line(repo, tmp_path, monkeypatch, capsys):
    client, _ = model(GOOD)
    monkeypatch.setattr(worker.httpx, "Client", lambda **_: client)
    task = tmp_path / "job.md"
    task.write_text("Fix add")
    args = ["--repo", str(repo), "--task", str(task), "--edit", "calc.py"]
    assert delegate_main([*args, "--test", f'"{sys.executable}" check.py']) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["status"] == "passed" and "a + b" in (tmp_path / "job.patch").read_text()
    with pytest.raises(SystemExit):
        delegate_main([*args, "--api", "https://example.com/v1"])
    assert "--allow-remote" in capsys.readouterr().err
    assert delegate_main(["--repo", str(tmp_path), "--task", str(task), "--edit", "a.py"]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "error"
