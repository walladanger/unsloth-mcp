"""scripts/sync_fork.py against throwaway git repositories, with GitHub's API faked."""

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "sync_fork.py"
WORKING = "feat/mine"


def git(repo, *args):
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "core.autocrlf=false",
                "-c", "safe.bareRepository=all"]
    done = subprocess.run(["git", "-C", str(repo), *identity, *args], capture_output=True, text=True, check=True)
    return done.stdout.strip()


class World:
    def __init__(self, tmp_path, monkeypatch):
        self.tmp, self.patch = tmp_path, monkeypatch
        self.pulls, self.runs, self.working = [], 0, WORKING
        self.upstream, self.fork, self.desk = (tmp_path / n for n in ("upstream", "fork.git", "desk"))
        git(tmp_path, "init", "-q", "-b", "main", str(self.upstream))
        self.commit(self.upstream, "a.txt", "one\n")
        git(tmp_path, "clone", "-q", "--bare", str(self.upstream), str(self.fork))
        git(tmp_path, "clone", "-q", str(self.fork), str(self.desk))
        git(self.desk, "checkout", "-q", "-b", WORKING)
        self.commit(self.desk, "mine.txt", "mine\n")
        self.mine("a.txt", "one\n")

    def commit(self, repo, name, text):
        (repo / name).write_text(text, newline="\n")
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "--allow-empty", "-m", name)
        return git(repo, "rev-parse", "HEAD")

    def mine(self, name, text, branch=WORKING):
        """Commit on this branch at the desk and push it to the fork."""
        commit = self.commit(self.desk, name, text)
        git(self.desk, "push", "-q", "origin", f"HEAD:refs/heads/{branch}")
        return commit

    def tip(self, branch):
        return git(self.fork, "for-each-ref", "--format=%(objectname)", f"refs/heads/{branch}")

    def load(self, step):
        """A fresh checkout for every job, as on a real runner."""
        self.runs += 1
        out = self.tmp / f"out{self.runs}"
        self.patch.setenv("GITHUB_OUTPUT", str(out))
        spec = importlib.util.spec_from_file_location("sync_fork", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.UPSTREAM_URL, module.FORK_URL = str(self.upstream), str(self.fork)
        module.WORKING_BRANCH, module.WORK_DIR = self.working, self.tmp / f"job{self.runs}"
        real = module.run
        module.run = lambda *args, ok=(0,): self.gh(args) if args[0] == "gh" else real(*args, ok=ok)
        getattr(module, step)()
        self.work = module.WORK_DIR
        return dict(line.split("=", 1) for line in out.read_text().splitlines()) if out.exists() else {}

    def gh(self, args):
        fields = dict(a.split("=", 1) for a in args if "=" in a and "?" not in a)
        if "?" in args[2]:
            answer = self.pulls
        elif "PATCH" in args:
            self.pulls[0].update(fields)
            answer = self.pulls[0]
        else:
            answer = {"number": 1, "html_url": "https://example.invalid/1", **fields}
            self.pulls.append(answer)
        return subprocess.CompletedProcess(args, 0, json.dumps(answer), "")

    def check(self):
        found = self.load("check")
        self.patch.setenv("UPSTREAM_SHA", found["upstream"])
        self.patch.setenv("WORKING_SHA", found.get("working", ""))
        return found["merge"]

    def publish(self, tests="success"):
        self.patch.setenv("TESTS", tests)
        return self.load("publish")

    def sync(self, tests="success"):
        self.check()
        return self.publish(tests)["state"]


@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


def test_clean_update_moves_both_branches(world):
    before, new = world.tip(WORKING), world.commit(world.upstream, "b.txt", "new\n")
    assert world.check() == "clean"
    assert (world.work / "b.txt").exists() and (world.work / "mine.txt").exists()
    assert world.tip("main") != new  # The check changes nothing.

    assert world.publish()["state"] == "updated"
    assert world.tip("main") == new
    assert git(world.fork, "log", "-1", "--format=%P", WORKING).split() == [before, new]
    assert not world.pulls and not world.tip("upstream-update")
    assert world.sync() == "current"


def test_conflict_leaves_the_working_branch_and_asks(world):
    before, new = world.mine("a.txt", "mine\n"), world.commit(world.upstream, "a.txt", "theirs\n")
    assert world.sync(tests="skipped") == "conflict"
    assert world.tip(WORKING) == before
    assert world.tip("main") == world.tip("upstream-update") == new
    assert "`a.txt`" in world.pulls[0]["body"]
    assert (world.pulls[0]["head"], world.pulls[0]["base"]) == ("upstream-update", WORKING)

    # The next day brings more, on the same pull request.
    newer = world.commit(world.upstream, "b.txt", "new\n")
    assert world.sync(tests="skipped") == "conflict"
    assert world.tip("upstream-update") == newer and len(world.pulls) == 1


def test_a_fix_in_progress_is_kept_and_cleaned_up_after_merging(world):
    world.mine("a.txt", "mine\n")
    world.commit(world.upstream, "a.txt", "theirs\n")
    world.sync(tests="skipped")

    git(world.desk, "fetch", "-q", "origin")
    git(world.desk, "merge", "-q", "-s", "ours", "origin/upstream-update")
    fix = world.mine("a.txt", "both\n", branch="upstream-update")
    world.commit(world.upstream, "b.txt", "new\n")
    assert world.sync(tests="skipped") == "conflict"
    assert world.tip("upstream-update") == fix

    git(world.fork, "update-ref", f"refs/heads/{WORKING}", fix)
    assert world.sync() == "updated"
    assert not world.tip("upstream-update")
    assert git(world.fork, "show", f"{WORKING}:a.txt") == "both"


@pytest.mark.parametrize("tests", ["failure", "skipped", ""])
def test_unproven_merge_is_not_published(world, tests):
    before, new = world.tip(WORKING), world.commit(world.upstream, "b.txt", "new\n")
    assert world.sync(tests) == "checks-failed"
    assert world.tip(WORKING) == before and world.tip("main") == new and world.pulls


def test_branch_pushed_during_the_check_is_not_touched(world):
    world.commit(world.upstream, "b.txt", "new\n")
    world.check()
    latest = world.mine("mine.txt", "edited\n")
    assert world.publish()["state"] == "moved"
    assert world.tip(WORKING) == latest


def test_main_with_its_own_commits_is_not_overwritten(world):
    git(world.desk, "checkout", "-q", "main")
    own = world.mine("own.txt", "own\n", branch="main")
    world.commit(world.upstream, "b.txt", "new\n")
    with pytest.raises(SystemExit, match="left alone"):
        world.sync()
    assert world.tip("main") == own


def test_main_synced_by_hand_during_the_check(world):
    world.commit(world.upstream, "b.txt", "new\n")
    world.check()
    newest = world.commit(world.upstream, "c.txt", "newer\n")
    git(world.fork, "fetch", "-q", str(world.upstream), "+main:main")
    assert world.publish()["state"] == "updated"
    assert world.tip("main") == newest


def test_fork_without_a_working_branch_is_a_plain_copy(world):
    world.working, before = "", world.tip(WORKING)
    new = world.commit(world.upstream, "b.txt", "new\n")
    assert world.sync(tests="skipped") == "current"
    assert world.tip("main") == new and world.tip(WORKING) == before and not world.pulls


def test_renamed_working_branch_is_explained(world):
    world.working = "feat/old-name"
    with pytest.raises(SystemExit, match="If you renamed it"):
        world.check()
