"""Keep one fork current. Run by .github/workflows/sync-one-fork.yml.

check    Reads both public repositories, without credentials. Tries to merge
         upstream into the working branch and leaves the merged files in WORK_DIR
         so the workflow can test them.
publish  Needs push access. Fast-forwards the fork's copy of the upstream branch, then
         either advances the working branch or opens a pull request that asks for help.

Neither branch is ever force-pushed, so nobody's commits are overwritten.
Without a WORKING_BRANCH the fork is only kept as an exact copy.
See docs/fork-sync.md.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

FORK_REPO = os.environ.get("FORK_REPO", "")
FORK_URL = f"https://github.com/{FORK_REPO}.git"
UPSTREAM_REPO = os.environ.get("UPSTREAM_REPO", "")
UPSTREAM_URL = f"https://github.com/{UPSTREAM_REPO}.git"
UPSTREAM_BRANCH = os.environ.get("UPSTREAM_BRANCH", "main")
WORKING_BRANCH = os.environ.get("WORKING_BRANCH", "")
WORK_DIR = Path(os.environ.get("WORK_DIR", "fork"))
UPDATE_BRANCH = "upstream-update"
IDENTITY = ["-c", "user.name=fork-sync", "-c", "user.email=fork-sync@users.noreply.github.com"]


def run(*args: str, ok: tuple[int, ...] = (0,)) -> subprocess.CompletedProcess[str]:
    done = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", check=False)
    if done.returncode not in ok:
        raise SystemExit(f"{' '.join(args[:6])} failed:\n{done.stderr.strip() or done.stdout.strip()}")
    return done


def git(*args: str, ok: tuple[int, ...] = (0,)) -> subprocess.CompletedProcess[str]:
    return run("git", "-C", str(WORK_DIR), *args, ok=ok)


def sha(ref: str) -> str:
    return git("rev-parse", "--verify", f"{ref}^{{commit}}").stdout.strip()


def contains(newer: str, older: str) -> bool:
    return git("merge-base", "--is-ancestor", older, newer, ok=(0, 1)).returncode == 0


def fetch() -> None:
    """Fetch both repositories. File contents are only downloaded when needed."""
    if not (WORK_DIR / ".git").exists():
        run("git", "init", "-q", str(WORK_DIR))
        for name, url in (("fork", FORK_URL), ("upstream", UPSTREAM_URL)):
            git("remote", "add", name, url)
            git("config", f"remote.{name}.promisor", "true")
            git("config", f"remote.{name}.partialclonefilter", "blob:none")
    git("fetch", "-q", "--no-tags", "--prune", "fork", "+refs/heads/*:refs/remotes/fork/*")
    copied = f"refs/heads/{UPSTREAM_BRANCH}:refs/remotes/upstream/{UPSTREAM_BRANCH}"
    git("fetch", "-q", "--no-tags", "upstream", f"+{copied}")


def merge(working: str, upstream: str) -> tuple[str | None, list[str]]:
    """Merge without touching any branch: (merge commit, []) or (None, conflicting files)."""
    done = git("merge-tree", "--write-tree", "--name-only", "--no-messages", working, upstream, ok=(0, 1))
    tree, *files = done.stdout.split("\n")
    if done.returncode:
        return None, [name for name in files if name]
    message = f"Merge {UPSTREAM_REPO} {upstream[:9]} into {WORKING_BRANCH}"
    commit = git(*IDENTITY, "commit-tree", tree, "-p", working, "-p", upstream, "-m", message)
    return commit.stdout.strip(), []


def output(**values: str) -> None:
    for name, value in values.items():
        print(f"{name}={value}")
    if path := os.environ.get("GITHUB_OUTPUT"):
        with open(path, "a", encoding="utf-8") as handle:
            handle.writelines(f"{name}={value}\n" for name, value in values.items())


def check() -> None:
    fetch()
    upstream = sha(f"upstream/{UPSTREAM_BRANCH}")
    if not WORKING_BRANCH:
        output(upstream=upstream, merge="none")
        return
    if git("rev-parse", "-q", "--verify", f"fork/{WORKING_BRANCH}", ok=(0, 1)).returncode:
        raise SystemExit(f"{FORK_REPO} has no {WORKING_BRANCH} branch. If you renamed it, update sync-forks.yml.")
    working = sha(f"fork/{WORKING_BRANCH}")
    if contains(working, upstream):
        output(upstream=upstream, working=working, merge="current")
        return
    merged, _ = merge(working, upstream)
    if merged:
        git("checkout", "-q", "--detach", merged)
    output(upstream=upstream, working=working, merge="clean" if merged else "conflict")


def push(commit: str, branch: str) -> None:
    git("push", "-q", "fork", f"{commit}:refs/heads/{branch}")


def ask_for_help(upstream: str, reason: str) -> str:
    """Open or refresh the pull request that brings upstream into the working branch."""
    update = f"fork/{UPDATE_BRANCH}"
    exists = git("rev-parse", "-q", "--verify", update, ok=(0, 1)).returncode == 0
    if not exists or contains(upstream, update):
        push(upstream, UPDATE_BRANCH)
    # Otherwise somebody has started fixing it on that branch, so leave their work alone.

    owner = FORK_REPO.split("/")[0]
    query = f"repos/{FORK_REPO}/pulls?state=open&head={owner}:{UPDATE_BRANCH}&base={WORKING_BRANCH}"
    pulls = json.loads(run("gh", "api", query).stdout)
    body = (
        f"The daily update from {UPSTREAM_REPO} needs a decision.\n\n{reason}\n\n"
        f"`{WORKING_BRANCH}` has not been changed. Fix this on the `{UPDATE_BRANCH}` branch, then choose "
        "**Create a merge commit**. Do not squash or rebase, or the same conflict comes back the next day."
    )
    if pulls:
        run("gh", "api", "-X", "PATCH", f"repos/{FORK_REPO}/pulls/{pulls[0]['number']}", "-f", f"body={body}")
        return pulls[0]["html_url"]
    created = run(
        "gh", "api", f"repos/{FORK_REPO}/pulls", "-f", f"title=Bring the latest {UPSTREAM_REPO} into your version",
        "-f", f"head={UPDATE_BRANCH}", "-f", f"base={WORKING_BRANCH}", "-f", f"body={body}",
    )  # fmt: skip
    return json.loads(created.stdout)["html_url"]


def publish() -> None:
    upstream, working = os.environ["UPSTREAM_SHA"], os.environ.get("WORKING_SHA", "")
    tests_passed = os.environ.get("TESTS") == "success"
    fetch()

    copy = f"fork/{UPSTREAM_BRANCH}"
    if not contains(f"upstream/{UPSTREAM_BRANCH}", copy):
        raise SystemExit(f"{copy} has commits that {UPSTREAM_REPO} does not, so it was left alone.")
    if contains(upstream, copy):  # False only if it was synced by hand since the check.
        push(upstream, UPSTREAM_BRANCH)
    if not WORKING_BRANCH:
        output(state="current")
        return

    if sha(f"fork/{WORKING_BRANCH}") != working:
        output(state="moved")  # Pushed to since the check. The next run tests the new commit.
        return
    if contains(working, upstream):
        clean_up(working)
        output(state="current")
        return

    merged, files = merge(working, upstream)
    if merged and tests_passed:
        push(merged, WORKING_BRANCH)
        clean_up(merged)
        output(state="updated")
        return
    if merged:
        reason = "The new code merges cleanly, but the checks failed. The workflow run has the details."
    else:
        reason = "These files changed on both sides:\n" + "\n".join(f"- `{name}`" for name in files)
    output(state="conflict" if files else "checks-failed", pull=ask_for_help(upstream, reason))


def clean_up(working: str) -> None:
    """Delete the update branch once everything on it is in the working branch."""
    update = f"fork/{UPDATE_BRANCH}"
    if git("rev-parse", "-q", "--verify", update, ok=(0, 1)).returncode == 0 and contains(working, update):
        lease = f"--force-with-lease={UPDATE_BRANCH}:{sha(update)}"
        git("push", "-q", lease, "fork", f":refs/heads/{UPDATE_BRANCH}")


if __name__ == "__main__":
    {"check": check, "publish": publish}[sys.argv[1]]()
