# AGENTS.md — unsloth-mcp

## Directory Information

- **Repository:** walladanger/unsloth-mcp (GitHub, PUBLIC) — identity resolved: the task doc's "unsloth-mc" does not exist locally or as a dir; this is the Unsloth MCP integration repo.
- **Local path:** `D:\GitHub\unsloth-mcp` (worktrees: `copilot-worktrees\umcp-pr29` = PR#29 fix work, `copilot-worktrees\umcp-docs` = records)
- **Purpose:** MCP server + supervisor for a local Unsloth inference engine: other apps load/unload models, change context, check status/memory, and chat via MCP; coding agents point straight at Unsloth's OpenAI/Anthropic-compatible HTTP API. Also: control panel (http://127.0.0.1:8765/), tray, frameless Windows app, and `unsloth-mcp delegate` — a local coding worker that edits in a throwaway clone and returns a tested patch (docs/local-worker.md).
- **Stack:** Python ≥3.11 (CI matrix 3.11/3.12/3.13), deps: mcp, httpx, psutil; optional extras: test (pytest), tray (pystray, Pillow), monitor (pywebview, nvidia-ml-py). Hatch build, package in `src/unsloth_mcp/`.
- **Testing commands:** `pip install -e ".[test]" && python -m pytest -q` (full suite ≈3 min on this host). CI: manual-checks.yml (pytest + pip-audit on Win+Ubuntu), pylint.yml (3.11/3.12/3.13), codeql, dependency-review.
- **Known risks / rules:**
  - `worker.run_test` runs the model's proposed code in a clone — keep `PYTHONDONTWRITEBYTECODE=1` in its env (stale-bytecode regression guard, see docs/engineering/REPAIR_HISTORY.md R-01) and keep tests capped by timeouts.
  - GPU assignments and the centralized model dir (user standard: `D:\MODELS`) must not be disturbed by code changes; config.example.toml documents settings.
  - Fork-sync tooling (sync_fork.py) touches other repos — dry-run before real runs.
  - Active local inference workloads share these GPUs (~22 GB used on both 3090s during this audit): never start benchmark/load tests that assume free VRAM.
- **Interfaces:** MCP stdio server (`unsloth_mcp.__main__`), HTTP control panel, tray app, `unsloth-mcp delegate` CLI.

## Agent Work Record

Append-only; never overwrite other agents' entries.

---

### ARS-20261225-003 — PR #29 CI failure: root-caused and fixed (stale bytecode in worker test rounds)

- **Agent:** Unsloth Studio lead agent · **Date:** 2026-12-25 01:45–02:05 -0500 · **Host:** DESKTOP-TTH7BLV, Python 3.14.7 venv (CI uses 3.11; failure reproduced on 3.14 → not version-specific)
- **Repo/branches:** unsloth-mcp; fix branch `eng/pr29-stale-pyc-fix` (1492177 + 146a7f1, stacks on PR #29 head); merge-state verification branch `eng/pr29-merge-verify` (PR head + origin/main 22fb265 + fix)
- **Severity:** Blocking (PR #29 red on both OS runners)
- **Problem:** PR #29 "Give small coding jobs to the local model" failed `python -m pytest -q` on ubuntu and windows: `test_worker.py::test_failure_goes_back_to_the_model` → `IndexError: pop from empty list` (fake engine asked for a 3rd reply; test allows 2).
- **Diagnosis (evidence-driven):** instrumented `delegate()` — round 2's `calc.py` on disk was correct (`return a + b`) yet the subprocess still failed the assert. Isolated repro proved CPython served **stale bytecode**: pyc validation = (source mtime in whole seconds, size); `a * b` → `a + b` is same-size, and the rewrite lands in the same second as the previous round's run → old pyc considered fresh → tests ran code the model never produced. Not a test bug — a real product bug in the new worker (phantom failures would burn model rounds on every same-size edit).
- **Fix:** `PYTHONDONTWRITEBYTECODE=1` in `run_test`'s subprocess env (no bytecode ever written in the clone → staleness impossible). Regression test poisons the pyc's recorded mtime if a cache ever appears, making the guard deterministic rather than a same-second race.
- **Verification:** worker suite 20/20 with fix; the exact CI-failing test re-fails with the fix stashed (causality proven); full suite on PR head: 158 passed / 4 skipped; full suite on merge state (CI-equivalent): see docs/engineering/TEST_RESULTS.md.
- **Files modified:** `src/unsloth_mcp/worker.py` (+7/-1), `tests/test_worker.py` (+regression test)
- **Remaining risks:** push to update PR #29 blocked (B-01 auth). Plan when unblocked: `git push origin eng/pr29-stale-pyc-fix:claude/project-thread-khahfj` (fast-forward, updates PR #29; no force).
- **Rollback:** revert 146a7f1; behavior returns to previous (broken) state.
- **Status:** COMPLETE locally; push pending auth.
- **Next action:** push fix to PR #29 branch; verify CI green; then review PR #21 (self-update, mergeable_state unknown) and dependabot PRs #24–#26 (clean, trivial bumps).
