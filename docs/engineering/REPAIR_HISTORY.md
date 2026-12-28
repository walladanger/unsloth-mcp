# REPAIR_HISTORY — unsloth-mcp (append-only)

## R-01 · 2026-12-25 · PR #29 CI failure: stale bytecode across worker retry rounds

- **Symptom:** `checks (ubuntu-latest)` + `checks (windows-latest)` failed on PR #29 head 1492177 at `python -m pytest -q`; `test_worker.py::test_failure_goes_back_to_the_model` → `IndexError: pop from empty list` (fake model engine received a 3rd request; test supplies 2).
- **Diagnosis:** instrumented `delegate()`; round-2 `calc.py` on disk was correct yet the subprocess asserted on old values. Isolated repro: CPython pyc validation = (source mtime whole-seconds, size); same-size edit within the same second ⇒ stale pyc served. `return a * b` → `return a + b` is exactly same-size. Root cause: `run_test` let test subprocesses write `__pycache__` into the clone.
- **Product impact beyond the test:** every real delegate job risked phantom "tests fail" rounds on same-size edits — burning model rounds and producing wrong failure reports.
- **Fix:** `PYTHONDONTWRITEBYTECODE=1` in run_test env (worker.py +7/-1). Regression test (`test_run_test_never_reuses_stale_bytecode`) poisons the pyc's recorded mtime if any cache appears → deterministic failure on regression instead of a same-second race.
- **Verification:** 20/20 worker tests with fix; CI-failing test re-fails with fix stashed (causality); full suite 158 passed/4 skipped on PR head; merge-state (CI-equivalent) suite result in TEST_RESULTS.md.
- **Branch:** `eng/pr29-stale-pyc-fix` = 1492177 + 146a7f1 (fast-forward push to `claude/project-thread-khahfj` planned; blocked by B-01).
