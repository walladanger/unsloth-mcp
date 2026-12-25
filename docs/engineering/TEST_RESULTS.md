# TEST_RESULTS — unsloth-mcp

Runs 2026-12-25, DESKTOP-TTH7BLV, venv Python 3.14.7 (CI pins 3.11 — failure was version-independent).

| Suite | State | Result |
|---|---|---|
| Repro of CI failure | PR head 1492177, merge with main | FAILED as CI reported: `test_failure_goes_back_to_the_model` IndexError |
| Worker suite with fix | `eng/pr29-stale-pyc-fix` | **20/20 PASS** |
| Causality check | fix stashed | CI-failing test FAILED again; regression test FAILED deterministically (pyc-poison branch) |
| Full suite, PR head + fix | 162 tests | **158 passed, 4 skipped, 0 failed** (2:55) |
| Full suite, merge state (PR+main+fix) | CI-equivalent | **172 passed, 1 skipped, 0 failed** (2:59, completed 02:00 -0500) |
| pip-audit | — | not run locally (network advisory DB); CI gate covers it |

Honesty note: all results from actual runs captured this session; Linux leg deferred to CI.
