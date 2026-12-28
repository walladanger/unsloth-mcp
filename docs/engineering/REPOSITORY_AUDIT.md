# REPOSITORY_AUDIT — unsloth-mcp

Audited 2026-12-25 01:45–02:15 -0500 · Agent: Unsloth Studio lead session

## Identity resolution (task §2)

No `unsloth-mc` directory or remote exists; `D:\GitHub\unsloth-mcp` with remote https://github.com/walladanger/unsloth-mcp.git is the Unsloth MCP integration repo → this is the intended P5 repository. Documented here per instructions.

## Baseline

| Item | State |
|---|---|
| Visibility | PUBLIC (API 200; anonymous fetch + Actions API reads work) |
| Local main | was 77759dd; fetched to origin/main 22fb265 (PR #30 merged: frameless control-panel app, tray without Pillow/pystray) |
| Working tree | clean, no uncommitted user work |
| Open PRs | #29 (local-model coding worker, **checks failing** — fixed on eng branch, see REPAIR_HISTORY R-01), #21 (self-update + rollback, mergeable unknown), #24/#25/#26 (dependabot action bumps, **clean**) |
| CI | manual-checks.yml (pytest+pip-audit, Win+Ubuntu), pylint (3.11/3.12/3.13), codeql, dependency-review — all green on main's recent runs (anonymous API read 01:45) |
| Docs | README.md thorough; docs/local-worker.md documents the delegate worker |
| GPUs | 2×3090 + 4070 heavily loaded with live inference (~22/22/10 GB) — no load/benchmark tests run this session |

## Findings

| ID | Severity | Finding | Status |
|---|---|---|---|
| F-01 | Blocking | PR #29 red on both OS runners: stale `__pycache__` bytecode across worker retry rounds → phantom test failures (IndexError in test) | FIXED on `eng/pr29-stale-pyc-fix` (146a7f1); regression test deterministic |
| F-02 | Info | PR #29 is 8 commits behind main (merged cleanly, verified) | No action needed; CI merges at test time |
| F-03 | Info | Dependabot PRs #24–#26 (checkout/cache/setup-python bumps) mergeable=clean | Review+merge after auth (trivial, no code risk) |
| F-04 | Info | PR #21 (self-update w/ rollback) mergeable_state unknown — needs check-runs read after auth | Queued |
| F-05 | Blocking (external) | B-01: no GitHub auth → cannot push fix to PR #29 branch or merge dependabot PRs | BLOCKED |

## Security notes (from code read this session)

- `worker.run_test` executes model-proposed code in a throwaway git clone with PYTHONPATH confinement and timeouts — reasonable containment for a local tool; the stale-bytecode fix (R-01) also removes a correctness hazard where tests validated code the model never produced.
- pip-audit runs in CI (dependency vulnerability gate) — good supply-chain practice, keep.
- No credentials found in repo; config via TOML + env; control panel binds 127.0.0.1 (local only).
