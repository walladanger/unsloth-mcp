# WORK_QUEUE — unsloth-mcp

- [x] W-01 Identity resolution (unsloth-mc → unsloth-mcp) + baseline audit
- [x] W-02 Root-cause + fix PR #29 CI failure (stale bytecode) with deterministic regression test
- [x] W-03 AGENTS.md + engineering records (this branch `eng/docs-2026-12-25`)
- [~] W-04 Push fix to PR #29 branch + verify CI green (BLOCKED B-01; command ready: `git push origin eng/pr29-stale-pyc-fix:claude/project-thread-khahfj`)
- [~] W-05 Push docs branch + PR (BLOCKED B-01)
- [ ] W-06 After auth: review dependabot PRs #24–#26 (clean bumps) and merge if green
- [ ] W-07 After auth: read PR #21 check-runs (self-update + rollback) and triage
- [ ] W-08 Keep pip-audit gate; consider adding pytest shard for 3.14 when upstream supports it (optional)
