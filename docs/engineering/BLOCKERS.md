# BLOCKERS — unsloth-mcp

## B-01 · GitHub auth absent host-wide (shared)

Fix branch and docs branch are committed locally and push-ready; PR updates/merges need one-time `gh auth login --hostname github.com --git-protocol https --web --scopes repo,workflow` by Warwick. Anonymous reads work (public repo), so CI/PR state remains observable meanwhile.
