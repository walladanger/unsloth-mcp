# Keeping the Unsloth fork up to date

A daily job in this repository updates [walladanger/unsloth](https://github.com/walladanger/unsloth) from
[unslothai/unsloth](https://github.com/unslothai/unsloth). It only changes GitHub. The Studio installed on
your PC stays as it is until you update it yourself.

| Branch in the fork | What the job does |
| --- | --- |
| `main` | Kept as an exact copy of Unsloth's `main`. Don't commit to it. |
| `feat/native-mcp-gpu-selection` | Your version. Gets the new Unsloth code only if it merges cleanly and Studio's MCP loading and GPU placement tests pass. |
| `upstream-update` | Exists only while an update needs help. It feeds the pull request described below. |

When an update conflicts with your changes, or breaks those tests, your version is left alone. The job opens a
pull request in the fork, plus an issue here assigned to you, so that GitHub notifies you. Fix the problem on
`upstream-update` and choose **Create a merge commit**. Squashing or rebasing makes the same conflict come back.
The issue closes itself after the next good run.

## Setup

1. [Create the token](https://github.com/settings/personal-access-tokens/new?name=unsloth-fork-sync&description=Daily+update+of+my+Unsloth+fork&expires_in=366&contents=write&workflows=write&pull_requests=write).
   The link fills in the name, the one-year expiry and the three permissions (Contents, Workflows and Pull
   requests, all read and write). Under **Repository access**, choose **Only select repositories** and pick only
   `walladanger/unsloth`.
2. [Save it as a secret in this repository](https://github.com/walladanger/unsloth-mcp/settings/secrets/actions/new)
   named `UNSLOTH_FORK_TOKEN`.
3. If this repository has an Actions policy (**Settings > Actions > Policies**), allow the `schedule` and
   `workflow_dispatch` events for `.github/workflows/sync-unsloth-fork.yml`.
4. Open [the workflow](https://github.com/walladanger/unsloth-mcp/actions/workflows/sync-unsloth-fork.yml) and
   choose **Run workflow** for the first update.

Leave Actions turned off in the fork. Unsloth has dozens of its own workflows that would start running there.

GitHub pauses scheduled workflows in a public repository after 60 days without activity. If that happens, turn
it back on from the workflow's page.

## Why it works this way

- **It lives here, not in the fork.** A scheduled workflow must be on the default branch, so keeping it in the
  fork would stop `main` from being an exact copy.
- **It needs its own token.** The built-in Actions token can't write to another repository, and Unsloth's
  updates often change workflow files, which needs the Workflows permission.
- **The token is kept away from Unsloth's code.** The tests run in a separate job that never receives it.
- **It never force-pushes to `main` or your version.**

To follow a different branch, change `WORKING_BRANCH` at the top of `scripts/sync_fork.py`.
