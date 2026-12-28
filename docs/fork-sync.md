# Keeping forks up to date

A daily job in this repository updates your forks from the projects they came from. So far that is
[walladanger/unsloth](https://github.com/walladanger/unsloth), from
[unslothai/unsloth](https://github.com/unslothai/unsloth). It only changes GitHub. The Studio installed on
your PC stays as it is until you update it yourself.
To get your version as a Windows app, see [Building your own Studio](build-my-studio.md).

| Branch in the fork | What the job does |
| --- | --- |
| `main` | Kept as an exact copy of Unsloth's `main`. Don't commit to it or merge Dependabot's pull requests into it. |
| `walladanger/production` | Your version. Gets the new Unsloth code only if it merges cleanly and Studio's MCP loading and GPU placement tests pass. |
| `feat/walladanger-production-edit` | Not touched by the job. It feeds your [pull request to Unsloth](https://github.com/unslothai/unsloth/pull/25034), and anything pushed to it shows up there, so put your own changes on `walladanger/production` instead. |
| `upstream-update` | Exists only while an update needs help. It feeds the pull request described below. |

When an update conflicts with your changes, or breaks those tests, your version is left alone. The job opens a
pull request in the fork, plus an issue here assigned to you, so that GitHub notifies you. Fix the problem on
`upstream-update` and choose **Create a merge commit**. Squashing or rebasing makes the same conflict come back.
The issue closes itself after the next good run.

## Adding another fork

1. Copy the `walladanger/unsloth` entry in `.github/workflows/sync-forks.yml` and change its values. Leave out
   `working-branch` if the fork has no changes of yours, and `test` if a clean merge is enough of a check.
2. [Edit the token](https://github.com/settings/personal-access-tokens) and add the fork under **Repository access**.

The original project must be public.

## Setup

1. [Create the token](https://github.com/settings/personal-access-tokens/new?name=fork-sync&description=Daily+update+of+my+forks&expires_in=366&contents=write&workflows=write&pull_requests=write).
   The link fills in the name, the one-year expiry and the three permissions (Contents, Workflows and Pull
   requests, all read and write). Under **Repository access**, choose **Only select repositories** and pick only
   the forks listed in the workflow.
2. [Save it as a secret in this repository](https://github.com/walladanger/unsloth-mcp/settings/secrets/actions/new)
   named `FORK_SYNC_TOKEN`.
3. If this repository has an Actions policy (**Settings > Actions > Policies**), allow the `schedule` and
   `workflow_dispatch` events for `.github/workflows/sync-forks.yml`.
4. Open [the workflow](https://github.com/walladanger/unsloth-mcp/actions/workflows/sync-forks.yml) and
   choose **Run workflow** for the first update.

If you rename your branch, change `working-branch` in `sync-forks.yml` to match.

Leave Actions turned off in the fork. Unsloth has dozens of its own workflows that would start running there.

GitHub pauses scheduled workflows in a public repository after 60 days without activity. If that happens, turn
it back on from the workflow's page.

## Why it works this way

- **It lives here, not in the fork.** A scheduled workflow must be on the default branch, so keeping it in the
  fork would stop `main` from being an exact copy.
- **It needs its own token.** The built-in Actions token can't write to another repository, and Unsloth's
  updates often change workflow files, which needs the Workflows permission.
- **The token is kept away from upstream code.** The tests run in a separate job that never receives it.
- **It never force-pushes to `main` or your version.**
