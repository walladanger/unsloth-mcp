# Building your own Studio for Windows

[Build my Studio](https://github.com/walladanger/unsloth-mcp/actions/workflows/build-my-studio.yml) turns the
`walladanger/production` branch of [your Unsloth fork](https://github.com/walladanger/unsloth) into a Windows
app. That branch holds your own changes plus Unsloth's latest, which the [daily job](fork-sync.md) brings in.

1. Open the workflow, choose **Run workflow**, and leave the branch as it is.
2. When it finishes, open the run and download from **Artifacts** at the bottom. You must be signed in to GitHub.
   Downloads are kept for 30 days.

| Download | What to do with it |
| --- | --- |
| `...-portable` | Right-click the zip, choose **Properties**, tick **Unblock**, then unzip it and run `my-unsloth-studio.exe`. Best for testing. |
| `...-setup.exe` | Run it. It installs for your user only and adds an entry to the Start menu and to installed apps. |

The app isn't signed, so Windows SmartScreen warns about it. Choose **More info**, then **Run anyway**.

The first start downloads the engine's parts (several GB). Both downloads share that engine, and a newer build
replaces it when you start it.

## Beside the standard Studio

| | Standard Studio | My Unsloth Studio |
| --- | --- | --- |
| App folder | `%LOCALAPPDATA%\Unsloth Studio (Desktop)` | `%LOCALAPPDATA%\My Unsloth Studio (Desktop)` |
| Engine and data | `%USERPROFILE%\.unsloth\studio` | `%USERPROFILE%\.my-unsloth\studio` |
| Updates | By itself, from Unsloth | Only when you install a newer build |
| `unsloth://` links | Opens them | Leaves them to the standard one |

They have separate settings and chats. Models in the Hugging Face cache are shared. Both can be open at once, but
they compete for the same graphics memory.

## How it works

`scripts/prepare_my_studio.py` changes a copy of the fork just before the build: names, folders, no signing, no
self-update, and an engine packed into the app. Nothing is committed to the fork. Each change must find the text it
replaces, so if Unsloth rewrites that part, the build stops and names the file instead of building the wrong thing.

A second job installs the result on a clean Windows PC, sets up the engine, starts both versions, and checks that
the standard Studio's folder is untouched. That PC has no graphics card, so test models on your own.
Its screenshots and logs are in `test-evidence`.
