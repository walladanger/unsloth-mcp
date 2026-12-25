# unsloth-mcp

### Optional local coding workflow

Launch with `unsloth-mcp --coding-model "C:\Models\coder.gguf" --coding-gpus 0,1`.
This selects a 32,768-token default with one slot, F16 KV and no MTP or engram offload.
Omit the GPU flag to retain configured GPU settings. The override lasts for this process.
Keep the flags in your launcher to reuse it. Your TOML and autoload choice stay unchanged.
Use `load_model` without overrides if the instance is idle, then check `server_status`.

To give the local model a small coding job in a repository and get back a tested patch to review,
use [`unsloth-mcp delegate`](docs/local-worker.md).

For independent local drafts, call `chat` with a focused `prompt` and a `coding_role`
of `gui`, `engine` or `packaging`. Send only relevant snippets without credentials.
Serialize calls on a single slot. The caller tracks progress, handles BLOCKED replies,
reviews changes and runs tests. These requests do not execute code, create persistent
agents or write to Studio chat history.

An MCP server that lets other apps control a local Unsloth inference engine, so Unsloth can
replace LM Studio and Ollama. It runs one large model across both GPUs (for example
Qwen4-35B-A3B UD-Q8_K_XL with 512K context) or two smaller models side by side, each on its
own GPU and its own API port.

There are two ways an app uses it:

- **Control (MCP).** Any MCP client (Claude Code, Claude Desktop, Codex, Opencode, agent
  frameworks) can load or unload a model, change the context size, check status and memory,
  and send one-off chat or completion requests.
- **Inference (HTTP).** Coding agents that need the model as their main LLM talk straight to
  Unsloth's own OpenAI- and Anthropic-compatible API. The `connection_info` tool gives the
  URL, and the section "Pointing apps at the model" below has the settings for each app.

Unsloth's API has no endpoint to load or unload a model or change its context, so this
server **supervises the engine process**. It starts `unsloth run` with the flags you ask for,
waits until the model answers, and stops the whole process tree to unload.

## Where the settings live

- **Control panel:** open `http://127.0.0.1:8765/` in a browser while `unsloth-mcp` is
  running. It shows memory on each GPU and free RAM, which models are loaded, and which
  preset fits right now. From there you can load a model (choosing the model, instance name,
  GPUs, preset and an optional context length), unload it, see its logs, and copy the URLs
  your apps need. It only answers on your own PC and refuses requests from other websites.
- **Panel styles:** the arrows at the top right step through the looks, and the button between
  them opens a drawer with all of them. Each browser remembers its choice. Five presets
  (Faceplate, Observatory, Thermal, Cloud forest, Blueprint) have a 3D scene driven by each
  GPU's memory, tabs, and their own motion. **Effects** in the drawer sets that to Full, Calm
  (a still picture) or Off. **Add a design system** takes the `tokens.json` of a design system
  repository; see [docs/design-systems.md](docs/design-systems.md). SmolAgent is still the
  default, and it follows your system's light or dark setting, or you can pin it to light or
  dark. The Revline styles are Garage, Telemetry, Studio Day and Studio Night, with colours
  taken from Revline's `RevTokens` presets. The Unsloth styles (follows system, Light, Dark)
  use Unsloth Studio's green, greys and 12px corners, with Inter for text. Unsloth's logo is
  their trademark, so it isn't shipped here: run `unsloth-mcp get-unsloth-logo` once to download
  it from Unsloth's GitHub into `~/.unsloth-mcp/brand/unsloth/`. The Unsloth styles then show it
  in the header and as the tab icon, and with `panel_style` set to an Unsloth style the tray icon
  becomes Unsloth's sticker with a status badge. Without it they show a text label instead.
  `[mcp] panel_style` in `config.toml` sets the default. The fonts (Barlow, JetBrains Mono,
  DM Sans, Inter and the presets' own; SIL OFL) and three.js (MIT) are bundled, so the panel works offline.
- **GPU status lights:** each GPU has its own colour (`[mcp] gpu_colors`, cyan for GPU 0,
  violet for GPU 1 and coral red for GPU 2 by default). While a model loads, the tray icon and the panel's status dots
  show that GPU's colour dimmed; once the model answers, the colour brightens with a faint glow,
  like a light switching on. A model spread over both GPUs shows one whole light per GPU, side by side, and
  the panel's memory bars use each GPU's colour too. Failed is still red and idle grey.
- **Tray popup and toasts:** left-click the tray icon for a small status window by the clock:
  one row per GPU in the PC with its light, what is loaded on it and its VRAM, then free VRAM
  and RAM, and Load, Unload all and Control panel buttons. GPUs without a configured colour
  are listed as not used. The tray also shows a Windows notification when a model starts
  loading, is ready, fails or is unloaded, and when the server stops or comes back
  (`[mcp] notifications = false` turns them off).
- **`config.toml`** (`%USERPROFILE%\.unsloth-mcp\config.toml`): your defaults and the presets.
  Edit it in a text editor and restart `unsloth-mcp`.
- **MCP tools:** any connected app (Claude Code, Codex and so on) can do everything the
  panel does. You can just ask, for example "load Qwen4 with the lean preset".

## Presets: "full" and "lean"

Loading picks a preset automatically (`preset = "auto"`). It measures free VRAM on the
3090s and free system RAM at that moment, then uses the first preset that fits:

| Preset | Context | KV cache | MoE experts in RAM | Picked when |
|---|---|---|---|---|
| full | 512K | q8_0 | none | at least 46 GB of VRAM and 24 GB of RAM are free |
| lean | 256K | q4_0 | 4 layers | otherwise (fallback) |

The thresholds are estimates. Tune them in `config.toml` after your first real loads. You can
also add more presets; "auto" checks them in file order. You can force one with
`load_model(preset="full")` or from the panel, and any setting passed explicitly, such as
`context_length`, overrides the preset.

### Loading from the panel

The panel's "Load models" card has three buttons for the three ways to load:

- **One model on one GPU:** pick a card (any of them, the 4070 included) and a model. It
  uses the `single` preset by default.
- **One model across several GPUs:** tick the cards to spread one model over. Cards on a
  slow PCIe slot (x4 or narrower, found from `nvidia-smi`) can be ticked for a test, after
  a warning, but are never picked automatically alongside faster cards.
- **A separate model on each GPU:** see below.

Every model in the lists is graded for the ticked cards: fits, tight fit, spills to RAM, or
too big. The rule is Unsloth Studio's (file size + 15% + 1 GB for context, 3% of each card
kept free), plus 0.5 GB for each extra card in a split. "Pick the GPUs for this model" does it
the other way round: it ticks the fewest fast cards that hold the chosen model. MCP clients get
the same from the `check_fit` tool.

The **GPU light colours** card sets each GPU's colour from presets, a colour box or an
eyedropper (Chrome or Edge) that picks any pixel on the screen. Colours you save there are kept
in `~/.unsloth-mcp/gpu_colors.json` and override `[mcp] gpu_colors`; the same card switches the
lights' gentle pulse on or off (`[mcp] pulse`).

### Online models

The **Online models** card lists Unsloth's GGUF repos on Hugging Face, most downloaded first,
with a search box. Click one to see every quant with its size, how it fits the GPUs ticked in
"Load models" (or, with none ticked, where it fits best on this PC), and whether it is already
on this PC. MTP and DFlash helper files are hidden behind a link.

Nothing downloads until you confirm it. "Download…" first shows the size, the folder it saves
to (`<model folder>/<repo name>/...`, one of `[models] dirs`) and the free space on that drive;
the download starts only when you press the button with that size on it. One download runs at
a time, each file is checked against Hugging Face's SHA-256, and a stopped download resumes
from its partial file. Set `HF_TOKEN` for gated or private repos.

MCP clients get `list_online_models`, `download_model` and `download_status`. By default
`download_model` only returns the plan for the user to approve in the panel; set
`[online] allow_agent_downloads = true` to let an agent start one itself (it must pass the
plan's exact `size_bytes` as `confirm_bytes`). `[online] authors` sets whose repos are listed
(default `["unsloth"]`), and `[online] enabled = false` turns the card off.

### Fine-tuning

Training runs inside the Unsloth Studio app; the **Fine-tuning** card and the training tools
watch and control it through Studio's own API. The card shows each step the first time:

1. Open Unsloth Studio. The card finds it on ports 8888 to 8908 (or set `[studio] url`).
2. In Studio, go to Settings > API & Deploy, press **Create token** and leave it on Full access.
3. Paste the token into the card. Studio checks it, then it is kept as plain text in
   `~/.unsloth-mcp/studio_key.json`, on this PC only. **Disconnect from Studio** forgets it.

Then choose a model, the examples to learn from and a length, and press **Review the run**. For
a first try, keep the smallest model, the practice data and the quick test. When a run is done,
**Save it for chatting** turns it into a GGUF that Studio's chat can load.

An MCP client can't start a run. `start_training` puts a request in the panel with the model,
dataset, settings, Studio's memory estimate and the loaded models it would unload. Nothing
happens until you press **Start training**. Then the models on those GPUs are unloaded and
the run starts. While it runs, unsloth-mcp refuses to load a model on the same GPUs. (That only
covers runs started from the panel, not ones you start in Studio itself.) Like the rest of the
panel, the Start button has no password: a program with full access to your PC could press it.

Stopping a run saves it so far. Exports go to a new folder in Studio's exports folder and are
never uploaded. On Windows, Studio trains across two GPUs by splitting the layers between them.

### Speed tests

"Speed test" on a loaded model sends one fixed prompt and records generation and prompt
speed in tokens per second, from llama-server's own timings. Each result keeps the model, the
GPUs (slow-slot cards marked), the split and the context, in `~/.unsloth-mcp/speed_log.jsonl`,
and the **Speed results** card lists them with the fastest in bold. To see what the 4070 adds
or costs in a three-card split, load the model on the two 3090s, run a speed test, then tick
the 4070 too, load again and run another. MCP clients can use the `speed_test` tool.

### One model per GPU

Besides one big model over both 3090s, you can run a separate model on each card. In the
panel's "Load models" card, choose "A separate model on each GPU", tick the GPUs (the two 3090s by default; the 4070 too if
you want a third model), pick a model and context for each, then Load two (or Load all
three). Each model gets its own port, and the built-in `single` preset (64K context, q8 KV,
no MTP) keeps the big-model presets off small models. The tray's "Load last
one-model-per-GPU setup" starts the same setup again. A 24 GB card fits models up to about
18 GB with room for context; MCP clients can do the same with `three_gpu_profile`.

### Measuring the thresholds on your PC

Close the MCP server and Unsloth Studio first, so nothing else holds the GPUs, then run:

```powershell
unsloth-mcp measure
```

It lists the GPUs, free VRAM and RAM, and every GGUF it finds in your model folders (and in
`D:\Models` and `D:\Unsloth`). Then it loads the model once with each preset, records how much
VRAM and RAM the load really took, times one short reply, and unloads. At the end it prints
suggested `min_free_vram_gb` and `min_free_ram_gb` values (what the load used plus 1 GB of
VRAM and 2 GB of RAM of headroom) and saves a JSON report in `~/.unsloth-mcp/`.

- `unsloth-mcp measure --preset full` tests one preset.
- `unsloth-mcp measure --gpus 4070 --model <a smaller model>` measures a model on the 4070 on
  its own, for this run only (config.toml is not changed). `--tensor-split` sets the share per
  GPU the same way. Don't split one model across the 3090s and the 4070: the 4070 is on a
  PCIe x1 slot, so it would slow the whole model down.
- `--model` takes a name from the list. MTP heads and DFlash drafts (`mtp-*`, `dflash-*`,
  `*-DFlash2-*`) are marked as helpers and never picked by a partial name, and the same
  file in two folders counts once.
- `unsloth-mcp measure --scan-only` only lists GPUs, memory and model folders.
- It never downloads a model: if the model is not in a configured folder, it skips the load test.

If a preset loads but its speed is far below the others, Windows may have spilled VRAM into
shared system memory. Treat that preset as not fitting.

### The app

The control panel can run as a Windows app, in a window of its own without a frame:

```powershell
.venv\Scripts\pip install ".[app]"
.\scripts\install-app.ps1            # adds it to the Start menu; -Desktop adds a desktop icon, -Remove undoes both
```

Open **Unsloth control** from the Start menu, or **Open control panel** in the tray menu. It is the same
panel as in the browser, with the same styles. Drag it by its header, pull any edge, double-click the header
to maximise, or press F11 for full screen. It remembers its size and the style you pick in it.

If the server is not running, the app starts the tray, which starts the server. Closing the window leaves
both running, so loaded models stay loaded; use **Quit** in the tray to stop them. **Open in browser** in the
tray menu still opens the browser.

### The monitor

The Memory card shows every GPU, and its two buttons open the monitor: load, memory, temperature and
power for each GPU, plus CPU and RAM, in the style you picked.

- **Expand** fills the page and adds two minutes of history. Esc closes it.
- **Own window** opens it apart from the browser, without a frame: drag it by the top, pull any edge,
  minimise, full screen (or double-click the top) and close. It shrinks to fit when small.
- In styles with a 3D scene, drag the card's bottom edge to change its height. Double-click resets it.

The frameless window needs the same install as [the app](#the-app). Without it, the button opens a normal
browser window.

It uses the WebView2 that comes with Windows 11, draws 20 frames a second, and stops while minimised. Set
**Effects** to Calm or Off to use less. GPU readings are taken in the server, once a second at most
however many monitors are open, and not at all when none is. How to check the numbers against other
tools is planned in [docs/monitor-verification.md](docs/monitor-verification.md) and has not been done yet.

## Tools

| Tool | What it does |
|---|---|
| `server_status` | Each loaded model: state (starting / ready / failed), settings, port, GPUs, load time; plus memory on every GPU |
| `list_presets` | The presets, whether each fits in the memory free right now, and which one "auto" would pick |
| `list_local_models` | GGUF files in your model folders (split files grouped, mmproj skipped) |
| `load_model` | Load a model into a named instance (`main` by default) using a preset, with optional overrides: context length, GPUs, KV cache type, MoE expert offload, MTP, engram offload, extra llama-server flags |
| `unload_model` | Stop one instance, or all of them, and free VRAM and RAM |
| `chat` | Chat request to an instance, with Qwen thinking on or off |
| `complete` | Raw text completion |
| `get_logs` | An instance's recent engine output, for when a load fails |
| `training_status` | The fine-tuning run in Unsloth Studio: step, loss, time left, and what became of the last request |
| `list_training_runs` | Past runs, or one run's settings and loss curve |
| `list_datasets` | Datasets Studio has on this PC, or a check of one dataset's format |
| `start_training` | Asks you to start a run; it waits in the panel until you press Start |
| `stop_training` | Stop the run and save it so far, or take back a request |
| `list_checkpoints`, `export_model`, `export_status` | Export a trained model to GGUF, merged 16-bit or LoRA files on this PC |
| `connection_info` | OpenAI and Anthropic base URLs and model id for each loaded model |

## One big model or two smaller ones

- **One big model:** `load_model()` uses the defaults: your Qwen4 file, 512K, both 3090s.
- **Up to three models by default:** see [three-GPU setup](docs/three-gpu.md). For two models, give each one its own instance name and GPU, for example
  `load_model(model="<first>", instance="main", gpus=["1"])` and
  `load_model(model="<second>", instance="small", gpus=["2"])`.
  The first gets port 8888 and the second 8889. `server_status` shows the GPU numbers, and
  `load_model` warns if two models share a GPU.
- GPUs are picked by name fragment (`"3090"`) or by nvidia-smi number. The server sets
  `CUDA_DEVICE_ORDER=PCI_BUS_ID` so the numbers match nvidia-smi, and the default "3090" filter
  leaves the 4070 available for an explicit assignment.

## Install (Windows)

You need Python 3.11 or newer and Unsloth (Studio or Desktop) installed, so that
`unsloth run` works in a terminal.

```powershell
cd <this folder>
py -m venv .venv
.venv\Scripts\pip install .
mkdir $HOME\.unsloth-mcp
copy config.example.toml $HOME\.unsloth-mcp\config.toml
notepad $HOME\.unsloth-mcp\config.toml   # set model folders, model, port
.venv\Scripts\unsloth-mcp
```

The MCP endpoint is then `http://127.0.0.1:8765/mcp`, and the control panel is at
`http://127.0.0.1:8765/`. Keep this one process running. Every
app connects to it, so they all share the one loaded model instead of each starting its own.
Close Unsloth Studio's own server first, or give the two different ports.

## Start with Windows (tray icon)

```powershell
.\scripts\install-startup.ps1          # start at sign-in, and start it now
.\scripts\install-startup.ps1 -Load    # ...and load the default model at sign-in
.\scripts\install-startup.ps1 -Remove  # stop starting at sign-in
```

This runs `unsloth-mcp-tray`, which starts the server without a console window and puts an
icon in the notification area. The icon is green when a model is ready, amber while one loads,
grey when nothing is loaded and red if a load failed or the server is down; hover for which
model is loaded. Its menu opens the control panel, loads the model (with the default preset or
a named one), unloads everything, and opens the server log (`~/.unsloth-mcp/server.log`).
**Quit** unloads every model before stopping the server, so nothing is left holding VRAM. If a
server is already running, the tray uses it and leaves it running when you quit.

To run it in a console instead, double-click `scripts\start-unsloth-mcp.cmd`.

## Connecting MCP clients

Ready-made files for each app, including launchers that run Claude Code or Codex on the local
model in one window only, are in [examples/clients](examples/clients/README.md).

- **Claude Code:** `claude mcp add --transport http unsloth http://127.0.0.1:8765/mcp`
- **Codex** (`~/.codex/config.toml`):
  ```toml
  [mcp_servers.unsloth]
  url = "http://127.0.0.1:8765/mcp"
  ```
- **Claude Desktop** (`claude_desktop_config.json`). Desktop's config file launches
  commands, so bridge it to the shared server:
  ```json
  { "mcpServers": { "unsloth": { "command": "npx", "args": ["mcp-remote", "http://127.0.0.1:8765/mcp"] } } }
  ```
- **Anything else that speaks streamable HTTP MCP:** use the URL above.
- `unsloth-mcp --stdio` exists for a client that can only launch a stdio server. Each copy
  runs its own engine, though, so use it only when a single app is the only user.

## Pointing apps at the model (inference)

Call `connection_info` to get the exact values. With the defaults they are:

- OpenAI-compatible base URL: `http://127.0.0.1:8888/v1`
- Anthropic-compatible base URL: `http://127.0.0.1:8888`
- API key: your `sk-unsloth-...` key (Unsloth Settings, then API)

Example for **Claude Code** against the local model:

```powershell
$env:ANTHROPIC_BASE_URL="http://127.0.0.1:8888"
$env:ANTHROPIC_AUTH_TOKEN="sk-unsloth-..."
$env:ANTHROPIC_MODEL="<model id from connection_info>"
claude
```

Set these per terminal, so that a cloud Claude Code session in another window is unaffected.
Codex, Opencode and agent frameworks take a custom OpenAI-compatible provider with the
base URL and key above.

The ChatGPT and Claude apps (web and desktop) always use their own cloud model for the chat
itself. They can use the local model only through this MCP server's `chat` tool.

## Will the 62GB model fit? (2x 3090 = 48GB VRAM, 64GB RAM)

This is not tested yet, and the numbers below are estimates. The Q8 file is 62GB. About 20GB
of it is Qwen4's engram embeddings, which `offload_engram` keeps in system RAM, so roughly
42GB goes to the two GPUs. That leaves about 6GB of VRAM for the 512K KV cache and working
buffers. That may be enough if Qwen4 keeps the hybrid linear attention of Qwen3.5/3.6, but it
must be measured. If the load fails with out-of-memory:

1. Raise `n_cpu_moe` (try 4, then 8). Some MoE experts move to RAM. It's slower, but it fits.
2. Use `cache_type_k`/`cache_type_v = "q4_0"`, or a smaller `context_length`.
3. Use the UD-Q6_K_XL file (52GB) instead of Q8.

## Settings that matter for 512K context

All of these can be set in `config.toml` defaults or per `load_model` call.

- `context_length`: 524288 is 512K. Qwen4's native window is 1M.
- `cache_type_k` and `cache_type_v`: `q8_0` (the default here) roughly halves KV-cache memory
  compared with f16, and `q4_0` halves it again with some quality cost.
- `parallel`: the number of requests served at the same time. **The context is split between
  slots**, so 512K with `parallel = 4` gives each request 128K. To serve several agents at once
  with long context each, raise both together. You can also try llama.cpp's `--kv-unified`
  flag through `extra_args`, which lets the slots share one pool.
- `mtp`: Qwen4's multi-token-prediction draft decoding, roughly 1.3x faster.
- `offload_engram`: keeps Qwen4's 20B engram embeddings in system RAM. Unsloth says this
  saves about 30% of VRAM.

## If `unsloth run` will not take a local file, or two copies conflict

The default passes your local GGUF path to `unsloth run --model`. If your Unsloth version
only accepts Hugging Face names, you have two options. You can set `model` to
`unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL`, which uses Unsloth's download cache. Or you can set
`backend = "llama-server"` and point `command` at the `llama-server.exe` that ships with
Unsloth, which loads the file directly. The same switch helps if two `unsloth run`
processes at once turn out to clash, which hasn't been tested yet.

## Keeping forks up to date

A daily job updates walladanger/unsloth, and any other fork you list, from the original project. See [docs/fork-sync.md](docs/fork-sync.md).

## Development

```bash
pip install -e .[test]
pytest
```

The tests run the real MCP server over HTTP against `tests/fake_engine.py`, a stand-in for
`unsloth run`.

See [connecting your apps](examples/clients/README.md) for ready-made configs (Claude Code, Claude Desktop, Codex, OpenCode, Microsoft UFO, Atomic Agents) and the private Android connection pattern.
