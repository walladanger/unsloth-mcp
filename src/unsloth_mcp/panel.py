"""A small browser control panel, served by the MCP server at http://127.0.0.1:8765/."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer

    from .server import Controller

_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}


def _same_origin(request: Request) -> bool:
    """Refuse changes requested by other websites open in the same browser."""
    origin = request.headers.get("origin")
    if origin is None:
        return True  # not sent by a browser page (curl, scripts)
    o = urlparse(origin)
    host = request.headers.get("host", "")
    return o.netloc == host or (o.hostname in _LOCAL_HOSTS and
                                 host.split(":")[0] in _LOCAL_HOSTS and
                                 str(o.port) == host.rsplit(":", 1)[-1])


async def _json_body(request: Request) -> dict[str, Any]:
    if "application/json" not in request.headers.get("content-type", ""):
        raise ValueError("Send JSON (Content-Type: application/json).")
    data = await request.json()
    if not isinstance(data, dict):
        raise ValueError("Body must be a JSON object.")
    return data


def _err(exc: Exception, code: int = 400) -> JSONResponse:
    return JSONResponse({"error": str(exc) or exc.__class__.__name__}, status_code=code)


LOAD_FIELDS = {"model", "instance", "preset", "context_length", "gpus", "cache_type_k",
               "cache_type_v", "n_cpu_moe", "parallel", "mtp", "offload_engram", "wait_seconds"}


def add_panel_routes(mcp: MCPServer, ctl: Controller) -> None:
    @mcp.custom_route("/", methods=["GET"], include_in_schema=False)
    async def index(_request: Request) -> Response:
        return HTMLResponse(PAGE)

    @mcp.custom_route("/api/state", methods=["GET"], include_in_schema=False)
    async def state(_request: Request) -> Response:
        try:
            return JSONResponse({
                "status": await ctl.status(),
                "presets": await ctl.presets(),
                "models": await ctl.models(),
                "connections": await ctl.connection_info(),
                "defaults": {"model": ctl.cfg.defaults.model, "gpus": ctl.cfg.defaults.gpus,
                             "preset": ctl.cfg.defaults.preset},
            })
        except Exception as exc:  # noqa: BLE001  shown in the panel
            return _err(exc, 500)

    @mcp.custom_route("/api/load", methods=["POST"], include_in_schema=False)
    async def load(request: Request) -> Response:
        if not _same_origin(request):
            return _err(PermissionError("Cross-site request refused."), 403)
        try:
            body = await _json_body(request)
            unknown = set(body) - LOAD_FIELDS
            if unknown:
                raise ValueError(f"Unknown field(s): {sorted(unknown)}")
            body.setdefault("wait_seconds", 0)
            return JSONResponse(await ctl.load(**body))
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @mcp.custom_route("/api/unload", methods=["POST"], include_in_schema=False)
    async def unload(request: Request) -> Response:
        if not _same_origin(request):
            return _err(PermissionError("Cross-site request refused."), 403)
        try:
            body = await _json_body(request)
            return JSONResponse(await ctl.unload(body.get("instance")))
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @mcp.custom_route("/api/logs", methods=["GET"], include_in_schema=False)
    async def logs(request: Request) -> Response:
        instance = request.query_params.get("instance", "main")
        return JSONResponse(ctl.logs(instance, 200))


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Unsloth control panel</title>
<style>
  :root { --bg:#f6f7f9; --card:#fff; --ink:#1d2330; --muted:#6a7282; --line:#e3e6eb;
          --accent:#2f6fde; --ok:#1f8a4c; --warn:#b7791f; --bad:#c53030; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#14171c; --card:#1c2027; --ink:#e7eaf0; --muted:#98a1b0; --line:#2c323c;
            --accent:#6c9cf0; --ok:#48bb78; --warn:#ecc94b; --bad:#fc8181; } }
  * { box-sizing:border-box; }
  body { margin:0; font:14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif;
         background:var(--bg); color:var(--ink); }
  header { padding:18px 24px 6px; }
  h1 { font-size:20px; margin:0; }
  header p { margin:4px 0 0; color:var(--muted); }
  main { display:grid; grid-template-columns:repeat(auto-fit, minmax(360px, 1fr));
         gap:16px; padding:16px 24px 32px; }
  section { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px; }
  h2 { font-size:15px; margin:0 0 12px; }
  .bar { height:8px; background:var(--line); border-radius:4px; overflow:hidden; margin:4px 0 10px; }
  .bar > div { height:100%; background:var(--accent); }
  .row { display:flex; justify-content:space-between; gap:8px; }
  .muted { color:var(--muted); }
  .pill { display:inline-block; padding:1px 8px; border-radius:99px; font-size:12px;
          border:1px solid currentColor; }
  .ready { color:var(--ok); } .starting { color:var(--warn); } .failed { color:var(--bad); }
  .stopped, .external { color:var(--muted); }
  .inst { border-top:1px solid var(--line); padding:10px 0; }
  .inst:first-of-type { border-top:0; padding-top:0; }
  label { display:block; margin:10px 0 4px; font-weight:600; font-size:13px; }
  input, select { width:100%; padding:7px 9px; border:1px solid var(--line); border-radius:6px;
                  background:var(--bg); color:var(--ink); font:inherit; }
  button { margin-top:12px; padding:8px 14px; border-radius:6px; border:1px solid var(--accent);
           background:var(--accent); color:#fff; font:inherit; cursor:pointer; }
  button.secondary { background:transparent; color:var(--accent); margin:6px 6px 0 0; padding:4px 10px; }
  button:disabled { opacity:.5; cursor:default; }
  .preset { border:1px solid var(--line); border-radius:8px; padding:8px 10px; margin-bottom:8px; }
  .preset.pick { border-color:var(--accent); }
  code, pre { font:12px/1.4 ui-monospace, Consolas, monospace; }
  pre { background:var(--bg); border:1px solid var(--line); border-radius:6px; padding:8px;
        max-height:300px; overflow:auto; white-space:pre-wrap; }
  #msg { min-height:20px; margin-top:8px; }
  .grid2 { display:grid; grid-template-columns:1fr 1fr; gap:0 10px; }
</style>
</head>
<body>
<header>
  <h1>Unsloth control panel</h1>
  <p>Load and unload local models. Defaults and presets live in config.toml.</p>
</header>
<main>
  <section>
    <h2>Memory</h2>
    <div id="mem"><span class="muted">Loading…</span></div>
  </section>

  <section>
    <h2>Loaded models</h2>
    <div id="instances"><span class="muted">Loading…</span></div>
  </section>

  <section>
    <h2>Load a model</h2>
    <label for="model">Model</label>
    <select id="model"></select>
    <div class="grid2">
      <div><label for="instance">Instance name</label><input id="instance" value="main"></div>
      <div><label for="gpus">GPUs</label><input id="gpus" placeholder="3090"></div>
    </div>
    <label for="preset">Preset</label>
    <select id="preset"></select>
    <label for="ctx">Context length (optional, overrides the preset)</label>
    <input id="ctx" type="number" min="1024" step="1024" placeholder="e.g. 524288">
    <button id="loadBtn">Load</button>
    <div id="msg" class="muted"></div>
  </section>

  <section>
    <h2>Presets right now</h2>
    <div id="presets"><span class="muted">Loading…</span></div>
  </section>

  <section>
    <h2>Connect your apps</h2>
    <div id="conn"><span class="muted">Nothing loaded.</span></div>
  </section>

  <section id="logBox" hidden>
    <h2 id="logTitle">Logs</h2>
    <pre id="logs"></pre>
  </section>
</main>
<script>
const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag);
  if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
let firstLoad = true;

async function api(path, body) {
  const opts = body ? {method:"POST", headers:{"Content-Type":"application/json"},
                       body:JSON.stringify(body)} : {};
  const r = await fetch(path, opts);
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || r.statusText);
  return data;
}

function bar(label, used, total) {
  const wrap = el("div");
  const row = el("div", "row");
  row.append(el("span", "", label),
             el("span", "muted", `${used.toFixed(1)} / ${total.toFixed(1)} GB`));
  const b = el("div", "bar"); const fill = el("div");
  fill.style.width = `${Math.min(100, 100 * used / total)}%`; b.append(fill);
  wrap.append(row, b); return wrap;
}

function render(s) {
  const st = s.status;
  // memory
  const mem = $("mem"); mem.replaceChildren();
  for (const g of st.gpus || []) {
    mem.append(bar(`GPU ${g.index}: ${g.name}`, g.used_mib / 1024, g.total_mib / 1024));
  }
  if (!st.gpus) mem.append(el("p", "muted", "nvidia-smi not found, so GPU memory is unknown."));
  mem.append(el("p", "muted",
    `Free on the default GPUs: ${st.free_vram_gb ?? "?"} GB VRAM. Free system RAM: ${st.free_ram_gb} GB.`));

  // instances
  const inst = $("instances"); inst.replaceChildren();
  const live = st.instances.filter(i => i.state !== "stopped");
  if (!live.length) inst.append(el("span", "muted", "No model loaded."));
  for (const i of live) {
    const d = el("div", "inst");
    const head = el("div", "row");
    head.append(el("strong", "", i.instance), el("span", `pill ${i.state}`, i.state));
    d.append(head);
    const o = i.load_options || {};
    const model = (o.model || "").split(/[\\\\/]/).pop();
    d.append(el("div", "", model));
    d.append(el("div", "muted",
      `${(o.context_length || 0).toLocaleString()} ctx · KV ${o.cache_type_k || "f16"} · ` +
      `MoE in RAM ${o.n_cpu_moe || 0} · GPUs ${(i.gpu_indices || ["all"]).join(",")} · ` +
      `${i.engine_url}` + (i.load_seconds ? ` · loaded in ${i.load_seconds}s` : "")));
    if (i.error) d.append(el("div", "failed", i.error));
    const un = el("button", "secondary", "Unload");
    un.onclick = async () => { un.disabled = true;
      try { await api("/api/unload", {instance:i.instance}); } catch (e) { $("msg").textContent = e.message; }
      refresh(); };
    const lg = el("button", "secondary", "Logs");
    lg.onclick = () => showLogs(i.instance);
    d.append(un, lg);
    inst.append(d);
  }

  // presets
  const p = s.presets; const pr = $("presets"); pr.replaceChildren();
  pr.append(el("p", "muted", p.auto_reason));
  for (const x of p.presets) {
    const d = el("div", "preset" + (x.name === p.auto_would_pick ? " pick" : ""));
    const head = el("div", "row");
    head.append(el("strong", "", x.name),
                el("span", `pill ${x.fits_now ? "ready" : "failed"}`, x.fits_now ? "fits now" : "too big now"));
    d.append(head, el("div", "", x.description),
             el("div", "muted", `Needs ${x.min_free_vram_gb} GB VRAM and ${x.min_free_ram_gb} GB RAM free.`));
    pr.append(d);
  }

  // form choices (filled once so typing is not overwritten)
  if (firstLoad) {
    const sel = $("model");
    const def = el("option", "", `Default: ${s.defaults.model}`); def.value = ""; sel.append(def);
    for (const m of s.models.models) {
      const op = el("option", "", `${m.name} (${m.size_gb} GB)`); op.value = m.path; sel.append(op);
    }
    const ps = $("preset");
    const auto = el("option", "", "auto: pick from free memory"); auto.value = "auto"; ps.append(auto);
    for (const x of p.presets) { const op = el("option", "", x.name); op.value = x.name; ps.append(op); }
    const none = el("option", "", "none: use config defaults only"); none.value = ""; ps.append(none);
    ps.value = s.defaults.preset;
    $("gpus").value = (s.defaults.gpus || []).join(",");
    firstLoad = false;
  }

  // connections
  const c = $("conn"); c.replaceChildren();
  for (const m of s.connections.models) {
    const d = el("div", "inst");
    d.append(el("strong", "", m.instance));
    d.append(el("div", "", "OpenAI base URL: "), el("code", "", m.openai_base_url));
    d.append(el("div", "", "Anthropic base URL: "), el("code", "", m.anthropic_base_url));
    d.append(el("div", "muted", `Model id: ${m.model_id ?? "(not ready yet)"}`));
    c.append(d);
  }
  if (!s.connections.models.length) c.append(el("span", "muted", "Nothing loaded."));
}

async function refresh() {
  try { render(await api("/api/state")); }
  catch (e) { $("msg").textContent = "Could not read state: " + e.message; }
}

async function showLogs(name) {
  const r = await api("/api/logs?instance=" + encodeURIComponent(name));
  $("logBox").hidden = false; $("logTitle").textContent = `Logs: ${name}`;
  $("logs").textContent = r.lines.join("\\n") || "(no output yet)";
}

$("loadBtn").onclick = async () => {
  const btn = $("loadBtn"); btn.disabled = true; $("msg").textContent = "Starting…";
  const body = { instance: $("instance").value.trim() || "main", preset: $("preset").value,
                 gpus: $("gpus").value.split(",").map(x => x.trim()).filter(Boolean) };
  if ($("model").value) body.model = $("model").value;
  if ($("ctx").value) body.context_length = parseInt($("ctx").value, 10);
  try {
    const r = await api("/api/load", body);
    $("msg").textContent = [r.preset_reason || (r.preset ? `Preset ${r.preset}.` : ""),
                            r.warning || "", r.error || "Loading; watch Loaded models."]
                           .filter(Boolean).join(" ");
  } catch (e) { $("msg").textContent = e.message; }
  btn.disabled = false; refresh();
};

refresh(); setInterval(refresh, 3000);
</script>
</body>
</html>
"""
