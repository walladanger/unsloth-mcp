const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};
const STATE_TAG = { ready: "ok", starting: "warn", failed: "bad", external: "acc", stopped: "" };
const fmtCtx = (n) => (n >= 1024 ? `${Math.round(n / 1024)}K` : String(n));
let firstLoad = true;
let gpuColors = {};

// ---- GPU status lights: each GPU has its own colour, dim while loading, lit when ready ----
function gpusOf(i) {
  const idx = (i.gpu_indices || []).map(String);
  return idx.length ? idx : Object.keys(gpuColors).sort((a, b) => a - b);
}
function lightFor(instances) {
  // {colours: [...], lit: bool} for the instances' GPUs, or null when no colour applies
  const per = {};
  for (const i of instances) {
    if (!["starting", "ready", "external"].includes(i.state)) continue;
    for (const g of gpusOf(i)) per[g] = (per[g] ?? true) && i.state !== "starting";
  }
  let keys = Object.keys(per).sort((a, b) => a - b);
  if (keys.some((g) => gpuColors[g])) keys = keys.filter((g) => gpuColors[g]);
  if (!keys.length) return null;
  return { colours: keys.map((g) => ({ c: gpuColors[g] || "#22C55E", lit: per[g] })),
           lit: keys.every((g) => per[g]) };
}
function paintLight(dot, light) {
  // one whole dot per GPU in use, side by side in GPU order; each dims while loading
  // and glows once that GPU is ready
  const cs = light.colours.map((x) => ({ ...x, fill: x.lit ? x.c : `color-mix(in srgb, ${x.c} 50%, black)` }));
  if (cs.length === 1) {
    dot.replaceChildren();
    dot.style.background = cs[0].fill;
    dot.style.setProperty("--glow", cs[0].lit ? cs[0].c : "transparent");
    dot.className = "dot gpu " + (cs[0].lit ? "lit" : "dim");
    return;
  }
  dot.style.background = "";
  dot.style.removeProperty("--glow");
  dot.className = "dot gpus";
  dot.replaceChildren(...cs.map((x) => {
    const d = document.createElement("i");
    d.className = "dot gpu " + (x.lit ? "lit" : "dim");
    d.style.background = x.fill;
    d.style.setProperty("--glow", x.c);
    return d;
  }));
}
function gpuTags(indices, gpus) {
  // "GPU 0 · RTX 3090" for each card the model runs on: its slot number and its name
  if (!indices || !indices.length) return [el("span", "tag", "all GPUs")];
  return indices.map((n) => {
    const g = (gpus || []).find((x) => String(x.index) === String(n));
    return el("span", "tag", g ? `GPU ${n} · ${g.name.replace(/^NVIDIA (GeForce )?/, "")}` : `GPU ${n}`);
  });
}
function clearLight(dot, cls) {
  dot.replaceChildren();
  dot.style.background = "";
  dot.className = cls;
}

// ---- style picker --------------------------------------------------------------
const pick = $("stylePick");
pick.value = document.documentElement.dataset.style || "smolagent";
function setFavicon(style) {
  // The Unsloth styles use Unsloth's sticker as the tab icon; the others keep the browser default.
  let link = document.querySelector("link[rel=icon]");
  if (style.startsWith("unsloth")) {
    if (!link) { link = document.createElement("link"); link.rel = "icon"; document.head.append(link); }
    link.href = "brand/unsloth/sticker-96.png";
  } else if (link) link.remove();
}
setFavicon(pick.value);
// Unsloth's logo is only there if it was fetched with `unsloth-mcp get-unsloth-logo`.
fetch("brand/unsloth/sticker-96.png", { method: "HEAD" })
  .then(r => { if (r.ok) document.documentElement.classList.add("has-unsloth-logo"); })
  .catch(() => {});
pick.onchange = () => {
  document.documentElement.dataset.style = pick.value;
  setFavicon(pick.value);
  try { localStorage.setItem("unsloth-panel-style", pick.value); } catch (e) {}
};

async function api(path, body) {
  const opts = body ? { method: "POST", headers: { "Content-Type": "application/json" },
                        body: JSON.stringify(body) } : {};
  const r = await fetch(path, opts);
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || r.statusText);
  return data;
}

function meter(label, used, total, colour) {
  const m = el("div", "meter");
  const row = el("div", "row");
  row.append(el("span", "", label), el("span", "val", `${used.toFixed(1)} / ${total.toFixed(1)} GB`));
  const p = el("div", "prog" + (used / total > 0.92 ? " hot" : ""));
  const fill = el("i");
  fill.style.width = `${Math.min(100, (100 * used) / total)}%`;
  if (colour) fill.style.background = colour;  // the GPU's own colour; .hot still turns it red
  p.append(fill);
  m.append(row, p);
  return m;
}

function copyBtn(text) {
  const b = el("button", "ghost", "Copy");
  b.onclick = async () => {
    try { await navigator.clipboard.writeText(text); b.textContent = "Copied"; }
    catch (e) { b.textContent = "Select it"; }
    setTimeout(() => (b.textContent = "Copy"), 1500);
  };
  return b;
}

function render(s) {
  const st = s.status;
  gpuColors = s.gpu_colors || {};

  // top status pill
  const live = st.instances.filter((i) => i.state !== "stopped");
  const dot = $("statusDot");
  if (!live.length) { clearLight(dot, "dot"); $("statusText").textContent = "No MCP-managed model"; }
  else {
    const busy = live.some((i) => i.state === "starting");
    const bad = live.some((i) => i.state === "failed");
    const light = bad ? null : lightFor(live);
    if (light) paintLight(dot, light);
    else clearLight(dot, "dot " + (bad ? "bad" : busy ? "busy" : "ok"));
    $("statusText").textContent = live.map((i) =>
      `${i.instance} ${i.state}` + (i.load_options ? ` · ${fmtCtx(i.load_options.context_length)}` : "")).join("  |  ");
  }

  // memory
  const mem = $("mem");
  mem.replaceChildren();
  for (const g of st.gpus || []) {
    mem.append(meter(`GPU ${g.index} · ${g.name.replace(/^NVIDIA (GeForce )?/, "")}`, g.used_mib / 1024,
                     g.total_mib / 1024, gpuColors[String(g.index)] ||
                     (Object.keys(gpuColors).length ? "var(--mute)" : undefined)));  // unused card: grey
  }
  if (!st.gpus) mem.append(el("p", "muted", "nvidia-smi not found, so GPU memory is unknown."));
  const free = el("div", "facts");
  free.append(el("span", "tag acc", `${st.free_vram_gb ?? "?"} GB VRAM free on the chosen GPUs`),
              el("span", "tag", `${st.free_ram_gb} GB RAM free`));
  mem.append(free);

  // loaded models
  const inst = $("instances");
  inst.replaceChildren();
  if (!live.length) inst.append(el("span", "muted", "No models managed by this MCP server. Models in Unsloth Studio or other apps are not listed here."));
  const occupied = (st.gpus || []).filter(g => g.used_mib >= 4096);
  if (occupied.length) {
    const detail = occupied.map(g => `GPU ${g.index}: ${(g.used_mib / 1024).toFixed(1)} GB in use`).join("; ");
    inst.append(el("p", "tag warn", `GPU memory in use: ${detail}. This may include models or other apps. Check those apps before loading another model; the MCP cannot identify or unload them from memory usage alone.`));
  }
  for (const i of live) {
    const d = el("div", "inst");
    const head = el("div", "head");
    const idot = el("span", "dot");
    const ilight = i.state === "failed" ? null : lightFor([i]);
    if (ilight) paintLight(idot, ilight); else if (i.state === "failed") idot.className = "dot bad";
    const h3 = el("h3", "", "");
    h3.append(idot, document.createTextNode(i.instance));
    head.append(h3, el("span", `tag ${STATE_TAG[i.state] || ""}`, i.state));
    d.append(head);
    const o = i.load_options || {};
    d.append(el("div", "name", (o.model || "").split(/[\\/]/).pop()));
    const f = el("div", "facts");
    f.append(el("span", "tag", `${fmtCtx(o.context_length || 0)} context`),
             el("span", "tag", `KV ${o.cache_type_k || "f16"}`),
             el("span", "tag", `MoE in RAM ${o.n_cpu_moe || 0}`),
             ...gpuTags(i.gpu_indices, st.gpus),
             el("span", "tag", i.engine_url.replace("http://", "")));
    if (i.load_seconds) f.append(el("span", "tag ok", `loaded in ${i.load_seconds}s`));
    d.append(f);
    if (i.error) d.append(el("div", "err", i.error));
    const btns = el("div", "btns");
    const un = el("button", "", "Unload");
    un.onclick = async () => {
      un.disabled = true;
      try { await api("/api/unload", { instance: i.instance }); } catch (e) { $("msg").textContent = e.message; }
      refresh();
    };
    const lg = el("button", "ghost", "Logs");
    lg.onclick = () => showLogs(i.instance);
    btns.append(un, lg);
    d.append(btns);
    inst.append(d);
  }

  // presets
  const p = s.presets;
  const pr = $("presets");
  pr.replaceChildren();
  pr.append(el("p", "why muted", p.auto_reason));
  const unset = p.presets.filter(x => !x.min_free_vram_gb && !x.min_free_ram_gb).map(x => x.name);
  if (unset.length)
    pr.append(el("p", "note warn", `${unset.join(" and ")} ${unset.length > 1 ? "have" : "has"} no free-memory minimum set yet, so the panel can't tell whether ${unset.length > 1 ? "they fit" : "it fits"}. Running \`unsloth-mcp measure\` on your PC sets these.`));
  for (const x of p.presets) {
    const d = el("div", "preset" + (x.name === p.auto_would_pick ? " pick" : ""));
    const head = el("div", "head");
    head.append(el("h3", "", x.name),
                el("span", `tag ${x.fits_now ? "ok" : "bad"}`, (!x.min_free_vram_gb && !x.min_free_ram_gb) ? "no minimum set" : (x.fits_now ? "threshold met" : "below threshold")));
    d.append(head, el("p", "", x.description),
             el("p", "muted small", (!x.min_free_vram_gb && !x.min_free_ram_gb) ? "No free-memory minimum set yet."
               : `Needs ${x.min_free_vram_gb} GB VRAM and ${x.min_free_ram_gb} GB RAM free.`));
    pr.append(d);
  }

  // load form choices, filled once so typing is not overwritten
  if (firstLoad) {
    const sel = $("model");
    const def = el("option", "", `Default: ${s.defaults.model}`);
    def.value = "";
    sel.append(def);
    for (const m of s.models.models) {
      const op = el("option", "", `${m.name} (${m.size_gb} GB)`);
      op.value = m.path;
      sel.append(op);
    }
    const ps = $("preset");
    const auto = el("option", "", "auto: pick from free memory");
    auto.value = "auto";
    ps.append(auto);
    for (const x of p.presets) { const op = el("option", "", x.name); op.value = x.name; ps.append(op); }
    const none = el("option", "", "none: config defaults only");
    none.value = "";
    ps.append(none);
    ps.value = s.defaults.preset;
    ps.dataset.default = s.defaults.preset ?? "auto";
    loader(st.gpus || [], s.models.models, s.defaults.gpus || []);
    firstLoad = false;
  }

  // connections
  const c = $("conn");
  c.replaceChildren();
  for (const m of s.connections.models) {
    const d = el("div", "conn");
    const head = el("div", "head");
    head.append(el("strong", "", m.instance), el("span", "muted small", `  model id: ${m.model_id ?? "not ready yet"}`));
    d.append(head);
    const kv = el("div", "kv");
    kv.append(el("span", "muted", "OpenAI"), el("code", "", m.openai_base_url), copyBtn(m.openai_base_url),
              el("span", "muted", "Anthropic"), el("code", "", m.anthropic_base_url), copyBtn(m.anthropic_base_url));
    d.append(kv);
    c.append(d);
  }
  if (!s.connections.models.length) c.append(el("span", "muted", "Nothing loaded."));
}

// ---- one model per GPU: two rows (one on each 3090) or three (plus the 4070) ----------

async function refresh() {
  try {
    const state = await api("/api/state");
    window.panelHealth("state.received");
    render(state);
    window.panelHealth("render.ready");
  } catch (e) {
    window.panelHealth("refresh.failed");
    clearLight($("statusDot"), "dot bad");
    $("statusText").textContent = "Refresh failed — see Diagnostics";
  }
}

async function showLogs(name) {
  const r = await api("/api/logs?instance=" + encodeURIComponent(name));
  $("logBox").hidden = false;
  $("logTitle").textContent = `Logs: ${name}`;
  $("logs").textContent = r.lines.join("\n") || "(no output yet)";
  $("logBox").scrollIntoView({ behavior: "smooth" });
}


refresh();
setInterval(refresh, 3000);

// ---- Load models: one card, three ways to load ---------------------------------------
// one:   a model on a single GPU (any card, the 4070 included)
// split: one big model spread across both 3090s (never the 4070: it sits on PCIe x1)
// each:  a separate model on each ticked GPU, each on its own port
const SLOW = /4070/;
const short = (g) => `GPU ${g.index} · ${g.name.replace(/^NVIDIA (GeForce )?/, "")}`;
const HELP = {
  one: "Pick a GPU and a model. Good for a smaller model, or the 4070 on its own.",
  split: "One large model spread over both 3090s, for the biggest models and the longest context.",
  each: "Tick the GPUs you want. Each runs its own model on its own port; nothing is split.",
};
async function loader(cards, models, defaults) {
  const fast = cards.filter((g) => !SLOW.test(g.name));
  let last = [];
  try { last = (await api("/api/triple/last")).assignments || []; } catch (e) {}
  let mode = localStorage.getItem("loadMode") || "split";
  if (mode === "split" && fast.length < 2) mode = "one";

  // "one": a radio per GPU
  const pick = $("gpuPick");
  pick.replaceChildren();
  cards.forEach((g, n) => {
    const lab = el("label", "gpu-tick");
    const r = document.createElement("input");
    r.type = "radio"; r.name = "oneGpu"; r.value = String(g.index); r.checked = n === 0;
    const dot = el("span", "dot");
    dot.style.background = gpuColors[String(g.index)] || "var(--mute)";
    lab.append(r, dot, document.createTextNode(" " + short(g)));
    r.onchange = setLabel;
    pick.append(lab);
  });

  // "each": a tick, model and context per GPU
  const rowsBox = $("tripleRows");
  rowsBox.replaceChildren();
  const rows = cards.slice(0, 3).map((card, index) => {
    const prev = last.find((a) => a.uuid === card.uuid);
    const use = document.createElement("input");
    use.type = "checkbox";
    use.checked = prev ? true : !last.length && !SLOW.test(card.name) && index < 2;
    const label = el("label", "pg-card");
    const dot = el("span", "dot");
    dot.style.background = gpuColors[String(card.index)] || "var(--mute)";
    label.append(use, dot, document.createTextNode(" " + short(card)));
    const model = document.createElement("select");
    model.add(new Option("Select local model", ""));
    for (const m of models) if (!m.helper) model.add(new Option(`${m.name} · ${m.size_gb} GB`, m.path));
    if (prev) model.value = prev.model;
    const ctx = document.createElement("input");
    ctx.type = "number";
    ctx.value = String(prev?.context || 65536);
    use.setAttribute("aria-label", `use GPU ${card.index}`);
    model.setAttribute("aria-label", `GPU ${card.index} model`);
    ctx.setAttribute("aria-label", `GPU ${card.index} context tokens`);
    rowsBox.append(label, model, ctx);
    const sync = () => { model.disabled = ctx.disabled = !use.checked; label.classList.toggle("off", !use.checked); };
    use.onchange = () => { sync(); setLabel(); };
    sync();
    return { use, read: () => ({ uuid: card.uuid, model: model.value, context: Number(ctx.value) }) };
  });
  const chosen = () => rows.filter((r) => r.use.checked).map((r) => r.read());
  const oneGpu = () => cards.find((g) => String(g.index) === pick.querySelector("input:checked")?.value);

  const btn = $("loadBtn");
  function setLabel() {
    btn.disabled = false;
    if (mode === "one") { const g = oneGpu(); btn.textContent = g ? `Load on ${short(g)}` : "Pick a GPU"; btn.disabled = !g; }
    else if (mode === "split") { btn.textContent = "Load across both 3090s"; btn.disabled = fast.length < 2; }
    else {
      const n = chosen().length;
      btn.textContent = n === 3 ? "Load all three" : n === 2 ? "Load two" : "Tick two or three GPUs";
      btn.disabled = n < 2;
    }
  }
  function setMode(m) {
    mode = m;
    localStorage.setItem("loadMode", m);
    for (const b of document.querySelectorAll(".modes button")) {
      const on = b.dataset.mode === m;
      b.classList.toggle("on", on);
      b.setAttribute("aria-checked", on ? "true" : "false");
      if (b.dataset.mode === "split") b.disabled = fast.length < 2;
      if (b.dataset.mode === "each") b.disabled = cards.length < 2;
    }
    $("modeHelp").textContent = HELP[m];
    $("singleForm").hidden = m === "each";
    $("eachForm").hidden = m !== "each";
    pick.hidden = m !== "one";
    $("instance").value = m === "one" ? `gpu-${"abc"[Number(oneGpu()?.index) || 0]}` : "main";
    // one card gets the single-card preset; a split goes back to the usual default
    const ps = $("preset");
    if (m === "one" && [...ps.options].some((o) => o.value === "single")) ps.value = "single";
    else if (m === "split" && ps.value === "single") ps.value = ps.dataset.default ?? "auto";
    setLabel();
  }
  for (const b of document.querySelectorAll(".modes button")) b.onclick = () => setMode(b.dataset.mode);
  pick.addEventListener("change", () => { if (mode === "one") $("instance").value = `gpu-${"abc"[Number(oneGpu()?.index) || 0]}`; });
  setMode(mode);

  btn.onclick = async () => {
    btn.disabled = true;
    const msg = $("msg");
    try {
      if (mode === "each") {
        const assignments = chosen();
        const plan = await api("/api/triple", { assignments, preview: true });
        if (!confirm(`${plan.note} Start ${assignments.length} local models, one per GPU?`)) return;
        msg.textContent = "Starting in sequence. Check Loaded models for progress.";
        await api("/api/triple", { assignments, preview: false });
        msg.textContent = `${assignments.length} endpoints ready.`;
        return;
      }
      msg.textContent = "Starting…";
      const gpus = mode === "one" ? [String(oneGpu().index)] : fast.map((g) => String(g.index));
      const body = { instance: $("instance").value.trim() || "main", preset: $("preset").value, gpus };
      if ($("model").value) body.model = $("model").value;
      if ($("ctx").value) body.context_length = parseInt($("ctx").value, 10);
      const r = await api("/api/load", body);
      msg.textContent = [r.preset_reason || (r.preset ? `Preset ${r.preset}.` : ""),
                         r.warning || "", r.error || "Loading. Watch Loaded models."].filter(Boolean).join(" ");
    } catch (e) { msg.textContent = e.message; }
    finally { setLabel(); refresh(); }
  };
}
