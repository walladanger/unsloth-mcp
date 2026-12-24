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
  m.style.setProperty("--pct", Math.round(Math.min(100, (100 * used) / total)));  // for gauges drawn by a style
  if (colour) m.style.setProperty("--gauge", colour);
  if (colour) fill.style.background = colour;  // the GPU's own colour; .hot still turns it red
  p.append(fill);
  m.append(row, p);
  return m;
}

function updateMeter(m, next) {
  // Keep the element on the page and change its numbers, so a style can animate the difference.
  m.style.setProperty("--pct", next.style.getPropertyValue("--pct"));
  const gauge = next.style.getPropertyValue("--gauge");
  if (gauge) m.style.setProperty("--gauge", gauge); else m.style.removeProperty("--gauge");
  m.querySelector(".row").replaceWith(next.querySelector(".row"));
  m.querySelector(".prog").className = next.querySelector(".prog").className;
  m.querySelector(".prog i").style.cssText = next.querySelector(".prog i").style.cssText;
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

function drawMemory(st) {
  const mem = $("mem");
  const meters = [...mem.querySelectorAll(".meter")], gauges = [];
  for (const g of st.gpus || []) {
    gauges.push(meter(`GPU ${g.index} · ${g.name.replace(/^NVIDIA (GeForce )?/, "")}`, g.used_mib / 1024,
                     g.total_mib / 1024, gpuColors[String(g.index)] ||
                     (Object.keys(gpuColors).length ? "var(--mute)" : undefined)));  // unused card: grey
  }
  const same = gauges.length > 0 && meters.length === gauges.length;
  if (same) {
    meters.forEach((m, n) => updateMeter(m, gauges[n]));
    mem.querySelector(".facts").remove();
  } else mem.replaceChildren(...gauges);
  if (!st.gpus) mem.append(el("p", "muted", "nvidia-smi not found, so GPU memory is unknown."));
  const free = el("div", "facts");
  free.append(el("span", "tag acc", `${st.free_vram_gb ?? "?"} GB VRAM free on the chosen GPUs`),
              el("span", "tag", `${st.free_ram_gb} GB RAM free`));
  mem.append(free);
}

function render(s) {
  const st = s.status;
  gpuColors = s.gpu_colors || {};
  document.documentElement.classList.toggle("no-pulse", s.pulse === false);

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

  if (!window.monitor.on) drawMemory(st);  // while expanded, the monitor draws its own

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
    d.dataset.name = i.instance;
    d.dataset.state = i.state;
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
    if (i.state === "ready" || i.state === "external") {
      const sp = el("button", "ghost", "Speed test");
      sp.onclick = () => runSpeed(i.instance, sp);
      btns.append(sp);
    }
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
    loader(st.gpus || [], s.models.models, s.defaults.gpus || [], s.defaults.model);
    lightsEditor(st.gpus || []);
    onlineModels(st.gpus || []);
    loadSpeed();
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
  window.panelFx.status(st, gpuColors);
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
  window.panelFx.reveal("logBox");
  $("logBox").scrollIntoView({ behavior: "smooth" });
}


refresh();
setInterval(refresh, 3000);
document.addEventListener("monitor-closed", refresh);

// ---- Load models: one card, three ways to load ---------------------------------------
// one:   a model on a single GPU
// split: one model spread across the ticked GPUs (a slow-slot card only when ticked by hand)
// each:  a separate model on each ticked GPU, each on its own port
// Every model in the lists is graded for the chosen cards with Unsloth Studio's rule (/api/fit).
const short = (g) => `GPU ${g.index} · ${g.name.replace(/^NVIDIA (GeForce )?/, "")}`;
const isSlow = (g) => Number.isInteger(g.link_width) && g.link_width > 0 && g.link_width <= 4;
const HELP = {
  one: "Pick a GPU and a model. The list shows what fits on that card.",
  split: "Tick the GPUs to spread one model over. The list shows what fits on them together.",
  each: "Tick the GPUs you want. Each runs its own model on its own port; nothing is split.",
};
const GRADE = { fits: "fits", tight: "tight fit", partial: "spills to RAM", oom: "too big" };
const fitCache = {};
async function gradesFor(indices) {
  const key = indices.join(",");
  if (!key) return {};
  if (!fitCache[key]) {
    fitCache[key] = api("/api/fit?gpus=" + encodeURIComponent(key))
      .then((r) => Object.fromEntries((r.grade || []).map((x) => [x.path, x])))
      .catch(() => ({}));
  }
  return fitCache[key];
}
function labelOptions(select, models, grades) {
  for (const op of select.options) {
    const m = models.find((x) => x.path === op.value);
    if (!m) continue;
    const g = grades[m.path];
    op.textContent = `${m.name} · ${m.size_gb} GB` + (g ? ` · ${GRADE[g.grade]}` : "");
  }
}

async function loader(cards, models, defaults, defaultModel) {
  for (const k of Object.keys(fitCache)) delete fitCache[k];  // memory changes between refreshes
  const fast = cards.filter((g) => !isSlow(g));
  const usable = models.filter((m) => !m.helper);
  const defModel = usable.find((m) => m.name.toLowerCase().includes(String(defaultModel || "").toLowerCase()));
  let last = [];
  try { last = (await api("/api/triple/last")).assignments || []; } catch (e) {}
  let mode = localStorage.getItem("loadMode") || "split";
  if (mode === "split" && cards.length < 2) mode = "one";
  const pick = $("gpuPick"), note = $("fitNote"), sel = $("model");
  const ticked = { one: [], split: fast.map((g) => String(g.index)) };
  ticked.one = [String((fast[0] || cards[0] || {}).index ?? "")];

  function buildPick() {
    pick.replaceChildren();
    for (const g of cards) {
      const lab = el("label", "gpu-tick");
      const r = document.createElement("input");
      r.type = mode === "one" ? "radio" : "checkbox";
      r.name = "loadGpu"; r.value = String(g.index);
      r.checked = ticked[mode].includes(r.value);
      const dot = el("span", "dot");
      dot.style.background = gpuColors[String(g.index)] || "var(--mute)";
      dot.dataset.gpu = String(g.index);
      const free = ((g.total_mib - g.used_mib) / 1024).toFixed(1);
      lab.append(r, dot, document.createTextNode(` ${short(g)}`),
                 el("span", "muted small", ` ${free} GB free${isSlow(g) ? ` · x${g.link_width} slot` : ""}`));
      r.onchange = () => { ticked[mode] = picked(); update(); };
      pick.append(lab);
    }
  }
  const picked = () => [...pick.querySelectorAll("input:checked")].map((x) => x.value);
  window.loaderTicked = () => (mode === "each" ? [] : picked());
  const pickedCards = () => cards.filter((g) => picked().includes(String(g.index)));

  async function update() {
    setLabel();
    if (mode === "each") return;
    const idx = picked();
    const grades = await gradesFor(idx);
    labelOptions(sel, usable, grades);
    const chosenModel = usable.find((m) => m.path === sel.value) || defModel;
    const d = sel.options[0];
    if (d && !d.value && defModel) d.textContent = `Default: ${defModel.name}` + (grades[defModel.path] ? ` · ${GRADE[grades[defModel.path].grade]}` : "");
    const g = chosenModel && grades[chosenModel.path];
    const cs = pickedCards();
    const mixed = cs.length > 1 && cs.some(isSlow) && !cs.every(isSlow);
    note.className = "fit-note " + (g ? g.grade : "");
    note.textContent = !idx.length ? "Tick at least one GPU."
      : g ? `${GRADE[g.grade]}: needs about ${g.need_gb} GB, ${g.budget_gb} GB usable on the ticked cards. ${g.note}`
      : "";
    if (mixed) note.textContent += " (Test setup.)";
    window.dispatchEvent(new Event("ticked-gpus"));
  }

  // "each": a tick, model and context per GPU
  const rowsBox = $("tripleRows");
  rowsBox.replaceChildren();
  const rows = cards.slice(0, 3).map((card, index) => {
    const prev = last.find((a) => a.uuid === card.uuid);
    const use = document.createElement("input");
    use.type = "checkbox";
    use.checked = prev ? true : !last.length && !isSlow(card) && index < 2;
    const label = el("label", "pg-card");
    const dot = el("span", "dot");
    dot.style.background = gpuColors[String(card.index)] || "var(--mute)";
    dot.dataset.gpu = String(card.index);
    label.append(use, dot, document.createTextNode(" " + short(card)));
    const model = document.createElement("select");
    model.add(new Option("Select local model", ""));
    for (const m of usable) model.add(new Option(`${m.name} · ${m.size_gb} GB`, m.path));
    if (prev) model.value = prev.model;
    gradesFor([String(card.index)]).then((g) => labelOptions(model, usable, g));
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

  const btn = $("loadBtn");
  function setLabel() {
    btn.disabled = false;
    if (mode === "each") {
      const n = chosen().length;
      btn.textContent = n === 3 ? "Load all three" : n === 2 ? "Load two" : "Tick two or three GPUs";
      btn.disabled = n < 2;
      return;
    }
    const cs = pickedCards();
    if (mode === "one") { btn.textContent = cs[0] ? `Load on ${short(cs[0])}` : "Pick a GPU"; btn.disabled = !cs[0]; }
    else {
      btn.textContent = cs.length < 2 ? "Tick two or more GPUs"
        : `Load across ${cs.map((g) => `GPU ${g.index}`).join(" + ")}`;
      btn.disabled = cs.length < 2;
    }
  }
  function setMode(m) {
    mode = m;
    localStorage.setItem("loadMode", m);
    for (const b of document.querySelectorAll(".modes button")) {
      const on = b.dataset.mode === m;
      b.classList.toggle("on", on);
      b.setAttribute("aria-checked", on ? "true" : "false");
      if (b.dataset.mode !== "one") b.disabled = cards.length < 2;
    }
    $("modeHelp").textContent = HELP[m];
    $("singleForm").hidden = m === "each";
    $("eachForm").hidden = m !== "each";
    if (m !== "each") buildPick();
    const first = pickedCards()[0];
    $("instance").value = m === "one" ? `gpu-${"abc"[Number(first?.index) || 0]}` : "main";
    // one card gets the single-card preset; a split goes back to the usual default
    const ps = $("preset");
    if (m === "one" && [...ps.options].some((o) => o.value === "single")) ps.value = "single";
    else if (m === "split" && ps.value === "single") ps.value = ps.dataset.default ?? "auto";
    update();
  }
  for (const b of document.querySelectorAll(".modes button")) b.onclick = () => setMode(b.dataset.mode);
  pick.addEventListener("change", () => {
    if (mode === "one") $("instance").value = `gpu-${"abc"[Number(pickedCards()[0]?.index) || 0]}`;
  });
  sel.onchange = update;

  // model first: let the server choose the cards, like Unsloth Studio does
  $("autoPick").onclick = async () => {
    const m = usable.find((x) => x.path === sel.value) || defModel;
    if (!m) { note.textContent = "Pick a model first."; return; }
    try {
      const r = (await api("/api/fit?model=" + encodeURIComponent(m.path))).pick;
      const ids = r.gpus.map(String);
      if (!ids.length) { note.textContent = r.why; return; }
      ticked[ids.length > 1 ? "split" : "one"] = ids;
      setMode(ids.length > 1 ? "split" : "one");
      note.textContent = `${r.why} ${note.textContent}`;
    } catch (e) { note.textContent = e.message; }
  };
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
      const cs = pickedCards();
      if (cs.length > 1 && cs.some(isSlow) && !cs.every(isSlow) &&
          !confirm("This splits one model onto a card in a slow PCIe slot. It works, but loading and generation will be slower than the fast cards alone. Run it as a test?")) return;
      msg.textContent = "Starting…";
      const body = { instance: $("instance").value.trim() || "main", preset: $("preset").value,
                     gpus: cs.map((g) => String(g.index)) };
      // three or more cards (or a mixed set): let llama.cpp split by each card's free memory
      if (cs.length > 2 || cs.some(isSlow)) body.tensor_split = "";
      if (sel.value) body.model = sel.value;
      if ($("ctx").value) body.context_length = parseInt($("ctx").value, 10);
      const r = await api("/api/load", body);
      const test = cs.length > 2 || (cs.length > 1 && cs.some(isSlow))
        ? "When it is ready, press Speed test in Loaded models to compare it with the 3090s alone." : "";
      msg.textContent = [r.preset_reason || (r.preset ? `Preset ${r.preset}.` : ""),
                         r.warning || "", r.error || "Loading. Watch Loaded models.", test].filter(Boolean).join(" ");
    } catch (e) { msg.textContent = e.message; }
    finally { setLabel(); refresh(); }
  };
}

// ---- GPU light colours: presets, a colour box, a screen eyedropper, saved swatches ----
const PRESET_COLOURS = ["#22D3EE", "#A78BFA", "#F87171", "#34D399", "#FBBF24", "#FB923C",
                        "#F472B6", "#60A5FA", "#A3E635", "#2DD4BF", "#E879F9", "#F5F5F5"];
async function lightsEditor(cards) {
  const rowsBox = $("lightRows"), msg = $("lightMsg");
  let data = { colors: { ...gpuColors }, saved: [], pulse: true };
  try { data = await api("/api/colors"); } catch (e) {}
  let selected = String(cards[0]?.index ?? "0");
  const inputs = {};
  async function save(patch) {
    try {
      data = await api("/api/colors", { colors: data.colors, saved: data.saved, pulse: data.pulse, ...patch });
      gpuColors = { ...data.colors };
      for (const d of document.querySelectorAll("[data-gpu]")) d.style.background = gpuColors[d.dataset.gpu] || "var(--mute)";
      msg.textContent = "Saved.";
      setTimeout(() => { msg.textContent = ""; }, 1500);
      refresh();
    } catch (e) { msg.textContent = e.message; }
  }
  function setColour(idx, hex) {
    hex = hex.toUpperCase();
    data.colors = { ...data.colors, [idx]: hex };
    if (inputs[idx]) { inputs[idx].input.value = hex.toLowerCase(); paint(inputs[idx].dot, hex); }
    save({ colors: data.colors });
  }
  function paint(dot, hex) {
    dot.style.background = hex;
    dot.style.setProperty("--glow", hex);
  }
  function select(idx) {
    selected = idx;
    for (const [k, v] of Object.entries(inputs)) v.row.classList.toggle("sel", k === idx);
  }
  rowsBox.replaceChildren();
  for (const g of cards) {
    const idx = String(g.index);
    const row = el("div", "lrow");
    const dot = el("span", "dot gpu lit");
    paint(dot, data.colors[idx] || "#22C55E");
    const input = document.createElement("input");
    input.type = "color";
    input.value = (data.colors[idx] || "#22C55E").toLowerCase();
    input.setAttribute("aria-label", `GPU ${idx} colour`);
    input.oninput = () => paint(dot, input.value);
    input.onchange = () => setColour(idx, input.value);
    const eye = el("button", "eye", "Eyedropper");
    eye.type = "button";
    if (!("EyeDropper" in window)) { eye.disabled = true; eye.title = "Needs Chrome or Edge"; }
    eye.onclick = async (ev) => {
      ev.stopPropagation();
      select(idx);
      try {
        const r = await new window.EyeDropper().open();  // picks any pixel on the screen
        setColour(idx, r.sRGBHex);
      } catch (e) { /* cancelled with Esc */ }
    };
    row.append(dot, el("span", "", short(g)), input, eye);
    row.onclick = () => select(idx);
    rowsBox.append(row);
    inputs[idx] = { row, dot, input };
  }
  select(selected);
  const swatch = (hex, box) => {
    const b = document.createElement("button");
    b.type = "button"; b.style.background = hex; b.title = hex;
    b.setAttribute("aria-label", `Use ${hex}`);
    b.onclick = () => setColour(selected, hex);
    box.append(b);
  };
  const presets = $("presetSwatches");
  presets.replaceChildren();
  for (const c of PRESET_COLOURS) swatch(c, presets);
  function drawSaved() {
    const box = $("savedSwatches");
    box.replaceChildren();
    if (!data.saved.length) box.append(el("span", "muted small", "None yet."));
    for (const c of data.saved) swatch(c, box);
  }
  drawSaved();
  $("saveSwatch").onclick = async () => {
    const hex = inputs[selected]?.input.value.toUpperCase();
    if (!hex) return;
    await save({ saved: [hex, ...data.saved.filter((c) => c !== hex)] });
    drawSaved();
  };
  const pt = $("pulseToggle");
  pt.checked = data.pulse !== false;
  pt.onchange = () => save({ pulse: pt.checked });
}

// ---- speed results: tokens per second, kept with the GPUs each run used ----------------
function drawSpeed(results) {
  const box = $("speedRows");
  box.replaceChildren();
  if (!results.length) { box.append(el("span", "muted", "No results yet.")); return; }
  const speeds = results.map((r) => r.gen_tokens_per_s || 0);
  const best = new Set(speeds).size > 1 ? Math.max(...speeds) : null;  // bold the fastest, if they differ
  const t = el("table", "grid");
  const head = el("tr");
  for (const h of ["When", "Model", "GPUs", "Generate", "Prompt"]) head.append(el("th", "", h));
  t.append(head);
  for (const r of results) {
    const tr = el("tr", r.gen_tokens_per_s === best ? "speed-best" : "");
    const gpus = el("span", "speed-gpus");
    for (const g of r.gpus || []) {
      const one = el("span", "speed-gpu");  // a dot and its number never wrap apart
      const d = el("span", "dot");
      d.style.background = gpuColors[String(g.index)] || "var(--mute)";
      d.dataset.gpu = String(g.index);
      one.append(d, document.createTextNode(String(g.index)));
      if (g.slow) { one.append(el("span", "muted small", "slow")); one.title = "On a slow PCIe slot"; }
      gpus.append(one);
    }
    if (!(r.gpus || []).length) gpus.append(document.createTextNode("all"));
    tr.append(el("td", "muted nowrap", r.time.slice(5, 16)), el("td", "", r.model.replace(/\.gguf$/, "")), el("td"),
              el("td", "num nowrap", `${r.gen_tokens_per_s} tok/s`),
              el("td", "num nowrap", r.prompt_tokens_per_s ? `${r.prompt_tokens_per_s} tok/s` : "–"));
    tr.children[2].append(gpus);
    tr.title = `${r.generated_tokens ?? "?"} tokens in ${r.seconds}s, context ${r.context_length ?? "?"}, ` +
               `split ${r.tensor_split || "auto"}; measured by ${r.source}`;
    t.append(tr);
  }
  box.append(t);
}

async function loadSpeed() {
  try { drawSpeed((await api("/api/speed")).results || []); } catch (e) {}
}

async function runSpeed(instance, btn) {
  btn.disabled = true;
  btn.textContent = "Testing…";
  try {
    const r = await api("/api/speed", { instance });
    drawSpeed(r.history || []);
    $("msg").textContent = `${instance}: ${r.gen_tokens_per_s} tokens per second.`;
    window.panelFx.reveal("speed");
    $("speed").scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (e) { $("msg").textContent = e.message; }
  finally { btn.disabled = false; btn.textContent = "Speed test"; }
}

// ---- online models: search Unsloth's GGUFs, grade them, download only after a confirm ----
const gb = (n) => `${Number(n).toFixed(1)} GB`;

function onlineModels(cards) {
  const repos = $("onlineRepos"), quants = $("onlineQuants"), dl = $("dl");
  let current = "";

  async function search(q) {
    repos.replaceChildren(el("span", "muted small", "Searching Hugging Face…"));
    try {
      const r = await api("/api/online?q=" + encodeURIComponent(q));
      repos.replaceChildren();
      if (!r.repos.length) { repos.append(el("span", "muted small", "No GGUF models match.")); return; }
      const list = el("div", "repo-list");
      for (const x of r.repos.slice(0, 20)) {
        const b = el("button");
        b.type = "button";
        b.append(el("span", "", x.repo.split("/")[1]), el("span", "muted small", `${(x.downloads / 1000).toFixed(0)}K downloads`));
        b.onclick = () => { for (const o of list.children) o.classList.toggle("on", o === b); show(x.repo); };
        list.append(b);
      }
      repos.append(list);
    } catch (e) { repos.replaceChildren(el("p", "err", e.message)); }
  }

  async function show(repo) {
    current = repo;
    const ticked = (window.loaderTicked && window.loaderTicked()) || [];
    quants.replaceChildren(el("span", "muted small", `Reading ${repo}…`));
    try {
      const r = await api(`/api/online?repo=${encodeURIComponent(repo)}&gpus=${ticked.join(",")}`);
      if (repo !== current) return;
      const names = (ids) => (ids.length ? `GPU ${ids.join("+")}` : "RAM only");
      quants.replaceChildren(el("p", "muted small",
        ticked.length ? `Graded for ${names(ticked)}, as ticked in Load models. "Best GPUs" is where it fits best on this PC.`
                      : `Graded for where each one fits best on this PC. Tick GPUs in Load models to grade for those instead.`));
      const tagFor = (g) => el("span", `tag ${g.grade === "fits" ? "ok" : g.grade === "oom" ? "bad" : "warn"}`, GRADE[g.grade]);
      const t = el("table", "grid");
      const head = el("tr");
      for (const h of ["Quant", "Size", "Fit", "Best GPUs", ""]) head.append(el("th", "", h));
      t.append(head);
      const helpers = [];
      for (const q of r.quants) {
        const tr = el("tr", q.helper ? "helper" : "");
        const g = q.grade || q.pick;
        const gradeCell = el("td");
        if (g) gradeCell.append(tagFor(g));
        const pickCell = el("td", "small nowrap", q.helper ? "helper file" : q.pick ? names(q.pick.gpus) : "");
        if (q.pick) pickCell.title = q.pick.why;
        const act = el("td", "nowrap");
        if (q.local) act.append(el("span", "tag ok", "on this PC"));
        else {
          const b = el("button", "ghost", "Download…");
          b.onclick = () => plan(repo, q.quant);
          act.append(b);
        }
        tr.append(el("td", "nowrap", q.quant), el("td", "num nowrap", gb(q.size_gb)), gradeCell, pickCell, act);
        if (q.helper) { tr.hidden = true; helpers.push(tr); }
        t.append(tr);
      }
      const wrap = el("div", "quant-wrap");
      wrap.append(t);
      quants.append(wrap);
      if (helpers.length) {
        const more = el("button", "link", `Show ${helpers.length} helper files (MTP / DFlash drafts)`);
        more.type = "button";
        more.onclick = () => { for (const h of helpers) h.hidden = false; more.remove(); };
        quants.append(more);
      }
    } catch (e) { quants.replaceChildren(el("p", "err", e.message)); }
  }

  async function plan(repo, quant, folder) {
    dl.hidden = false;
    dl.replaceChildren(el("span", "muted small", "Checking size and disk space…"));
    try {
      const [p, st] = await Promise.all([api("/api/download", { repo, quant, folder }), api("/api/download")]);
      const box = el("div", "dl-box");
      box.append(el("strong", "", `${repo.split("/")[1]} · ${p.quant}`),
                 el("p", "", `Size ${gb(p.size_gb)} in ${p.files.length} file${p.files.length > 1 ? "s" : ""}` +
                   (p.already_have_gb ? `, ${gb(p.already_have_gb)} already here (resumes)` : "") + "."),
                 el("p", "small", `Saves to ${p.dest_dir}`),
                 el("p", `small ${p.disk_ok ? "muted" : "err"}`, `${gb(p.disk_free_gb)} free on that drive` +
                   (p.disk_ok ? "." : `: not enough for ${gb(p.to_download_gb)}.`)));
      const row = el("div", "row2");
      if ((st.folders || []).length > 1) {
        const f = document.createElement("select");
        f.setAttribute("aria-label", "Download folder");
        for (const x of st.folders) f.add(new Option(x, x));
        f.value = p.folder;
        f.onchange = () => plan(repo, quant, f.value);
        row.append(f);
      }
      const go = el("button", "pri", `Download ${gb(p.to_download_gb)}`);
      go.disabled = !p.disk_ok || p.to_download_gb <= 0;
      if (p.to_download_gb <= 0) go.textContent = "Already downloaded";
      go.onclick = async () => {
        go.disabled = true;
        try { await api("/api/download", { repo, quant, folder: p.folder, confirm_bytes: p.size_bytes }); poll(); }
        catch (e) { box.append(el("p", "err", e.message)); go.disabled = false; }
      };
      const no = el("button", "ghost", "Cancel");
      no.onclick = () => { dl.hidden = true; dl.replaceChildren(); };
      row.append(go, no);
      box.append(row);
      dl.replaceChildren(box);
    } catch (e) { dl.replaceChildren(el("p", "err", e.message)); }
  }

  async function poll() {
    let st;
    try { st = await api("/api/download"); } catch (e) { return; }
    if (st.state === "idle") return;
    dl.hidden = false;
    const box = el("div", "dl-box");
    const pct = st.total_bytes ? (100 * st.done_bytes) / st.total_bytes : 0;
    const left = st.bytes_per_s ? Math.round((st.total_bytes - st.done_bytes) / st.bytes_per_s / 60) : null;
    const label = { downloading: `Downloading ${pct.toFixed(1)}%`, verifying: "Checking the file…",
                    done: "Downloaded", failed: "Download failed", cancelled: "Download stopped" }[st.state] || st.state;
    box.append(el("strong", "", `${st.repo.split("/")[1]} · ${st.quant}`),
               meter(label, st.done_bytes / 1e9, st.total_bytes / 1e9));
    if (st.state === "downloading")
      box.append(el("p", "muted small", `${(st.bytes_per_s / 1e6).toFixed(0)} MB/s` + (left !== null ? ` · about ${left} min left` : "")));
    if (st.error) box.append(el("p", "err", st.error));
    if (st.state === "done") box.append(el("p", "muted small", `Saved in ${st.dest_dir}. It is now in the Model list (reload the page).`));
    if (st.state === "cancelled") box.append(el("p", "muted small", "The partial file is kept; downloading it again resumes."));
    const row = el("div", "row2");
    if (st.state === "downloading" || st.state === "verifying") {
      const stop = el("button", "ghost", "Stop");
      stop.onclick = () => api("/api/download", { cancel: true });
      row.append(stop);
    } else {
      const ok = el("button", "ghost", "Close");
      ok.onclick = () => { dl.hidden = true; dl.replaceChildren(); };
      row.append(ok);
    }
    box.append(row);
    dl.replaceChildren(box);
    if (st.state === "downloading" || st.state === "verifying") setTimeout(poll, 1000);
  }

  $("onlineForm").onsubmit = (e) => { e.preventDefault(); search($("onlineQ").value); };
  window.addEventListener("ticked-gpus", () => { if (current) show(current); });
  search("");
  poll();  // a download started earlier (or from another tab) keeps showing its progress
}
