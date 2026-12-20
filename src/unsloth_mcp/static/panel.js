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

// ---- style picker --------------------------------------------------------------
const pick = $("stylePick");
pick.value = document.documentElement.dataset.style || "smolagent";
pick.onchange = () => {
  document.documentElement.dataset.style = pick.value;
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

function meter(label, used, total) {
  const m = el("div", "meter");
  const row = el("div", "row");
  row.append(el("span", "", label), el("span", "val", `${used.toFixed(1)} / ${total.toFixed(1)} GB`));
  const p = el("div", "prog" + (used / total > 0.92 ? " hot" : ""));
  const fill = el("i");
  fill.style.width = `${Math.min(100, (100 * used) / total)}%`;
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

  // top status pill
  const live = st.instances.filter((i) => i.state !== "stopped");
  const dot = $("statusDot");
  if (!live.length) { dot.className = "dot"; $("statusText").textContent = "No model loaded"; }
  else {
    const busy = live.some((i) => i.state === "starting");
    const bad = live.some((i) => i.state === "failed");
    dot.className = "dot " + (bad ? "bad" : busy ? "busy" : "ok");
    $("statusText").textContent = live.map((i) =>
      `${i.instance} ${i.state}` + (i.load_options ? ` · ${fmtCtx(i.load_options.context_length)}` : "")).join("  |  ");
  }

  // memory
  const mem = $("mem");
  mem.replaceChildren();
  for (const g of st.gpus || []) {
    mem.append(meter(`GPU ${g.index} · ${g.name.replace(/^NVIDIA (GeForce )?/, "")}`, g.used_mib / 1024, g.total_mib / 1024));
  }
  if (!st.gpus) mem.append(el("p", "muted", "nvidia-smi not found, so GPU memory is unknown."));
  const free = el("div", "facts");
  free.append(el("span", "tag acc", `${st.free_vram_gb ?? "?"} GB VRAM free on the chosen GPUs`),
              el("span", "tag", `${st.free_ram_gb} GB RAM free`));
  mem.append(free);

  // loaded models
  const inst = $("instances");
  inst.replaceChildren();
  if (!live.length) inst.append(el("span", "muted", "No model loaded."));
  for (const i of live) {
    const d = el("div", "inst");
    const head = el("div", "head");
    head.append(el("h3", "", i.instance), el("span", `tag ${STATE_TAG[i.state] || ""}`, i.state));
    d.append(head);
    const o = i.load_options || {};
    d.append(el("div", "name", (o.model || "").split(/[\\/]/).pop()));
    const f = el("div", "facts");
    f.append(el("span", "tag", `${fmtCtx(o.context_length || 0)} context`),
             el("span", "tag", `KV ${o.cache_type_k || "f16"}`),
             el("span", "tag", `MoE in RAM ${o.n_cpu_moe || 0}`),
             el("span", "tag", `GPU ${(i.gpu_indices || ["all"]).join(",")}`),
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
  for (const x of p.presets) {
    const d = el("div", "preset" + (x.name === p.auto_would_pick ? " pick" : ""));
    const head = el("div", "head");
    head.append(el("h3", "", x.name),
                el("span", `tag ${x.fits_now ? "ok" : "bad"}`, x.fits_now ? "fits now" : "too big now"));
    d.append(head, el("p", "", x.description),
             el("p", "muted small", `Needs ${x.min_free_vram_gb} GB VRAM and ${x.min_free_ram_gb} GB RAM free.`));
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
    $("gpus").value = (s.defaults.gpus || []).join(",");
    if (st.gpus?.length >= 3) {
      const rows = ["A", "B", "C"].map((slot, index) => {
        const label = el("strong", "", "GPU " + slot);
        label.style.color = ["#38bdf8", "#a78bfa", "#f87171"][index];
        const gpu = document.createElement("select");
        for (const card of st.gpus) gpu.add(new Option(card.name + " · " + card.bus, card.uuid));
        gpu.selectedIndex = index;
        const model = document.createElement("select");
        model.add(new Option("Select local model", ""));
        for (const m of s.models.models) model.add(new Option(m.name + " · " + m.size_gb + " GB", m.path));
        const ctx = document.createElement("input");
        ctx.type = "number";
        ctx.value = "32768";
        gpu.setAttribute("aria-label", slot + " device");
        model.setAttribute("aria-label", slot + " model");
        ctx.setAttribute("aria-label", slot + " context tokens");
        $("tripleRows").append(label, gpu, model, ctx);
        return () => ({uuid: gpu.value, model: model.value, context: Number(ctx.value)});
      });
      const button = $("tripleLoad"), status = $("tripleStatus");
      button.disabled = false;
      button.onclick = async () => {
        button.disabled = true;
        const assignments = rows.map(read => read());
        try {
          const plan = await api("/api/triple", {assignments, preview:true});
          if (!confirm(plan.note + " Start three local models?")) return;
          status.textContent = "Starting in sequence. Check Loaded models for progress.";
          await api("/api/triple", {assignments, preview:false});
          status.textContent = "Three endpoints ready.";
        } catch (error) { status.textContent = error.message; }
        finally { button.disabled = false; refresh(); }
      };
    } else $("tripleStatus").textContent = "Three visible NVIDIA devices required.";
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

async function refresh() {
  try {
    const state = await api("/api/state");
    window.panelHealth("state.received");
    render(state);
    window.panelHealth("render.ready");
  } catch (e) {
    window.panelHealth("refresh.failed");
    $("statusDot").className = "dot bad";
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

$("loadBtn").onclick = async () => {
  const btn = $("loadBtn");
  btn.disabled = true;
  $("msg").textContent = "Starting…";
  const body = { instance: $("instance").value.trim() || "main", preset: $("preset").value,
                 gpus: $("gpus").value.split(",").map((x) => x.trim()).filter(Boolean) };
  if ($("model").value) body.model = $("model").value;
  if ($("ctx").value) body.context_length = parseInt($("ctx").value, 10);
  try {
    const r = await api("/api/load", body);
    $("msg").textContent = [r.preset_reason || (r.preset ? `Preset ${r.preset}.` : ""),
                            r.warning || "", r.error || "Loading. Watch Loaded models."]
                           .filter(Boolean).join(" ");
  } catch (e) { $("msg").textContent = e.message; }
  btn.disabled = false;
  refresh();
};

refresh();
setInterval(refresh, 3000);
