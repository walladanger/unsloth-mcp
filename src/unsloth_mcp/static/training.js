// The Fine-tuning card: connecting to Studio step by step, a form for a new run, a run waiting
// for the user's yes, the run in progress, saving the result for chatting, and recent runs.
// Uses $, el and api from panel.js.
(() => {
  const now = $("trainNow"), ask = $("trainRequest"), past = $("trainRuns");
  const SVG = "http://www.w3.org/2000/svg";
  const num = (n, d = 4) => (typeof n === "number" ? Number(n.toPrecision(d)).toString() : "–");
  const time = (s) => {
    if (typeof s !== "number") return "–";
    const m = Math.round(s / 60);
    return m < 1 ? "under a minute" : m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${m % 60} min`;
  };
  const PHASE = { idle: "Nothing is training", loading_model: "Loading the model",
    loading_dataset: "Loading the dataset", configuring: "Setting up", training: "Training",
    training_drafter: "Training the drafter", finalizing: "Saving", completed: "Finished",
    error: "Failed", stopped: "Stopped" };
  let shownRequest = null;
  let note = "";

  async function act(body, btn) {
    btn.disabled = true;
    note = "";
    try { await api("/api/training", body); } catch (e) { note = e.message; }
    shownRequest = null;
    refreshTraining();
  }

  function drawRequest(r) {
    const key = r ? r.id + r.state : "";
    if (key === shownRequest) return;  // keep the buttons still between refreshes
    shownRequest = key;
    ask.replaceChildren();
    if (!r || !ready) return;
    if (r.state !== "waiting_for_user") {
      if (r.state === "starting") ask.append(el("p", "tag warn", "Starting: freeing the GPUs and handing the run to Studio…"));
      if (r.state === "failed") ask.append(el("p", "err", `The run did not start: ${r.message}`));
      return;
    }
    const run = r.run, plan = r.plan || {};
    const box = el("div", "dl-box");
    box.append(el("strong", "", r.by === "user" ? "Check your run, then start it" : "An app wants to start a training run"));
    const kv = el("dl", "train-kv");
    const row = (k, v) => { if (v !== undefined && v !== null && v !== "") kv.append(el("dt", "muted", k), el("dd", "", String(v))); };
    row("Model", run.model_name + (run.gguf_variant ? ` (${run.gguf_variant})` : ""));
    row("Dataset", run.hf_dataset || (run.local_datasets || []).join(", "));
    row("Name", run.project_name);
    row("Type", run.training_type + (run.load_in_4bit ? ", 4-bit" : ""));
    row("Length", run.max_steps ? `${run.max_steps} steps` : `${run.num_epochs} epoch${run.num_epochs > 1 ? "s" : ""}`);
    row("Settings", `${run.max_seq_length} tokens, batch ${run.batch_size} × ${run.gradient_accumulation_steps}, learning rate ${run.learning_rate}, LoRA rank ${run.lora_r}`);
    row("GPUs", run.gpu_ids.length ? run.gpu_ids.map((g) => `GPU ${g}`).join(" + ") : "Studio chooses");
    const need = plan.estimate && plan.estimate.required_gb;
    row("Memory", need ? `about ${num(need, 3)} GB (Studio's estimate)` : "");
    row("Layout", plan.reason);
    box.append(kv);
    for (const w of [plan.error, plan.note, ...(plan.warnings || [])].filter(Boolean))
      box.append(el("p", "note warn", typeof w === "string" ? w : w.message || JSON.stringify(w)));
    box.append(el("p", "small", r.will_unload.length
      ? `Starting unloads: ${r.will_unload.join(", ")}.` : "No loaded model has to be unloaded."));
    const btns = el("div", "row2");
    const go = el("button", "pri", "Start training"), no = el("button", "ghost", r.by === "user" ? "Cancel" : "Decline");
    go.onclick = () => { no.disabled = true; act({ action: "start", request_id: r.id }, go); };
    no.onclick = () => act({ action: "decline", request_id: r.id }, no);
    btns.append(go, no);
    box.append(btns);
    ask.append(box);
  }

  // One line, loss by step, with a crosshair that names the nearest point.
  function lossChart(points) {
    const W = 420, H = 150, L = 44, R = 10, T = 10, B = 24;
    const xs = points.map((p) => p[0]), ys = points.map((p) => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const X = (v) => L + ((v - x0) / (x1 - x0 || 1)) * (W - L - R);
    const Y = (v) => T + ((y1 - v) / (y1 - y0 || 1)) * (H - T - B);
    const s = (tag, attrs, text) => {
      const e = document.createElementNS(SVG, tag);
      for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
      if (text !== undefined) e.textContent = text;
      return e;
    };
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "loss-chart", role: "img",
      "aria-label": `Loss by step: ${num(ys[0])} at step ${xs[0]}, ${num(ys[ys.length - 1])} at step ${x1}` });
    for (const v of y1 === y0 ? [y0] : [y0, y1])
      svg.append(s("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), class: "grid" }),
                 s("text", { x: L - 6, y: Y(v) + 4, "text-anchor": "end" }, num(v, 3)));
    svg.append(s("text", { x: L, y: H - 6 }, `step ${x0}`),
               s("text", { x: W - R, y: H - 6, "text-anchor": "end" }, `step ${x1}`),
               s("polyline", { points: points.map((p) => `${X(p[0])},${Y(p[1])}`).join(" "), class: "line" }));
    const cross = s("line", { y1: T, y2: H - B, class: "cross", visibility: "hidden" });
    const dot = s("circle", { r: 4, class: "pt", visibility: "hidden" });
    const tip = el("p", "muted small loss-tip", "Loss by step");
    svg.append(cross, dot);
    svg.onpointermove = (ev) => {
      const box = svg.getBoundingClientRect();
      const at = ((ev.clientX - box.left) / box.width) * W;
      const p = points.reduce((a, b) => (Math.abs(X(b[0]) - at) < Math.abs(X(a[0]) - at) ? b : a));
      cross.setAttribute("x1", X(p[0])); cross.setAttribute("x2", X(p[0]));
      dot.setAttribute("cx", X(p[0])); dot.setAttribute("cy", Y(p[1]));
      cross.setAttribute("visibility", "visible"); dot.setAttribute("visibility", "visible");
      tip.textContent = `Step ${p[0]}: loss ${num(p[1])}`;
    };
    svg.onpointerleave = () => {
      cross.setAttribute("visibility", "hidden"); dot.setAttribute("visibility", "hidden");
      tip.textContent = "Loss by step";
    };
    const wrap = el("div");
    wrap.append(svg, tip);
    return wrap;
  }

  function drawNow(st) {
    now.replaceChildren();
    const head = el("div", "meter"), row = el("div", "row");
    row.append(el("strong", "", PHASE[st.phase] || st.phase || "Unknown"),
               el("span", "val", st.total_steps ? `step ${st.step ?? 0} of ${st.total_steps}` : ""));
    head.append(row);
    if (st.running) {
      const p = el("div", "prog"), fill = el("i");
      fill.style.width = `${Math.min(100, st.percent || 0)}%`;
      p.append(fill);
      head.append(p);
    }
    if (st.running || st.phase !== "idle") now.append(head);
    if (st.running && st.message) now.append(el("p", "muted small", st.message));
    if (st.error) now.append(el("p", "err", st.error));
    if (st.loss !== null && st.loss !== undefined) {
      const f = el("div", "facts");
      f.append(el("span", "tag", `loss ${num(st.loss)}`));
      if (st.running) f.append(el("span", "tag", `${time(st.elapsed_seconds)} so far`), el("span", "tag", `${time(st.eta_seconds)} left`));
      now.append(f);
    }
    if (st.loss_curve.length > 1) now.append(lossChart(st.loss_curve),
      el("p", "muted small", "Loss is how far off the model's guesses are. It should fall and then level off."));
    if (st.running) {
      const b = el("button", "", "Stop and save");
      b.onclick = () => { if (confirm("Stop this training run? Studio saves it as it is now.")) act({ action: "stop", job_id: st.job_id }, b); };
      now.append(b);
    }
  }

  function drawRuns(runs) {
    past.replaceChildren();
    if (!runs.length) return;
    past.append(el("span", "lbl", "Recent runs"));
    const t = el("table", "grid"), h = el("tr");
    for (const x of ["Run", "Status", "Steps", "Loss"]) h.append(el("th", "", x));
    t.append(h);
    for (const r of runs) {
      const tr = el("tr");
      const name = el("td", "", r.display_name || r.project_name || (r.model_name || "?").split(/[\\/]/).pop());
      name.title = `${r.model_name || ""} on ${r.dataset_name || "?"}` + (r.error_message ? `: ${r.error_message}` : "");
      tr.append(name, el("td", "", r.status || ""),
                el("td", "num nowrap", `${r.final_step ?? "–"} / ${r.total_steps ?? "–"}`),
                el("td", "num", num(r.final_loss)));
      t.append(tr);
    }
    past.append(t);
  }

  // ---- connecting to Studio ----
  let ready = false, stage = "";
  function drawSetup(r) {
    ready = r.stage === "ready" || r.stage === "error";
    if (r.stage === stage) return;
    stage = r.stage;
    shownRequest = null;
    $("trainSetup").hidden = ready;
    const at = { no_studio: 0, no_key: 1, key_refused: 1 }[stage] ?? 3;
    // making and pasting the token are one go, so both light up together
    ["setupOpen", "setupToken", "setupPaste"].forEach((id, i) => {
      $(id).className = i < at ? "done" : (i === at || (at === 1 && i === 2)) ? "now" : "";
    });
    $("setupFound").textContent = at > 0 ? "Found it on this PC."
      : "Not found yet. Open the Unsloth Studio app on this PC; this page keeps looking.";
    $("setupLink").hidden = !r.url;
    if (r.url) $("setupLink").href = r.url;
    $("setupMsg").textContent = stage === "key_refused" ? r.message : "";
    if (stage === "ready") loadOptions();
  }
  $("setupForm").onsubmit = async (e) => {
    e.preventDefault();
    const b = e.submitter || e.target.querySelector("button");
    b.disabled = true;
    $("setupMsg").textContent = "";
    try {
      await api("/api/training", { action: "connect", key: $("setupKey").value });
      $("setupKey").value = "";
      refreshTraining();
    } catch (err) { $("setupMsg").textContent = err.message; }
    b.disabled = false;
  };
  $("setupForget").onclick = (e) => {
    if (confirm("Forget the Studio token on this PC? You can connect again with a new one.")) act({ action: "disconnect" }, e.target).then(() => { e.target.disabled = false; });
  };

  // ---- a new run ----
  const MODELS = [
    ["unsloth/Qwen3.5-0.8B", "", "Qwen3.5 0.8B: smallest, best for a first try", "About a 1.8 GB download. Good for learning the steps; its answers stay basic."],
    ["unsloth/Qwen3.5-4B", "", "Qwen3.5 4B: small and useful", "About a 9.3 GB download."],
    ["unsloth/Qwen4-35B-A3B-GGUF", "UD-Q4_K_XL", "Qwen4 35B: advanced", "About a 36 GB download. Unsloth advises using the result with this same model file, not a different size of it."],
  ];
  const PRACTICE = "unsloth/alpaca-cleaned";
  const option = (value, text) => { const o = el("option", "", text); o.value = value; return o; };
  const group = (label, items) => { const g = el("optgroup"); g.label = label; g.append(...items); return g; };
  $("newModel").append(...MODELS.map((m, i) => option(String(i), m[2])), option("other", "Another model…"));

  let trained = [];
  async function loadOptions() {
    const pick = $("newData"), had = pick.value;
    let o = { local: [], downloaded: [], trained: [] };
    try { o = await api("/api/training?options=1"); } catch { /* the practice data still works */ }
    pick.replaceChildren(option(`hub:${PRACTICE}`, "Practice data: general questions and answers"));
    if (o.local.length) pick.append(group("Yours, from Studio", o.local.map((d) => option(`local:${d.path}`, d.label + (d.rows ? ` (${d.rows} examples)` : "")))));
    const hub = o.downloaded.filter((d) => !d.partial && d.repo_id !== PRACTICE);
    if (hub.length) pick.append(group("Already downloaded", hub.map((d) => option(`hub:${d.repo_id}`, d.repo_id))));
    pick.append(option("other", "Another dataset from Hugging Face…"));
    if ([...pick.options].some((x) => x.value === had)) pick.value = had;
    // the first entry of a run is its final save, or its newest checkpoint
    trained = o.trained.filter((t) => t.checkpoints.length).map((t) => ({ name: t.name, path: t.checkpoints[0].path }));
    shownDone = null;
    help();
    if (lastExport !== undefined) drawDone(lastExport);
  }
  function help() {
    const m = MODELS[$("newModel").value], d = $("newData").value;
    $("newModelOther").hidden = Boolean(m);
    $("newModelHelp").textContent = m ? m[3] : "A Hugging Face name, or a model folder on this PC.";
    $("newDataOther").hidden = d !== "other";
    $("newDataHelp").textContent = d === `hub:${PRACTICE}` ? "About 50,000 ready-made examples. Use it to try things out; it won't teach anything special." : "";
    $("newLengthHelp").textContent = $("newLength").value
      ? "Checks that everything works. The model will change only a little."
      : d === `hub:${PRACTICE}` ? "This practice data is large, so a full run can take a very long time. The quick test is a better start."
        : "The real thing. You can stop at any time and keep what it has learned so far.";
  }
  $("trainNew").onchange = () => { help(); $("newSample").replaceChildren(); };
  const dataset = () => {
    const v = $("newData").value;
    if (v === "other") return { dataset: $("newDataOther").value.trim() };
    return v.startsWith("local:") ? { local_dataset: v.slice(6) } : { dataset: v.slice(4) };
  };
  $("newPeek").onclick = async (e) => {
    const box = $("newSample"), d = dataset(), name = d.dataset || d.local_dataset;
    if (!name) { box.replaceChildren(el("p", "err", "Choose or type a dataset first.")); return; }
    e.target.disabled = true;
    box.replaceChildren(el("p", "muted small", "Looking… a new dataset can take a minute."));
    try {
      const r = await api("/api/training", { action: "check", dataset: name });
      box.replaceChildren(el("p", "small", r.requires_manual_mapping
        ? "Studio can't tell which part is the question and which is the answer. Set this one up on Studio's training page."
        : `Studio can read this${r.total_rows ? `: ${r.total_rows.toLocaleString()} examples` : ""}. The first one:`));
      if (r.warning) box.append(el("p", "note warn", r.warning));
      if (r.preview_samples.length) box.append(el("pre", "sample", JSON.stringify(r.preview_samples[0], null, 1)));
    } catch (err) { box.replaceChildren(el("p", "err", err.message)); }
    e.target.disabled = false;
  };
  $("trainNew").onsubmit = async (e) => {
    e.preventDefault();
    const go = $("newGo"), m = MODELS[$("newModel").value];
    const d = dataset(), model = m ? m[0] : $("newModelOther").value.trim();
    if (!model || !(d.dataset || d.local_dataset)) {
      $("newMsg").textContent = model ? "Type the name of the dataset to use." : "Type the name of the model to teach.";
      $(model ? "newDataOther" : "newModelOther").focus();
      return;
    }
    go.disabled = true;
    go.textContent = "Checking the memory it needs…";
    $("newMsg").textContent = "";
    try {
      await api("/api/training", { action: "request", ...d, project_name: $("newName").value.trim(),
        model, gguf_variant: m ? m[1] : "",
        max_steps: Number($("newLength").value) || null });
      await refreshTraining();
      $("training").scrollIntoView({ block: "start" });
      ask.querySelector("button")?.focus({ preventScroll: true });
    } catch (err) { $("newMsg").textContent = err.message; }
    go.disabled = false;
    go.textContent = "Review the run";
  };

  // ---- save a trained model for chatting ----
  let shownDone = null, lastExport, lastSaved = "";
  function drawDone(x) {
    lastExport = x;
    const run = x.run || {}, key = JSON.stringify([x.active, run.id, run.phase, trained]);
    if (key === shownDone) return;
    const box = $("trainDone"), had = box.querySelector("select")?.value;
    shownDone = key;
    box.replaceChildren();
    if (!trained.length) return;
    box.append(el("h3", "", "Use a model you trained"));
    const pick = el("select"), b = el("button", "", "Save it for chatting"), msg = el("p", "small");
    pick.setAttribute("aria-label", "Trained model");
    pick.append(...trained.map((t) => option(t.path, t.name)));
    if (trained.some((t) => t.path === had)) pick.value = had;
    msg.setAttribute("role", "status");
    if (x.active) msg.textContent = "Saving… this can take several minutes.";
    else if (run.phase === "error") { msg.className = "err"; msg.textContent = `It could not be saved: ${run.error}`; }
    else if (run.phase === "success") msg.textContent = `Saved${lastSaved ? ` as ${lastSaved}` : ""}. You can now pick it in Studio's chat.`;
    else msg.textContent = "Turns the training result into one file (GGUF) that Studio can chat with.";
    b.type = "button";
    b.disabled = x.active;
    b.onclick = async () => {
      b.disabled = true;
      msg.className = "small";
      msg.textContent = "Starting…";
      const t = trained.find((y) => y.path === pick.value);
      const name = t.name.replace(/[^A-Za-z0-9 _-]+/g, "-").replace(/^[^A-Za-z0-9]+/, "").slice(0, 60).trim() || "model";
      try {
        lastSaved = (await api("/api/training", { action: "export", checkpoint: t.path, name })).folder;
        shownDone = null;
        refreshTraining();
      } catch (err) { msg.className = "err"; msg.textContent = err.message; b.disabled = false; }
    };
    const row = el("div", "row2 save-row");
    row.append(pick, b);
    box.append(row, msg);
  }

  let timer = null, wasRunning = false;
  async function refreshTraining() {
    clearTimeout(timer);
    let wait = 5000;
    try {
      const r = await api("/api/training");
      drawSetup(r);
      drawRequest(r.request);
      const st = r.status, busy = r.request && ["waiting_for_user", "starting"].includes(r.request.state);
      $("trainNew").hidden = !st || st.running || busy;
      $("setupForget").hidden = !ready || !r.saved_key || Boolean(st && st.running);
      $("trainDone").hidden = !st || st.running || busy;
      if (!st) {
        wait = 10000;
        now.replaceChildren(...(r.stage === "error" ? [el("p", "err", r.message)] : []));
        past.replaceChildren();
      } else {
        if (wasRunning && !st.running) loadOptions();  // there is a new trained model
        wasRunning = st.running;
        // don't redraw a chart that is being read, unless the run has ended
        if (!st.running || !now.querySelector(".loss-chart:hover")) drawNow(st);
        drawDone(r.export);
        drawRuns(r.runs);
      }
      if (note) now.append(el("p", "err", note));
    } catch (e) { now.replaceChildren(el("p", "err", e.message)); }
    timer = setTimeout(refreshTraining, wait);
  }
  refreshTraining();
})();
