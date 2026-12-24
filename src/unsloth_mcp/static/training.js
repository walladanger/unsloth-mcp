// The Fine-tuning card: a run waiting for the user's yes, the run in progress, recent runs.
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
    if (!r) return;
    if (r.state !== "waiting_for_user") {
      if (r.state === "starting") ask.append(el("p", "tag warn", "Starting: freeing the GPUs and handing the run to Studio…"));
      if (r.state === "failed") ask.append(el("p", "err", `The run did not start: ${r.message}`));
      return;
    }
    const run = r.run, plan = r.plan || {};
    const box = el("div", "dl-box");
    box.append(el("strong", "", "An app wants to start a training run"));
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
    const go = el("button", "pri", "Start training"), no = el("button", "ghost", "Decline");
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
    now.append(head);
    if (st.running && st.message) now.append(el("p", "muted small", st.message));
    if (st.error) now.append(el("p", "err", st.error));
    if (st.loss !== null && st.loss !== undefined) {
      const f = el("div", "facts");
      f.append(el("span", "tag", `loss ${num(st.loss)}`));
      if (st.running) f.append(el("span", "tag", `${time(st.elapsed_seconds)} so far`), el("span", "tag", `${time(st.eta_seconds)} left`));
      now.append(f);
    }
    if (st.loss_curve.length > 1) now.append(lossChart(st.loss_curve));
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

  let timer = null;
  async function refreshTraining() {
    clearTimeout(timer);
    let wait = 5000;
    try {
      const r = await api("/api/training");
      drawRequest(r.request);
      if (r.error) {
        wait = 15000;
        now.replaceChildren(el("p", "muted", r.error));
        past.replaceChildren();
      } else {
        // don't redraw a chart that is being read, unless the run has ended
        if (!r.status.running || !now.querySelector(".loss-chart:hover")) drawNow(r.status);
        drawRuns(r.runs);
      }
      if (note) now.append(el("p", "err", note));
    } catch (e) { now.replaceChildren(el("p", "err", e.message)); }
    timer = setTimeout(refreshTraining, wait);
  }
  refreshTraining();
})();
