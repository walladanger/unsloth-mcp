// The monitor: every GPU, the CPU and RAM, read once a second.
// In the panel, the Memory card can be made taller, expanded over the whole page, or opened in a
// window of its own. That window (monitor.html) runs this same file and draws its own title bar.
(() => {
  const root = document.documentElement, memory = document.getElementById("memory"), mem = document.getElementById("mem");
  const solo = root.dataset.page === "monitor";
  const KEEP = 120;  // readings in the charts: two minutes
  const make = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  };
  const store = (key, value) => {
    try { return value === undefined ? localStorage.getItem(key) : localStorage.setItem(key, value); } catch (e) { return null; }
  };
  const ICONS = {
    expand: "M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5", shrink: "M9 4v5H4M15 4v5h5M9 20v-5H4M15 20v-5h5",
    window: "M10 5H5v14h14v-5M13 5h6v6M19 5l-8 8", minimize: "M5 12h14", close: "M6 6l12 12M18 6 6 18",
    full: "M4 5h16v14H4zM8 9h8v6H8z", charts: "M4 19h16M5 15l4-5 4 3 6-8",
  };
  function icon(name, label, press) {
    const b = make("button", "ghost mon-btn");
    b.type = "button";
    b.setAttribute("aria-label", label);
    b.title = label;
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"), path = document.createElementNS(svg.namespaceURI, "path");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("class", "ic");
    svg.setAttribute("aria-hidden", "true");
    path.setAttribute("d", ICONS[name]);
    svg.append(path);
    b.append(svg);
    b.onclick = press;
    return b;
  }

  const shell = make("div", "mon"), body = make("div", "mon-body"), more = make("div", "mon-more"), note = make("p", "mon-note");
  shell.id = "monitor";
  note.setAttribute("role", "status");
  body.append(note, more);
  shell.append(body);
  let on = false, parked = false, timer = 0, history = new Map(), lastGood = 0, lastSeq = 0;

  // ---- Readings ----
  const gb = (mib) => (mib / 1024).toFixed(1);
  const share = (used, total) => (used == null || !total ? null : Math.min(100, (100 * used) / total));
  // a colour variable as the browser resolves it: it may hold light-dark() or color-mix(), which a canvas cannot read
  const probe = make("i"), looks = getComputedStyle(probe);
  probe.hidden = true;
  memory.append(probe);
  const css = (name) => { probe.style.color = `var(${name})`; return looks.color; };
  function gaugesOf(d) {
    const list = d.gpus.map((g) => {
      const stats = [g.util_pct == null ? null : `${Math.round(g.util_pct)}% load`, g.temp_c == null ? null : `${Math.round(g.temp_c)}°C`,
                     g.power_w == null ? null : `${Math.round(g.power_w)}${g.power_limit_w ? ` of ${Math.round(g.power_limit_w)}` : ""} W`];
      return { key: `gpu${g.index}`, label: `GPU ${g.index} · ${g.name.replace(/^NVIDIA (GeForce )?/, "")}`,
               value: g.used_mib == null ? "Not reported" : `${gb(g.used_mib)} / ${g.total_mib ? gb(g.total_mib) : "?"} GB`,
               pct: share(g.used_mib, g.total_mib), load: g.util_pct, second: share(g.used_mib, g.total_mib),
               stats: stats.filter(Boolean).join("  ·  ") || "No load, heat or power reading",
               colour: d.gpu_colors[String(g.index)] || css("--mute"), busy: d.loading.includes(g.index) };
    });
    const cores = d.cpu.cores.length;
    list.push({ key: "cpu", label: "CPU", value: d.cpu.util_pct == null ? "Not reported" : `${Math.round(d.cpu.util_pct)}%`,
                pct: d.cpu.util_pct, load: d.cpu.util_pct, second: null, cores: d.cpu.cores,
                stats: cores ? `${cores} threads  ·  busiest ${Math.round(Math.max(0, ...d.cpu.cores))}%` : "", colour: css("--acc"), busy: false });
    list.push({ key: "ram", label: "RAM", value: `${gb(d.ram.used_mib)} / ${gb(d.ram.total_mib)} GB`, pct: share(d.ram.used_mib, d.ram.total_mib),
                load: share(d.ram.used_mib, d.ram.total_mib), second: null, stats: `${gb(d.ram.total_mib - d.ram.used_mib)} GB free`,
                colour: css("--ok"), busy: false });
    return list;
  }
  function drawGauges(list) {
    const have = new Map([...mem.querySelectorAll(".meter[data-key]")].map((m) => [m.dataset.key, m]));
    if (have.size !== list.length || list.some((g) => !have.has(g.key))) {
      have.clear();
      mem.replaceChildren(...list.map((g) => {
        const m = make("div", "meter"), row = make("div", "row"), p = make("div", "prog");
        m.dataset.key = g.key;
        row.append(make("span", "", g.label), make("span", "val"));
        p.append(make("i"));
        m.append(row, make("div", "mon-stats"), p);
        have.set(g.key, m);
        return m;
      }));
    }
    for (const g of list) {
      const m = have.get(g.key), pct = Math.round(g.pct ?? 0);
      m.classList.toggle("unknown", g.pct == null);
      m.style.setProperty("--pct", pct);
      m.style.setProperty("--gauge", g.colour);
      m.querySelector(".val").textContent = g.value;
      m.querySelector(".mon-stats").textContent = g.stats;
      m.querySelector(".prog").classList.toggle("hot", pct > 92);
      m.querySelector(".prog i").style.cssText = `width:${g.pct ?? 0}%;background:${g.colour}`;
    }
  }

  // ---- Charts: drawn once per reading, not per frame ----
  function drawCharts(list) {
    if (!shell.classList.contains("charts")) return;
    if (more.childElementCount !== list.length) {
      more.replaceChildren(...list.map((g) => {
        const f = make("figure"), cap = make("figcaption");
        cap.append(make("b", "", g.label), make("span"));
        f.append(cap, make("canvas"));
        return f;
      }));
      fill();
    }
    list.forEach((g, n) => {
      const f = more.children[n], c = f.querySelector("canvas"), points = history.get(g.key) || [];
      f.querySelector("span").textContent = g.key.startsWith("gpu") ? `load ${g.load == null ? "?" : Math.round(g.load) + "%"}, memory ${g.second == null ? "?" : Math.round(g.second) + "%"}`
        : `${g.load == null ? "?" : Math.round(g.load) + "%"}`;
      const scale = Math.min(devicePixelRatio || 1, 2), w = c.clientWidth, h = c.clientHeight, x = c.getContext("2d");
      if (!w) return;
      if (c.width !== Math.round(w * scale) || c.height !== Math.round(h * scale)) { c.width = Math.round(w * scale); c.height = Math.round(h * scale); }
      x.setTransform(scale, 0, 0, scale, 0, 0);
      x.clearRect(0, 0, w, h);
      const y = (v) => h - 3 - (v / 100) * (h - 6), step = (w - 30) / (KEEP - 1), left = (i) => w - (points.length - 1 - i) * step;
      x.font = `11px ${looks.fontFamily}`;
      x.fillStyle = css("--mute");
      x.strokeStyle = css("--line");
      x.lineWidth = 1;
      for (const v of [0, 50, 100]) {
        x.beginPath(); x.moveTo(30, Math.round(y(v)) + 0.5); x.lineTo(w, Math.round(y(v)) + 0.5); x.stroke();
        x.fillText(String(v), 0, Math.min(h - 2, Math.max(9, y(v) + 4)));
      }
      // a missing reading leaves a gap in the line
      const line = (field, dash) => {
        x.beginPath();
        let down = false;
        points.forEach((p, i) => { if (p[field] == null) down = false; else if (down) x.lineTo(left(i), y(p[field])); else { x.moveTo(left(i), y(p[field])); down = true; } });
        x.setLineDash(dash);
        x.stroke();
        x.setLineDash([]);
      };
      x.strokeStyle = g.colour;
      x.lineWidth = 2;
      line("load", []);
      x.lineWidth = 1.5;
      line("second", [4, 4]);
      if (g.cores) {  // each thread as a small bar behind the line
        x.globalAlpha = 0.25;
        x.fillStyle = g.colour;
        const cw = (w - 30) / g.cores.length;
        g.cores.forEach((v, i) => x.fillRect(30 + i * cw, y(v), Math.max(1, cw - 1), h - 3 - y(v)));
        x.globalAlpha = 1;
      }
    });
  }

  async function read() {
    clearTimeout(timer);
    if (!on || parked || document.hidden) return;
    let wait = 1000;
    try {
      const r = await fetch("api/monitor", { signal: AbortSignal.timeout(5000) }), d = await r.json();
      if (!r.ok) throw new Error(d.error || r.statusText);
      if (!on) return;
      wait = Math.max(1000, d.every_ms);
      lastGood = Date.now();
      const list = gaugesOf(d);
      if (d.seq !== lastSeq) {
        lastSeq = d.seq;
        for (const g of list) {
          const points = history.get(g.key) || [];
          points.push({ load: g.load, second: g.second });
          if (points.length > KEEP) points.shift();
          history.set(g.key, points);
        }
      }
      drawGauges(list);
      drawCharts(list);
      window.panelFx.gauges(list.map((g) => ({ pct: (g.pct ?? 0) / 100, colour: g.colour, busy: g.busy })));
      shell.classList.remove("stale");
      note.textContent = d.gpu_source === "none" ? "No NVIDIA GPU readings: the driver's tools were not found."
        : d.rejected.length ? `Left out as impossible: ${d.rejected.join(", ")}.` : "";
    } catch (e) {
      shell.classList.add("stale");
      note.textContent = lastGood ? `No reading since ${new Date(lastGood).toLocaleTimeString()}. The numbers below are old.` : "Waiting for the first reading…";
    }
    timer = setTimeout(read, wait);
  }

  // ---- Size: the scene takes the space the gauges and charts leave ----
  const LOW = -150, HIGH = 700;
  const extra = (px) => memory.style.setProperty("--extra", `${Math.round(px)}px`);
  function fill() {
    if (!on) return;
    const style = getComputedStyle(shell), scenic = root.classList.contains("has-scene");
    const room = shell.clientHeight - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom);
    const left = () => room - body.getBoundingClientRect().height;
    more.style.removeProperty("--chart");
    let zoom = 1;
    for (const z of [1, 0.85, 0.7, 0.6, 0.5]) {  // a small window shows everything smaller before it scrolls
      body.style.zoom = zoom = z;
      extra(scenic ? LOW : 0);
      if (left() >= 0) break;
    }
    if (scenic) {
      // how much the card grows for each pixel asked depends on the style: rows that each grow, or a smallest height
      let ask = LOW, before = left() / zoom, next = LOW + Math.max(0, before);
      for (let i = 0; i < 4 && Math.abs(next - ask) > 2; i++) {
        extra(next);
        const now = left() / zoom, gives = (before - now) / (next - ask);
        ask = next;
        before = now;
        next = Math.max(LOW, ask + now / (gives > 0.2 ? gives : 1));
      }
      if (before < 0) extra(next);
    } else {  // no scene to stretch: the charts grow instead
      const rows = getComputedStyle(more).gridTemplateRows.split(" ").length;
      more.style.setProperty("--chart", `${Math.min(560, 84 + Math.max(0, Math.floor(left() / zoom / rows)))}px`);
    }
  }
  const sizes = new ResizeObserver(fill);
  sizes.observe(shell);
  sizes.observe(mem);  // its height changes with the style, the font and the number of cards
  document.addEventListener("stylechange", fill);
  document.addEventListener("scenechange", fill);
  document.fonts?.ready.then(fill);

  function start() {
    on = true;
    history = new Map();
    window.panelFx.steady(true);
    fill();
    read();
  }
  function charts(show) {
    shell.classList.toggle("charts", show);
    store("unsloth-monitor-charts", show ? "1" : "0");
    if (!show) more.replaceChildren();
    fill();
    read();
  }
  function park(yes) {  // called by the window's process when it is minimised and restored
    parked = yes;
    window.panelFx.park(yes);
    if (!yes) read();
  }
  document.addEventListener("visibilitychange", () => { if (!document.hidden) read(); });
  window.monitor = { get on() { return on; }, park };

  // ---- In the panel ----
  if (!solo) {
    const place = document.createComment("memory"), tools = make("div", "mon-tools");
    let wasBridge = false;
    function swap(open) {
      if (open) {
        wasBridge = memory.classList.contains("bridge");
        memory.before(place);
        body.prepend(memory);
        memory.classList.add("bridge");
        mem.replaceChildren();
        document.body.append(shell);
        shell.classList.toggle("charts", true);
      } else {
        on = false;
        clearTimeout(timer);
        place.replaceWith(memory);
        memory.classList.toggle("bridge", wasBridge);
        shell.remove();
        more.replaceChildren();
        mem.replaceChildren();
        height(saved());
        window.panelFx.steady(false);
        document.dispatchEvent(new Event("monitor-closed"));
      }
      for (const e of document.querySelectorAll("header.top, main, #styles")) e.inert = open;
      document.body.style.overflow = open ? "hidden" : "";
      big.replaceWith(big = expander(open));
      if (open) start();
    }
    function toggle(open) {
      const from = big.getBoundingClientRect(), focus = () => big.focus({ preventScroll: true });
      root.style.setProperty("--from-x", `${from.x + from.width / 2}px`);
      root.style.setProperty("--from-y", `${from.y + from.height / 2}px`);
      if (document.startViewTransition && root.dataset.fx === "full") document.startViewTransition(() => swap(open)).updateCallbackDone.then(focus);
      else { swap(open); focus(); }
    }
    const expander = (open) => icon(open ? "shrink" : "expand", open ? "Close the full monitor" : "Expand the monitor", () => toggle(!open));
    let big = expander(false);
    async function separate() {
      const style = root.dataset.style, fx = root.dataset.fx, bg = getComputedStyle(root).getPropertyValue("--bg").trim();
      let native = false;
      try {
        const r = await fetch("api/monitor/window", { method: "POST", headers: { "Content-Type": "application/json" },
                                                      body: JSON.stringify({ style, fx, background: bg }) });
        native = (await r.json()).native === true;
      } catch (e) {}
      if (!native) window.open(`monitor?${new URLSearchParams({ window: "popup", style, fx })}`, "unsloth-monitor", "popup,width=980,height=640");
      if (on) toggle(false);
    }
    tools.append(icon("window", "Open the monitor in its own window", separate), big);
    memory.append(tools);
    addEventListener("keydown", (e) => { if (e.key === "Escape" && on) toggle(false); });

    // the bottom edge of the card sets its height, for styles with a scene
    const grip = make("div", "mon-grip");
    grip.tabIndex = 0;
    grip.setAttribute("role", "separator");
    grip.setAttribute("aria-orientation", "horizontal");
    grip.setAttribute("aria-label", "Monitor height");
    grip.title = "Drag to change the height. Double-click to reset.";
    grip.setAttribute("aria-valuemin", LOW);
    grip.setAttribute("aria-valuemax", HIGH);
    const saved = () => Math.min(HIGH, Math.max(LOW, Number(store("unsloth-monitor-height")) || 0));
    function height(px, keep) {
      const v = Math.min(HIGH, Math.max(LOW, px));
      extra(v);
      grip.setAttribute("aria-valuenow", Math.round(v));
      if (keep) store("unsloth-monitor-height", Math.round(v));
      return v;
    }
    grip.onpointerdown = (e) => {
      const from = e.clientY, was = saved();
      grip.setPointerCapture(e.pointerId);
      grip.onpointermove = (m) => height(was + m.clientY - from);
      grip.onpointerup = grip.onpointercancel = (u) => { height(was + u.clientY - from, true); grip.onpointermove = grip.onpointerup = grip.onpointercancel = null; };
    };
    grip.ondblclick = () => height(0, true);
    grip.onkeydown = (e) => {
      const by = { ArrowDown: 20, ArrowUp: -20 }[e.key];
      if (by) { e.preventDefault(); height(saved() + by, true); }
    };
    memory.append(grip);
    height(saved());
    return;
  }

  // ---- In its own window ----
  const main = document.querySelector("main"), bar = make("div", "mon-bar"), drag = make("div", "mon-drag pywebview-drag-region", "Monitor");
  const own = new URLSearchParams(location.search).get("window") === "1";  // the frameless one
  const api = (name, ...args) => window.pywebview?.api?.[name]?.(...args);
  const levels = window.panelFx.levels, fx = make("button", "ghost mon-btn mon-fx");
  const name = () => { fx.textContent = `Effects: ${levels.find(([id]) => id === root.dataset.fx)[1]}`; };
  fx.type = "button";
  fx.title = "Full, Calm or Off";
  fx.onclick = () => { window.panelFx.setLevel(levels[(levels.findIndex(([id]) => id === root.dataset.fx) + 1) % 3][0]); name(); };
  name();
  const chartBtn = icon("charts", "Charts", () => { const show = !shell.classList.contains("charts"); charts(show); chartBtn.setAttribute("aria-pressed", String(show)); });
  const screen = () => (own ? api("fullscreen") : document.fullscreenElement ? document.exitFullscreen() : root.requestFullscreen());
  bar.append(drag, fx, chartBtn);
  if (own) bar.append(icon("minimize", "Minimise", () => api("minimize")));
  bar.append(icon("full", "Full screen", screen), icon("close", "Close", () => (own ? api("close") : window.close())));
  drag.ondblclick = screen;
  body.prepend(memory);
  main.replaceWith(shell);
  shell.classList.add("solo");
  shell.prepend(bar);
  if (own) {  // no frame, so the page supplies the edges to pull
    for (const side of ["n", "s", "e", "w", "ne", "nw", "se", "sw"]) {
      const edge = make("div", `mon-edge ${side}`);
      edge.onpointerdown = (e) => {
        const x = e.screenX, y = e.screenY, w = innerWidth, h = innerHeight;
        let sending = false, next = null;
        edge.setPointerCapture(e.pointerId);
        const send = async () => {
          if (sending || !next) return;
          sending = true;
          const size = next;
          next = null;
          await api("resize", ...size, side.includes("w"), side.includes("n"));
          sending = false;
          send();
        };
        edge.onpointermove = (m) => {
          const dx = m.screenX - x, dy = m.screenY - y;
          next = [w + (side.includes("e") ? dx : side.includes("w") ? -dx : 0), h + (side.includes("s") ? dy : side.includes("n") ? -dy : 0)];
          send();
        };
        edge.onpointerup = edge.onpointercancel = () => { edge.onpointermove = null; };
      };
      shell.append(edge);
    }
  }
  const wanted = store("unsloth-monitor-charts");
  if (wanted === "1" || (wanted === null && getComputedStyle(root).getPropertyValue("--scene").trim() === "")) { shell.classList.add("charts"); chartBtn.setAttribute("aria-pressed", "true"); }
  start();
})();
