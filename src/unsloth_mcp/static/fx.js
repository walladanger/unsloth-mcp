// Tabs, motion and the 3D scene, for styles that ask for them (--tabs:on, --scene:<name>).
// The original styles ask for neither, so this file leaves them alone and loads no 3D code.
(() => {
  const root = document.documentElement, main = document.querySelector("main");
  const get = (id) => document.getElementById(id);
  const wants = (name) => getComputedStyle(root).getPropertyValue(name).trim();
  const store = (key, value) => {
    try { return value === undefined ? localStorage.getItem(key) : localStorage.setItem(key, value); } catch (e) { return null; }
  };

  // ---- Effects: full, calm or off ----
  const LEVELS = [["full", "Full", "3D scene and motion. The scene pauses when the panel is hidden or idle."],
                  ["calm", "Calm", "The scene is a still picture that changes with GPU memory. No motion."],
                  ["off", "Off", "No 3D and no motion, so the panel uses no extra GPU memory."]];
  const solo = root.dataset.page === "monitor";  // the monitor's own window: no tabs, no drawer
  function level() {
    const saved = root.dataset.fxAsked || store("unsloth-panel-fx");
    if (LEVELS.some(([id]) => id === saved)) return saved;
    return matchMedia("(prefers-reduced-motion:reduce)").matches ? "calm" : "full";
  }
  const full = () => root.dataset.fx === "full";
  root.dataset.fx = level();
  function setLevel(id) {
    delete root.dataset.fxAsked;
    store("unsloth-panel-fx", id);
    root.dataset.fx = id;
    drawLevels();
    scene();
  }
  function drawLevels() {
    if (solo) return;
    get("fxModes").replaceChildren(...LEVELS.map(([id, label]) => {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = label;
      b.setAttribute("role", "radio");
      b.setAttribute("aria-checked", String(root.dataset.fx === id));
      b.onclick = () => {
        setLevel(id);
        get("fxModes").querySelector("[aria-checked=true]").focus();
      };
      return b;
    }));
    get("fxHelp").textContent = LEVELS.find(([id]) => id === root.dataset.fx)[2];
  }

  // ---- Tabs: a card's data-tab says where it goes; a card without one goes in System ----
  const TABS = [["run", "Run"], ["find", "Find models"], ["training", "Fine-tune"], ["apps", "Apps and speed"], ["system", "System"]];
  const tabOf = (card) => (TABS.some(([id]) => id === card.dataset.tab) ? card.dataset.tab : "system");
  const cards = () => [...main.querySelectorAll(".col > .card")];
  const nav = document.createElement("nav"), set = document.createElement("div"), mark = document.createElement("span");
  nav.id = "tabs";
  nav.setAttribute("aria-label", "Panel sections");
  set.className = "tab-set";
  mark.className = "tab-mark";
  nav.append(set);
  set.append(mark, ...TABS.map(([id, label]) => {
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.to = id;
    b.textContent = label;
    b.onclick = () => open(id);
    return b;
  }));
  let tab = store("unsloth-panel-tab");
  if (!TABS.some(([id]) => id === tab)) tab = "run";
  let tabbed = false;

  function placeMark() {
    const b = nav.querySelector("[aria-current]");
    if (!b || !tabbed) return;
    nav.style.setProperty("--mark-x", `${b.offsetLeft}px`);
    nav.style.setProperty("--mark-w", `${b.offsetWidth}px`);
  }
  function sort() {
    for (const c of cards()) c.classList.toggle("off-tab", tabbed && tabOf(c) !== tab);
    for (const b of nav.querySelectorAll("button"))
      if (b.dataset.to === tab) b.setAttribute("aria-current", "true"); else b.removeAttribute("aria-current");
    placeMark();
  }
  function open(id, quiet) {
    if (id === tab && !quiet) return;
    const at = TABS.findIndex(([t]) => t === id), dir = Math.sign(at - TABS.findIndex(([t]) => t === tab));
    tab = id;
    store("unsloth-panel-tab", id);
    sort();
    stage?.event("tab", at);
    if (full()) unfold(dir);
  }
  // Every card of the tab gets .opening; the style's own CSS decides what that looks like.
  // --i is the card's turn, --dir the side it comes from, --from-x/y the pressed tab as seen from the card.
  function unfold(dir) {
    const from = nav.querySelector("[aria-current]").getBoundingClientRect();
    const showing = cards().filter((c) => c.offsetParent);
    for (const c of cards()) c.classList.remove("opening");
    showing.forEach((c, i) => {
      const box = c.getBoundingClientRect();
      c.style.setProperty("--i", i);
      c.style.setProperty("--dir", dir || 1);
      c.style.setProperty("--from-x", `${from.x + from.width / 2 - box.x}px`);
      c.style.setProperty("--from-y", `${from.bottom - box.y}px`);
      c.classList.add("opening");
    });
  }
  main.addEventListener("animationend", (e) => {
    if (e.target.classList.contains("card") && !e.pseudoElement) e.target.classList.remove("opening");
  });
  // show the tab that holds a card, before the page scrolls to it
  function reveal(id) {
    const card = get(id)?.closest(".card");
    if (tabbed && card && !card.closest("#memory")) open(tabOf(card));
  }
  const fromHash = () => { if (location.hash.length > 1) { reveal(location.hash.slice(1)); get(location.hash.slice(1))?.scrollIntoView(); } };
  addEventListener("hashchange", fromHash);
  new ResizeObserver(placeMark).observe(nav);

  function tabs() {
    tabbed = wants("--tabs") === "on";
    main.classList.toggle("tabbed", tabbed);
    if (solo) return;
    if (tabbed) (get("memory").classList.contains("bridge") ? get("memory").after(nav) : main.prepend(nav));
    else nav.remove();
    sort();
  }

  // ---- The scene: drawn on one canvas inside the Memory card; each style places it ----
  let stage = null, canvas = null, turn = 0, gpus = [], steady = solo;
  function drop() {
    stage?.end();
    canvas?.remove();
    stage = canvas = null;
    root.classList.remove("has-scene");
    document.dispatchEvent(new Event("scenechange"));
  }
  async function scene() {
    const mine = ++turn, name = wants("--scene");
    if (!solo) get("fxRow").hidden = !name && !tabbed;
    if (!name || root.dataset.fx === "off") return drop();
    try {
      const { createStage } = await import("./scenes.js");
      if (mine !== turn) return;
      if (!stage) {
        canvas = document.createElement("canvas");
        canvas.id = "scene";
        canvas.setAttribute("aria-hidden", "true");
        get("memory").prepend(canvas);
        stage = createStage(canvas);
      }
      root.classList.add("has-scene");
      stage.still(!full());
      stage.steady(steady);
      stage.show(name);
      stage.gpus(gpus);
      document.dispatchEvent(new Event("scenechange"));
    } catch (e) {
      drop();  // no WebGL: the style's plain background stays
      console.info("Panel scene not available:", e.message);
    }
  }

  // ---- Actions: what the engine did since the last refresh ----
  let before = null;
  function status(st, colours) {
    const live = st.instances.filter((i) => i.state !== "stopped");
    const loading = live.filter((i) => i.state === "starting");
    if (!window.monitor?.on) gpus = (st.gpus || []).map((g) => ({
      pct: Math.min(1, g.used_mib / g.total_mib), colour: colours[String(g.index)] || wants("--mute") || "#888888",
      busy: loading.some((i) => !i.gpu_indices?.length || i.gpu_indices.map(String).includes(String(g.index))),
    }));
    if (!window.monitor?.on) stage?.gpus(gpus);
    const after = new Map(live.map((i) => [i.instance, i.state]));
    if (before) {
      for (const [name, state] of after) {
        if (before.get(name) === state) continue;
        if (state === "starting" || state === "ready") {
          stage?.event(state === "ready" ? "ready" : "load");
          if (full()) document.querySelector(`.inst[data-name="${CSS.escape(name)}"]`)?.classList.add(state === "ready" ? "now-ready" : "now-loading");
        }
      }
      for (const name of before.keys()) if (!after.has(name)) stage?.event("unload");
    }
    before = after;
    // the cards are redrawn on every refresh: keep a running animation in step
    root.style.setProperty("--clock", `${-(performance.now() % 60000)}ms`);
  }

  // a press leaves a mark where it landed; styles without --tabs draw nothing
  document.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b || !full() || !tabbed) return;
    const box = b.getBoundingClientRect(), key = !e.clientX && !e.clientY;
    const p = document.createElement("span");
    p.className = "press" + (b.classList.contains("pri") ? " big" : "");
    p.style.left = `${key ? box.x + box.width / 2 : e.clientX}px`;
    p.style.top = `${key ? box.y + box.height / 2 : e.clientY}px`;
    p.onanimationend = () => p.remove();
    setTimeout(() => p.remove(), 1500);
    document.body.append(p);
  });

  function restyle() { tabs(); drawLevels(); scene(); }
  document.addEventListener("stylechange", restyle);
  matchMedia("(prefers-color-scheme:dark)").addEventListener("change", () => scene());
  matchMedia("(prefers-reduced-motion:reduce)").addEventListener("change", () => { root.dataset.fx = level(); drawLevels(); scene(); });
  // the monitor sends every gauge it shows, so each one has its place in the scene
  function gauges(list) {
    const was = gpus.some((g) => g.busy), is = list.some((g) => g.busy);
    gpus = list;
    stage?.gpus(gpus);
    if (solo && was !== is) stage?.event(is ? "load" : "ready");
  }
  window.panelFx = { status, reveal, gauges, setLevel, levels: LEVELS.map(([id, label]) => [id, label]),
                     steady: (on) => { steady = on; stage?.steady(on); }, park: (on) => stage?.park(on) };
  restyle();
  fromHash();
})();
