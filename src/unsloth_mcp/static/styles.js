// Panel style: the picker drawer, the previous/next buttons, and adding a design system.
(() => {
  const root = document.documentElement;
  const get = (id) => document.getElementById(id);
  const make = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  };
  const GROUPS = [["preset", "Presets"], ["yours", "Added by you"], ["classic", "Original styles"]];
  let all = [], fallback = "smolagent", turn = 0;

  // "faceplate-dark" -> {item, mode: "dark"}; mode "" follows the system
  function parse(id) {
    const item = all.find((s) => s.id === id) || all.find((s) => id === `${s.id}-light` || id === `${s.id}-dark`);
    return { item, mode: item && id !== item.id ? id.slice(item.id.length + 1) : "" };
  }
  const now = () => parse(root.dataset.style);
  const ordered = () => GROUPS.flatMap(([g]) => all.filter((s) => s.group === g));

  // A style can ask for the GPU gauges across the top (--layout:bridge).
  const memory = get("memory"), home = document.createComment("memory");
  memory.before(home);
  function layout() {
    const bridge = getComputedStyle(root).getPropertyValue("--layout").trim() === "bridge";
    if (bridge === memory.classList.contains("bridge")) return;
    memory.classList.toggle("bridge", bridge);
    if (bridge) document.querySelector("main").prepend(memory); else home.after(memory);
  }

  function favicon(id) {
    // The Unsloth styles use Unsloth's sticker as the tab icon; the others keep the browser default.
    let link = document.querySelector("link[rel=icon]");
    if (id.startsWith("unsloth")) {
      if (!link) { link = document.createElement("link"); link.rel = "icon"; document.head.append(link); }
      link.href = "brand/unsloth/sticker-96.png";
    } else if (link) link.remove();
  }

  function apply(id, sheet) {
    const swap = () => {
      const old = get("styleCss");
      if (old && old !== sheet) old.remove();
      if (sheet) { sheet.id = "styleCss"; sheet.media = "all"; }
      root.dataset.style = id;
      layout();
      favicon(id);
      show();
      document.dispatchEvent(new Event("stylechange"));
    };
    const moving = root.dataset.fx ? root.dataset.fx === "full" : !matchMedia("(prefers-reduced-motion:reduce)").matches;
    if (!document.startViewTransition || !moving) return swap();
    // the new style opens as a circle from the button that was pressed
    const from = document.activeElement?.closest("button")?.getBoundingClientRect();
    root.style.setProperty("--from-x", `${from ? from.x + from.width / 2 : innerWidth / 2}px`);
    root.style.setProperty("--from-y", `${from ? from.y + from.height / 2 : 0}px`);
    document.startViewTransition(swap).finished.catch(() => {});
  }

  function use(id) {
    const mine = ++turn;  // quick stepping: only the last pick is shown
    const { item } = parse(id);
    if (!item) return;
    try { localStorage.setItem("unsloth-panel-style", id); } catch (e) {}
    const loaded = get("styleCss");
    if (item.group === "classic") return apply(id, null);
    if (loaded && now().item === item) return apply(id, loaded);
    const link = document.createElement("link");
    link.rel = "stylesheet";
    link.media = "not all";  // fetched, but not shown until it is ready
    link.href = `styles/${item.id}.css?t=${Date.now()}`;
    link.onload = () => { if (mine === turn) apply(id, link); else link.remove(); };
    link.onerror = () => { link.remove(); get("styleMsg").textContent = `Could not load ${item.name}.`; };
    document.head.append(link);
  }

  // the same light or dark choice carries over to a style that has it
  const inMode = (item, mode) => (mode && item.modes.length > 1 ? `${item.id}-${mode}` : item.id);
  let wanted = "";  // light or dark, as last chosen
  let target = null;  // the style picked last, which may still be loading
  function pick(item) { target = item; use(inMode(item, wanted)); }
  function step(by) {
    const list = ordered();
    if (!list.length) return;
    const at = list.indexOf(target || now().item);
    pick(list[(at + by + list.length) % list.length]);
  }

  function thumb(s) {
    const t = make("span", "thumb");
    t.setAttribute("aria-hidden", "true");
    if (s.vars) {
      const dark = wanted ? wanted === "dark" : matchMedia("(prefers-color-scheme:dark)").matches;
      const mode = s.modes.includes(dark ? "dark" : "light") ? (dark ? "dark" : "light") : s.modes[0];
      for (const [k, v] of Object.entries(s.vars[mode])) t.style.setProperty(`--${k}`, v);
    } else t.dataset.style = s.id;
    const card = make("span", "t-card"), row = make("span", "t-row");
    row.append(make("span", "t-btn"), make("span", "t-line"));
    card.append(make("b", "", "3090"), make("i"), row);
    t.append(card);
    return t;
  }

  function show() {
    const { item, mode } = now();
    if (!item) return;
    get("styleOpen").textContent = item.name;
    get("styleOpen").title = "Change the panel style";
    get("styleName").textContent = item.name;
    get("styleBlurb").textContent = item.blurb;
    const modes = get("styleModes");
    modes.hidden = item.modes.length < 2;
    modes.replaceChildren(...[["", "Follow system"], ["light", "Light"], ["dark", "Dark"]].map(([m, label]) => {
      const b = make("button", "", label);
      b.type = "button";
      b.setAttribute("role", "radio");
      b.setAttribute("aria-checked", String(m === mode));
      b.onclick = () => { wanted = m; pick(item); drawGroups(); };
      return b;
    }));
    for (const b of document.querySelectorAll(".style-pick"))
      b.setAttribute("aria-pressed", String(b.dataset.id === item.id));
  }

  function drawGroups() {
    get("styleGroups").replaceChildren(...GROUPS.flatMap(([g, title]) => {
      const list = all.filter((s) => s.group === g);
      if (!list.length) return [];
      const grid = make("div", "style-grid");
      for (const s of list) {
        const box = make("div", "style-item"), b = make("button", "style-pick");
        b.type = "button";
        b.dataset.id = s.id;
        b.append(thumb(s), make("span", "cap", s.name));
        b.onclick = () => pick(s);
        box.append(b);
        if (g === "yours") {
          const rm = make("button", "style-rm", "Remove");
          rm.type = "button";
          rm.setAttribute("aria-label", `Remove ${s.name}`);
          rm.onclick = () => remove(s);
          box.append(rm);
        }
        grid.append(box);
      }
      return [make("h3", "", title), grid];
    }));
    show();
  }

  async function call(body) {
    const r = await fetch("api/styles", body && { method: "POST", headers: { "Content-Type": "application/json" },
                                                  body: JSON.stringify(body) });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || r.statusText);
    all = data.styles;
    fallback = data.default;
    return data;
  }

  async function remove(s) {
    const msg = get("styleMsg"), using = now().item === s;
    try {
      await call({ remove: s.id });
      msg.textContent = `Removed ${s.name}.`;
      if (using) { target = null; use(parse(fallback).item ? fallback : "smolagent"); }
      drawGroups();
    } catch (e) { msg.textContent = e.message; }
  }

  async function add(file) {
    const msg = get("styleMsg");
    msg.textContent = `Adding ${file.name}…`;
    try {
      let data;
      try { data = JSON.parse(await file.text()); } catch (e) { throw new Error(`${file.name} is not a JSON file.`); }
      const r = await call({ file: data, filename: file.name });
      const item = parse(r.added).item;
      drawGroups();
      pick(item);
      msg.textContent = [`Added ${item.name}.`, ...r.notes].join(" ");
    } catch (e) { msg.textContent = e.message; }
  }

  const drawer = get("styles");
  function toggle(open) {
    drawer.hidden = !open;
    if (open) { drawGroups(); get("stylesClose").focus(); } else get("styleOpen").focus();
  }
  get("styleOpen").onclick = () => toggle(drawer.hidden);
  get("stylesClose").onclick = () => toggle(false);
  get("stylePrev").onclick = get("stylePrev2").onclick = () => step(-1);
  get("styleNext").onclick = get("styleNext2").onclick = () => step(1);
  get("styleAdd").onclick = () => get("styleFile").click();
  get("styleFile").onchange = (e) => { if (e.target.files[0]) add(e.target.files[0]); e.target.value = ""; };
  drawer.addEventListener("keydown", (e) => {
    if (e.key === "Escape") toggle(false);
    else if (e.key === "ArrowRight" || e.key === "ArrowLeft") { e.preventDefault(); step(e.key === "ArrowRight" ? 1 : -1); }
  });

  layout();
  favicon(root.dataset.style);
  // Unsloth's logo is only there if it was fetched with `unsloth-mcp get-unsloth-logo`.
  fetch("brand/unsloth/sticker-96.png", { method: "HEAD" })
    .then((r) => { if (r.ok) root.classList.add("has-unsloth-logo"); })
    .catch(() => {});
  call().then(() => {
    if (!now().item) use(parse(fallback).item ? fallback : "smolagent");  // the picked style was removed
    wanted = now().mode;
    show();
  }).catch(() => {});
})();
