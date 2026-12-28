// Updates card: this version, the one on GitHub, install or go back, and what to follow.
// The launcher does the work (docs/updates.md); this only shows its state and asks for things.
(() => {
  const box = $("updateBox");
  let editing = false;   // the settings form is open: don't redraw it while the user types
  let confirming = "";   // "install" or "back", while asking about loaded models
  let drawn = "";
  let running = "";      // the version this page came from

  const day = (iso) => (iso ? new Date(iso).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" }) : "");
  const name = (v) => `${v.version || ""} (${(v.commit || v.sha).slice(0, 7)})`.trim();
  const button = (text, cls, fn) => {
    const b = el("button", cls, text);
    b.type = "button";
    b.onclick = fn;
    return b;
  };
  function link(text, href) {
    const a = el("a", "small", text);
    a.href = href; a.target = "_blank"; a.rel = "noopener";
    return a;
  }

  async function send(body) {
    confirming = "";
    try {
      await api("/api/update", body);
      editing = false;
      await refreshUpdates(true);
    } catch (e) { showError(e.message); }
  }
  function showError(text) {
    box.querySelector(".err")?.remove();
    box.append(el("p", "err", text));
  }
  function ask(action, s) {
    // say first what the switch interrupts, if anything
    if (!s.loaded.length && !s.busy && !s.asking) return send({ action });
    confirming = action;
    draw(s);
  }

  function confirmRow(s) {
    const what = confirming === "back" ? "Going back" : "Updating";
    const n = s.loaded.length;
    const parts = [];
    if (n) parts.push(`${n === 1 ? "the loaded model unloads" : `${n} loaded models unload`} and then loads again`);
    if (s.busy) parts.push("the model download stops, and resumes when you start it again");
    if (s.asking) parts.push("the fine-tuning request that waits for you is dropped");
    const wrap = el("div", "dl-box");
    wrap.append(el("p", "", `${what}: ${parts.join("; ")}.${n ? " Apps using a model are cut off." : ""}`));
    const row = el("div", "row2");
    const action = confirming;
    row.append(button(action === "back" ? "Go back now" : "Update now", "pri", () => send({ action })),
               button("Cancel", "ghost", () => { confirming = ""; draw(s); }));
    wrap.append(row);
    return wrap;
  }

  function settingsForm(s) {
    const d = el("details", "more");
    d.open = editing;
    d.ontoggle = () => { editing = d.open; };
    d.append(el("summary", "", "What to follow"));
    const field = (label, id, value) => {
      const l = el("label", "lbl", label);
      l.htmlFor = id;
      const i = document.createElement("input");
      i.id = id; i.value = value; i.spellcheck = false;
      d.append(l, i);
      return i;
    };
    const repo = field("GitHub repo", "updRepo", s.repo);
    const branch = field("Branch", "updBranch", s.branch);
    const l = el("label", "lbl", "When there is an update");
    l.htmlFor = "updMode";
    const mode = document.createElement("select");
    mode.id = "updMode";
    mode.add(new Option("Wait for my click", "click"));
    mode.add(new Option("Install when nothing is in use", "auto"));
    mode.value = s.mode;
    d.append(l, mode,
      el("p", "muted small", "Whoever can change that branch can run code on this PC, so only follow one you trust."),
      button("Save", "", () => send({ repo: repo.value.trim(), branch: branch.value.trim(), mode: mode.value })));
    return d;
  }

  function draw(s) {
    if (!s.managed) {
      box.replaceChildren(el("p", "", `Version ${s.version}`),
        el("p", "muted small", "This copy was installed by hand, so it can't update itself. Run scripts\\install.ps1 once to turn updates on."));
      return;
    }
    const out = [];
    const cur = s.current || { version: s.version, commit: s.commit };
    const head = el("p", "", `Version ${name(cur)} `);
    if (s.test) head.append(el("span", "tag warn", "Test install"));
    out.push(head);
    if (s.last_result) out.push(el("p", s.last_result.ok ? "note" : "note warn", s.last_result.message));

    const row = el("div", "row2");
    if (s.checking_update) {
      out.push(el("p", "muted", "Checking the new version. If anything is wrong, the previous one comes back by itself."));
    } else if (s.activity) {
      out.push(el("p", "muted", `${s.activity.step}…`));
      if (s.activity.step.startsWith("Waiting")) row.append(button("Update now", "pri", () => ask("install", s)));
    } else {
      const a = s.available;
      if (a) {
        const p = el("p", "", `Available: ${a.title || a.sha.slice(0, 7)} `);
        p.append(el("span", "muted small", [a.sha.slice(0, 7), day(a.date)].filter(Boolean).join(", ")));
        out.push(p);
        if (s.skipped) out.push(el("p", "muted small", `Skipped: ${s.skipped}`));
        row.append(button(s.skipped ? "Try it again" : "Update", s.skipped ? "" : "pri", () => ask("install", s)));
      } else if (s.last_check) {
        out.push(el("p", "muted", "Up to date."));
      }
      row.append(button("Check now", "", () => send({ action: "check" })));
      if (s.previous) row.append(button(`Go back to ${name(s.previous)}`, "", () => ask("back", s)));
    }
    if (confirming) out.push(confirmRow(s));
    else if (row.children.length) out.push(row);
    if (s.last_error) out.push(el("p", "err", s.last_error));
    const links = el("p", "small");
    if (s.available) links.append(link("See what changed", `https://github.com/${s.repo}/compare/${cur.commit}...${s.available.sha}`), " ");
    if (s.test) links.append(link("Release this version", `https://github.com/${s.repo}/actions/workflows/release-stable.yml`), ` using commit ${cur.commit}`);
    if (links.childNodes.length) out.push(links);
    if (s.last_check) out.push(el("p", "muted small", `Following ${s.repo}, branch ${s.branch}. Checked ${new Date(s.last_check * 1000).toLocaleString()}.`));
    out.push(settingsForm(s));
    box.replaceChildren(...out);
  }

  async function refreshUpdates(force) {
    let s;
    try { s = await api("/api/update"); } catch (e) { return; } // restarting; the status line says so
    if (running && s.commit !== running) return location.reload(); // another version answers now
    running = s.commit;
    const key = JSON.stringify({ ...s, loaded: s.loaded.length });
    if (!force && (editing || confirming || key === drawn)) return;
    drawn = key;
    draw(s);
  }
  refreshUpdates();
  setInterval(refreshUpdates, 3000);
})();
