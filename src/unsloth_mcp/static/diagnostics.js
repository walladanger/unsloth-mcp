(() => {
  const get = id => document.getElementById(id);
  const events = [], seen = new Set();
  let last, server;
  function record(event) {
    events.push({time: new Date().toISOString(), component: "panel", event,
                 elapsed_ms: Math.round(performance.now())});
    if (events.length > 100) events.shift();
  }
  window.panelHealth = event => {
    if (event === "state.received") {
      if (seen.has(event)) return;
      seen.add(event);
    } else {
      if (last === event) return;
      last = event;
    }
    record(event);
  };
  record("panel.boot");
  window.addEventListener("error", () => record("script.failed"), true);
  window.addEventListener("unhandledrejection", () => record("promise.failed"));
  function render() {
    const all = [...(server?.events || []), ...events].sort((a,b) => Date.parse(b.time)-Date.parse(a.time));
    get("diagText").textContent = all.filter(e => !get("diagErrors").checked ||
      e.error || /failed|timeout|failure|rollback|crash/.test(e.event))
      .map(e => [e.time, e.component, e.event, e.error, e.operation,
                 e.duration_ms == null ? "" : e.duration_ms + "ms"].filter(Boolean).join(" "))
      .join("\n") || "No matching events";
  }
  async function refresh() {
    try {
      const response = await fetch("/api/diagnostics", {cache:"no-store"});
      if (!response.ok) throw Error();
      server = await response.json();
      get("diagInfo").textContent = "Run " + server.run + (server.debug ? " · debug" : "") +
        (server.disk_logging ? " · disk logging active" : " · memory only");
    } catch {
      get("diagInfo").textContent = "Server unavailable. Showing cached and browser events.";
    }
    get("diagSave").disabled = false;
    render();
  }
  get("diagErrors").onchange = render;
  get("diagRefresh").onclick = refresh;
  get("diagSave").onclick = () => {
    const file = new Blob([JSON.stringify({server, panel:events}, null, 2)], {type:"application/json"});
    const a = document.createElement("a");
    a.href = URL.createObjectURL(file);
    a.download = "unsloth-diagnostics-" + Date.now() + ".json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 10000);
  };
  if (location.hash === "#diagnostics") window.addEventListener("load", refresh);
})();
