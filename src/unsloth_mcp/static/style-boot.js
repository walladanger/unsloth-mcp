// Runs in <head>, before the first paint: the style this browser picked, or the configured one.
(() => {
  const root = document.documentElement;
  try {
    // the monitor's own window is told its style in the address
    const asked = new URLSearchParams(location.search);
    const saved = asked.get("style") || localStorage.getItem("unsloth-panel-style");
    if (asked.get("fx")) root.dataset.fxAsked = asked.get("fx");
    if (saved && /^[a-z0-9-]+$/.test(saved)) root.dataset.style = saved;
  } catch (e) {}
  const base = root.dataset.style.replace(/-(light|dark)$/, "");
  // smolagent, unsloth and revline live in panel.css; every other style is its own file.
  // document.write keeps it render-blocking, so the page never flashes another style.
  if (!/^(smolagent|unsloth|revline)/.test(base))
    document.write(`<link rel="stylesheet" id="styleCss" href="styles/${base}.css">`);
})();
