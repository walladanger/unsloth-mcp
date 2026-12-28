// Light, dark, or the system's setting. Loaded in <head>, so the page never flashes the other one.
(() => {
  const root = document.documentElement, KEY = "unsloth-panel-style", LOOKS = ["unsloth", "unsloth-light", "unsloth-dark"];
  let saved = "";
  // the monitor's own window is told its look in the address
  try { saved = new URLSearchParams(location.search).get("style") || localStorage.getItem(KEY); } catch (e) {}
  if (LOOKS.includes(saved)) root.dataset.style = saved;  // otherwise the page keeps the one from config.toml

  addEventListener("DOMContentLoaded", () => {
    for (const choice of document.querySelectorAll("input[name=look]")) {
      choice.checked = choice.value === root.dataset.style;
      choice.onchange = () => {
        root.dataset.style = choice.value;
        try { localStorage.setItem(KEY, choice.value); } catch (e) {}
      };
    }
    // Unsloth's logo is only there if it was fetched with `unsloth-mcp get-unsloth-logo`.
    fetch("brand/unsloth/sticker-96.png", { method: "HEAD" }).then((r) => {
      if (!r.ok) return;
      root.classList.add("has-unsloth-logo");
      const link = document.createElement("link");
      link.rel = "icon";
      link.href = "brand/unsloth/sticker-96.png";
      document.head.append(link);
    }).catch(() => {});
  });
})();
