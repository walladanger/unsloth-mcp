// The windows without a frame (app_window.py and monitor_window.py): the page draws the title bar and
// the edges, and asks the program around it to move, resize or close. In a browser this only makes buttons.
window.frame = (() => {
  const root = document.documentElement;
  const own = new URLSearchParams(location.search).get("window") === "1";
  const api = (name, ...args) => window.pywebview?.api?.[name]?.(...args);
  const ICONS = {
    expand: "M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5", shrink: "M9 4v5H4M15 4v5h5M9 20v-5H4M15 20v-5h5",
    window: "M10 5H5v14h14v-5M13 5h6v6M19 5l-8 8", minimize: "M5 12h14", close: "M6 6l12 12M18 6 6 18",
    maximize: "M5 5h14v14H5z", full: "M4 5h16v14H4zM8 9h8v6H8z", charts: "M4 19h16M5 15l4-5 4 3 6-8",
  };
  function icon(name, label, press) {
    const b = document.createElement("button");
    b.className = "ghost mon-btn";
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
  // eight strips along the window's edge that can be pulled
  function edges(parent) {
    for (const side of ["n", "s", "e", "w", "ne", "nw", "se", "sw"]) {
      const edge = document.createElement("div");
      edge.className = `mon-edge ${side}`;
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
      parent.append(edge);
    }
  }

  // ---- The control panel as an app: its header is the title bar ----
  const top = document.querySelector("header.top");
  if (own && top) {
    const drag = document.createElement("div"), box = document.createElement("div");
    const fill = () => api("maximize");
    drag.className = "win-drag pywebview-drag-region";
    drag.ondblclick = fill;
    box.className = "win-btns";
    box.append(icon("minimize", "Minimise", () => api("minimize")), icon("maximize", "Maximise", fill), icon("close", "Close", () => api("close")));
    root.dataset.app = "";
    top.prepend(drag);
    top.append(box);
    edges(document.body);
    // the header can wrap in a narrow window; what covers the page stays below it, so the window can always be closed
    new ResizeObserver(() => root.style.setProperty("--bar", `${top.offsetHeight}px`)).observe(top);
    addEventListener("keydown", (e) => { if (e.key === "F11") { e.preventDefault(); api("fullscreen"); } });
  }
  return { own, api, icon, edges };
})();
