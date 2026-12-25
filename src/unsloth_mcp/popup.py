"""The tray's status popup: one row per GPU in the PC, each with its coloured light.

Left-clicking the tray icon opens it near the clock. Each GPU shows its light (dim while a
model loads on it, bright with a faint glow once ready), its name, what is loaded on it and
its VRAM. GPUs without a colour in [mcp] gpu_colors (the display card) are listed as not used.
It runs as its own small process (tkinter, part of Python on Windows), so the tray's own
event loop is never blocked, and it closes when it loses focus or on Escape.
"""

from __future__ import annotations

import argparse
import threading
from typing import Any

import httpx

from . import styles
from .app_window import open_panel
from .tray import DIM, FALLBACK_LIT, _hex, dim

PALETTES = {  # from the panel styles: Unsloth dark, and SmolAgent graphite
    "unsloth": {"bg": "#181818", "card": "#272727", "line": "#3A3A3A", "fg": "#FCFCFC",
                "mute": "#B0B0B0", "acc": "#17B88B", "on_acc": "#FFFFFF", "bad": "#ED716A",
                "font": "Inter"},
    "smolagent": {"bg": "#17181A", "card": "#202124", "line": "#33353A", "fg": "#ECECEC",
                  "mute": "#9A9CA3", "acc": "#FF6A13", "on_acc": "#111111", "bad": "#EF4444",
                  "font": "Barlow"},
}
IDLE = "#94A3B8"


def _short(name: str) -> str:
    return name.replace("NVIDIA ", "").replace("GeForce ", "")


def _ctx(n: int | None) -> str:
    return f"{round(n / 1024)}K" if n and n >= 1024 else str(n or "?")


def gpu_rows(state: dict[str, Any] | None, gpu_colors: dict[str, str]) -> list[dict[str, Any]]:
    """One row per GPU nvidia-smi reports, with its light and what is loaded on it."""
    st = (state or {}).get("status", {})
    gpus = st.get("gpus") or [{"index": int(i), "name": f"GPU {i}", "used_mib": 0, "total_mib": 0}
                              for i in sorted(gpu_colors, key=int)]
    on: dict[str, list[dict]] = {}
    for inst in st.get("instances", []):
        if inst.get("state") in (None, "stopped"):
            continue
        idx = [str(i) for i in (inst.get("gpu_indices") or [])] or sorted(gpu_colors, key=int)
        for i in idx:
            on.setdefault(i, []).append(inst)
    rows = []
    for g in gpus:
        i = str(g["index"])
        insts = on.get(i, [])
        states = [x["state"] for x in insts]
        colour = gpu_colors.get(i)
        if "failed" in states:
            light, lit, word = PALETTES["unsloth"]["bad"], False, "failed"
        elif "starting" in states:
            base = _hex(colour or FALLBACK_LIT)
            light, lit, word = "#{:02X}{:02X}{:02X}".format(*dim(base)), False, "loading"
        elif insts:
            light, lit, word = colour or FALLBACK_LIT, True, "ready"
        else:
            light, lit = IDLE, False
            word = "free" if colour else "not used by unsloth-mcp"
        models = []
        for x in insts:
            o = x.get("load_options") or {}
            name = (x.get("served_models") or [None])[0] or (o.get("model") or "").split("\\")[-1]
            models.append(f"{x['instance']}: {name.split('/')[-1]} · {_ctx(o.get('context_length'))}")
        rows.append({"index": g["index"], "name": _short(g["name"]), "colour": colour,
                     "light": light, "lit": lit, "state": word, "models": models,
                     "used_gb": g.get("used_mib", 0) / 1024, "total_gb": g.get("total_mib", 0) / 1024,
                     "reserved": colour is None})
    return rows


def _mix(a: str, b: str, t: float) -> str:
    """Blend colour a toward b by t (0..1); Tk has no alpha, so the glow is drawn blended."""
    ra, rb = _hex(a), _hex(b)
    return "#{:02X}{:02X}{:02X}".format(*(round(x + (y - x) * t) for x, y in zip(ra, rb, strict=True)))


class Popup:  # pragma: no cover - needs a display
    def __init__(self, base: str, style: str, poll_ms: int = 2000, config: str | None = None):
        import tkinter as tk

        self.tk = tk
        self.base, self.config = base.rstrip("/"), config
        self.p = styles.palette(style) or PALETTES["unsloth" if style.startswith("unsloth") else "smolagent"]
        self.poll_ms = poll_ms
        self.root = root = tk.Tk()
        root.title("unsloth-mcp")
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.configure(bg=self.p["line"])
        self.frame = tk.Frame(root, bg=self.p["bg"], padx=14, pady=12)
        self.frame.pack(padx=1, pady=1, fill="both", expand=True)
        root.bind("<Escape>", lambda _e: root.destroy())
        root.bind("<FocusOut>", lambda _e: root.after(150, self._close_if_unfocused))
        self.state: dict[str, Any] | None = None
        self.gpu_colors: dict[str, str] = {}
        self._halos: list = []
        self._fetch()
        self._draw()
        root.after(50, self._place)
        root.after(self.poll_ms, self._tick)
        root.after(400, self._pulse)

    def _font(self, size: int, bold: bool = False):
        return (self.p["font"], size, "bold" if bold else "normal")

    def _close_if_unfocused(self) -> None:
        if self.root.focus_get() is None:
            self.root.destroy()

    def _place(self) -> None:
        r = self.root
        r.update_idletasks()
        w, h = r.winfo_reqwidth(), r.winfo_reqheight()
        r.geometry(f"+{r.winfo_screenwidth() - w - 12}+{r.winfo_screenheight() - h - 60}")
        r.focus_force()

    def _fetch(self) -> None:
        try:
            resp = httpx.get(f"{self.base}/api/state", timeout=5)
            self.state = resp.json() if resp.status_code == 200 else None
        except (httpx.HTTPError, ValueError):
            self.state = None
        self.gpu_colors = (self.state or {}).get("gpu_colors", {})

    def _tick(self) -> None:
        def work():
            self._fetch()
            self.root.after(0, self._redraw)
        threading.Thread(target=work, daemon=True).start()
        self.root.after(self.poll_ms, self._tick)

    def _redraw(self) -> None:
        self._draw()
        self._place()

    def _light(self, parent, colour: str, lit: bool, reserved: bool):
        """A 22 px light; a lit one has a halo of rings fading into the card, which pulses."""
        c = self.tk.Canvas(parent, width=44, height=44, bg=self.p["card"], highlightthickness=0)
        if lit:
            rings = []
            for n, t in enumerate((0.88, 0.76, 0.62, 0.45)):  # outermost (faintest) first
                r = 21 - n * 2.5
                rings.append((c.create_oval(22 - r, 22 - r, 22 + r, 22 + r, outline=""), t))
            self._halos.append((c, colour, rings))
            self._paint_halo(c, colour, rings, 1.0)
        if reserved:
            c.create_oval(14, 14, 30, 30, outline=self.p["mute"], width=2)
        else:
            c.create_oval(11, 11, 33, 33, fill=colour, outline="")
        return c

    def _paint_halo(self, c, colour: str, rings, strength: float) -> None:
        for item, t in rings:
            c.itemconfigure(item, fill=_mix(colour, self.p["card"], 1 - (1 - t) * strength))

    def _pulse(self, frame: int = 0) -> None:
        on = (self.state or {}).get("pulse", True)
        strength = (1.0, 0.9, 0.75, 0.62, 0.75, 0.9)[frame % 6] if on else 1.0
        for c, colour, rings in list(self._halos):
            try:
                self._paint_halo(c, colour, rings, strength)
            except self.tk.TclError:  # redrawn since
                pass
        self.root.after(400, self._pulse, frame + 1)

    def _draw(self) -> None:
        tk, p = self.tk, self.p
        for w in self.frame.winfo_children():
            w.destroy()
        self._halos = []
        head = tk.Frame(self.frame, bg=p["bg"])
        head.pack(fill="x")
        tk.Label(head, text="unsloth-mcp", font=self._font(13, True), bg=p["bg"],
                 fg=p["fg"]).pack(side="left")
        up = self.state is not None
        tk.Label(head, text="server running" if up else "server not answering", font=self._font(10),
                 bg=p["bg"], fg=p["mute"] if up else p["bad"]).pack(side="right")
        for row in gpu_rows(self.state, self.gpu_colors) if up else []:
            card = tk.Frame(self.frame, bg=p["card"], padx=10, pady=8,
                            highlightbackground=p["line"], highlightthickness=1)
            card.pack(fill="x", pady=(8, 0))
            top = tk.Frame(card, bg=p["card"])
            top.pack(fill="x")
            self._light(top, row["light"], row["lit"], row["reserved"]).pack(side="left")
            tk.Label(top, text=f"GPU {row['index']} · {row['name']}", font=self._font(11, True),
                     bg=p["card"], fg=p["mute"] if row["reserved"] else p["fg"]).pack(side="left", padx=6)
            word_fg = {"failed": p["bad"], "free": p["mute"]}.get(
                row["state"], row["colour"] or (p["mute"] if row["reserved"] else FALLBACK_LIT))
            tk.Label(top, text=row["state"], font=self._font(10), bg=p["card"],
                     fg=word_fg).pack(side="right")
            for m in row["models"]:
                tk.Label(card, text=m, font=self._font(10), bg=p["card"], fg=p["fg"],
                         anchor="w").pack(fill="x", padx=(50, 0))
            if row["total_gb"]:
                bar = tk.Canvas(card, width=300, height=6, bg=p["line"], highlightthickness=0)
                bar.pack(fill="x", padx=(50, 0), pady=(6, 0))
                frac = min(1.0, row["used_gb"] / row["total_gb"])
                fill = p["bad"] if frac > 0.98 else (row["colour"] or p["mute"])
                bar.create_rectangle(0, 0, int(300 * frac), 6, fill=fill, outline="")
                tk.Label(card, text=f"{row['used_gb']:.1f} / {row['total_gb']:.1f} GB VRAM",
                         font=self._font(9), bg=p["card"], fg=p["mute"],
                         anchor="w").pack(fill="x", padx=(50, 0))
        if up:  # the panel's Memory card: free VRAM on the chosen GPUs, and system RAM
            st = self.state.get("status", {})
            facts = tk.Frame(self.frame, bg=p["bg"])
            facts.pack(fill="x", pady=(8, 0))
            tk.Label(facts, text=f"{st.get('free_vram_gb', '?')} GB VRAM free on the chosen GPUs",
                     font=self._font(9, True), bg=p["bg"], fg=p["acc"]).pack(side="left")
            tk.Label(facts, text=f"{st.get('free_ram_gb', '?')} GB RAM free", font=self._font(9, True),
                     bg=p["bg"], fg=p["fg"]).pack(side="right")
        btns = tk.Frame(self.frame, bg=p["bg"])
        btns.pack(fill="x", pady=(12, 0))
        self._button(btns, "Load model", self._load, primary=True).pack(side="left")
        self._button(btns, "Unload all", self._unload).pack(side="left", padx=6)
        self._button(btns, "Control panel", self._panel).pack(side="right")

    def _button(self, parent, text: str, cmd, primary: bool = False):
        p = self.p
        return self.tk.Button(parent, text=text, command=cmd, font=self._font(10, True),
                              bg=p["acc"] if primary else p["card"],
                              fg=p["on_acc"] if primary else p["fg"],
                              activebackground=p["line"], relief="flat", padx=10, pady=4, bd=0,
                              highlightthickness=0, cursor="hand2")

    def _post(self, path: str, body: dict) -> None:
        def work():
            try:
                httpx.post(f"{self.base}{path}", json=body, timeout=120)
            except httpx.HTTPError:
                pass
        threading.Thread(target=work, daemon=True).start()

    def _load(self) -> None:
        self._post("/api/load", {"wait_seconds": 0})

    def _unload(self) -> None:
        self._post("/api/unload", {})

    def _panel(self) -> None:
        open_panel(self.base, self.config)
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - needs a display
    ap = argparse.ArgumentParser(prog="unsloth-mcp-popup")
    ap.add_argument("--base", default="http://127.0.0.1:8765")
    ap.add_argument("--style", default="smolagent")
    ap.add_argument("--config")
    args = ap.parse_args(argv)
    Popup(args.base, args.style, config=args.config).run()
    return 0


__all__ = ["DIM", "PALETTES", "gpu_rows", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
