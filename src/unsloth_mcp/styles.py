"""Design systems for the control panel.

A design system is a folder:

  tokens.json   colours (light and dark), fonts, radii and shadows, in the layout used by
                Warwick's design system repositories
  panel.json    optional: id, name, blurb, layout, tabs, scene, and which token fills which
                panel role
  panel.css     optional: extra rules for this panel (gauges, backgrounds, buttons)
  fonts/        the font files named in tokens.json

The built-in ones are folders in designs/. `pack` turns a folder into one JSON file with its
fonts inside; `add` puts that file in ~/.unsloth-mcp/styles, where the panel finds it. See
docs/design-systems.md.
"""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any

FORMAT = "unsloth-panel-style"
VERSION = 1
BUILTIN = Path(__file__).with_name("designs")
BUILTIN_ORDER = ["faceplate", "observatory", "thermal", "cloud-forest", "blueprint"]
MAX_BYTES = 4_000_000
MODES = ("light", "dark")
# The 3D scenes in static/scenes.js. A style names one; it cannot bring its own code.
SCENES = ("spectrum", "armillary", "heat", "canopy", "graphics-card")

# Styles written directly in static/panel.css.
CLASSIC = [
    {"id": "smolagent", "name": "SmolAgent", "blurb": "Graphite and marker orange. The default.",
     "modes": list(MODES)},
    {"id": "unsloth", "name": "Unsloth", "blurb": "Unsloth Studio's greys and green.",
     "modes": list(MODES)},
    {"id": "revline-garage", "name": "Revline Garage", "blurb": "Flat dark with sky-blue gauges.",
     "modes": ["dark"]},
    {"id": "revline-telemetry", "name": "Revline Telemetry", "blurb": "Race-console black and LED green.",
     "modes": ["dark"]},
    {"id": "revline-studio-day", "name": "Revline Studio Day", "blurb": "Neutral greys on white.",
     "modes": ["light"]},
    {"id": "revline-studio-night", "name": "Revline Studio Night", "blurb": "Neutral greys on charcoal.",
     "modes": ["dark"]},
]

# Panel role -> token names that fill it, first match wins ("color-" prefixes are ignored).
# panel.json's "map" overrides this per design system.
ROLES: dict[str, list[str]] = {
    "bg": ["bg", "background", "well", "dusk", "ground", "canvas", "page", "chrome", "paper"],
    "panel": ["lift", "card", "mica", "surface", "elevated", "panel", "pane", "paper"],
    "panel2": ["panel2", "mica-2", "secondary", "surface-2", "panel-2"],
    "line": ["line", "border", "hairline-strong", "hairline", "divider"],
    "ink": ["ink", "foreground", "text", "fg"],
    "mute": ["mute", "muted-foreground", "fg-secondary", "ink-2", "text-muted", "muted"],
    "acc": ["acc", "brand", "primary", "accent"],
    "on-acc": ["on-acc", "on-strong", "on-brand", "on-primary", "primary-foreground", "fg-on-primary", "accent-fg"],
    "acc-ink": ["acc-ink", "primary-ink", "link"],
    "ok": ["ok", "success", "verified", "good"],
    "warn": ["warn", "amber-text", "warning", "memory-warn", "amber"],
    "bad": ["bad", "critical", "destructive", "danger", "error"],
}
REQUIRED = ("bg", "panel", "ink", "acc")
RADII = {"r": ["r", "radius-lg", "r-card", "radius-md", "lg", "radius"],
         "r-sm": ["r-sm", "radius-sm", "r-well", "sm"]}
SHADOWS = ["shadow", "sh-card", "shadow-card", "card", "shadow-border"]
FAMILIES = {"font": ["ui", "sans", "body", "text"], "head": ["head", "heading", "display"],
            "mono": ["mono", "code"]}

_ID = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
_HEX = re.compile(r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
_UNSAFE = re.compile(r"[;{}<>\\@]|/\*|url\(|image-set\(|expression\(", re.I)
_FONT_MAGIC = {b"wOF2": ("woff2", "font/woff2"), b"\0\1\0\0": ("truetype", "font/ttf"),
               b"OTTO": ("opentype", "font/otf")}


class StyleError(ValueError):
    pass


def user_dir() -> Path:
    return Path.home() / ".unsloth-mcp" / "styles"


# ---- reading a design system ----------------------------------------------------------

def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _value(v: Any, what: str) -> str:
    """One CSS value from a design system, refused if it could end the declaration."""
    s = f"{v:g}px" if isinstance(v, (int, float)) and not isinstance(v, bool) else v
    if not isinstance(s, str) or not s.strip() or len(s) > 600 or _UNSAFE.search(s):
        raise StyleError(f"{what} is not a plain CSS value: {str(v)[:60]!r}")
    return s.strip()


def _rgb(colour: str) -> tuple[float, float, float] | None:
    if not _HEX.match(colour):
        return None
    h = colour[1:]
    h = "".join(c * 2 for c in h) if len(h) == 3 else h
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))  # type: ignore[return-value]


def _luminance(colour: str) -> float | None:
    rgb = _rgb(colour)
    if rgb is None:
        return None
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float | None:
    """WCAG contrast of two hex colours, or None when either is not hex."""
    la, lb = _luminance(a), _luminance(b)
    if la is None or lb is None:
        return None
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def _tokens(group: Any) -> dict[str, Any]:
    """{name: value} from either layout: {"tokens": [{name, value}]} or plain {name: value}."""
    if not isinstance(group, dict):
        return {}
    if "tokens" not in group:
        return {str(k).removeprefix("color-"): v for k, v in group.items()
                if isinstance(v, (str, int, float)) or isinstance(v, dict) and set(v) & set(MODES)}
    items = group["tokens"] if isinstance(group["tokens"], list) else []
    return {str(t["name"]).removeprefix("color-"): t["value"]
            for t in items if isinstance(t, dict) and "name" in t and "value" in t}


def _themes(tokens: dict[str, Any], declared: Any) -> dict[str, str]:
    """{"light": theme id, "dark": theme id} for the themes this design system has."""
    ids = [str(t.get("id")) for t in declared or [] if isinstance(t, dict)]
    if not ids:
        ids = list(dict.fromkeys(k for v in tokens.values() if isinstance(v, dict) for k in v))
    found = {m: next((i for i in ids if m in i.lower()), None) for m in MODES}
    if any(found.values()):
        return {m: i for m, i in found.items() if i}
    only = ids[0] if ids else ""
    bg = next((_pick(tokens[n], only) for n in ROLES["bg"] if n in tokens), None)
    lum = _luminance(bg) if isinstance(bg, str) else None
    return {"light" if lum is not None and lum > 0.4 else "dark": only}


def _pick(value: Any, theme: str) -> Any:
    if isinstance(value, dict):
        return value.get(theme, next(iter(value.values()), None))
    return value


def _first(tokens: dict[str, Any], names: list[str]) -> Any:
    return next((tokens[n] for n in names if n in tokens), None)


def _mode_vars(data: dict[str, Any], theme: str, mapping: dict[str, str]) -> dict[str, str]:
    colours = _tokens(data.get("color"))
    out: dict[str, str] = {}
    for role, names in ROLES.items():
        wanted = mapping.get(role)
        if wanted and wanted.removeprefix("color-") not in colours:
            raise StyleError(f"panel.json maps {role} to {wanted!r}, which is not a colour in tokens.json")
        raw = _pick(_first(colours, [wanted.removeprefix("color-")] if wanted else names), theme)
        if raw is not None:
            out[role] = _value(raw, f"Colour {role}")
    missing = [r for r in REQUIRED if r not in out]
    if missing:
        raise StyleError("tokens.json has no colour for: " + ", ".join(missing) +
                         ". Name them in panel.json, e.g. {\"map\": {\"bg\": \"my-background\"}}.")
    given = contrast(out["on-acc"], out["acc"]) if "on-acc" in out else None
    if "on-acc" not in out or (given is not None and given < 3):  # missing, or unreadable on the button
        dark, light = contrast("#101112", out["acc"]), contrast("#ffffff", out["acc"])
        out["on-acc"] = "#101112" if dark and light and dark > light else "#ffffff"
    shadow = _pick(_first(_tokens(data.get("shadow")), SHADOWS), theme)
    out["shadow"] = _value(shadow, "Shadow") if shadow and "var(" not in str(shadow) else "none"
    return out


def _fonts(data: dict[str, Any], root: Path | None) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for f in (data.get("type") or {}).get("fonts") or []:
        family = _value(f.get("family"), "Font family").replace('"', "")
        entry = {"family": family, "weight": _value(str(f.get("weight", "400")), "Font weight")}
        if f.get("unicodeRange"):
            entry["unicodeRange"] = _value(f["unicodeRange"], "Font range")
        name = str(f.get("file") or "")
        path = None
        if root is not None and name:
            for p in (root / "fonts" / name, root / name):
                # stay inside the design system's folder
                if root.resolve() in p.resolve().parents and p.is_file():
                    path = p
                    break
        if path is None:
            continue  # compile_tokens says which fonts are missing
        entry["data"] = base64.b64encode(path.read_bytes()).decode("ascii")
        out.append(entry)
    return out


def compile_tokens(data: dict[str, Any], *, panel: dict[str, Any] | None = None, css: str = "",
                   root: Path | None = None, name: str | None = None) -> dict[str, Any]:
    """One self-contained style from a design system's tokens (and its folder, for the fonts)."""
    panel = panel or {}
    if not isinstance(data.get("color"), dict):
        raise StyleError("This is not a design system: tokens.json needs a \"color\" section.")
    title = str(panel.get("name") or data.get("name") or name or "").strip()
    sid = str(panel.get("id") or _slug(title))
    colours = _tokens(data["color"])
    notes: list[str] = []
    mapping = {str(k): str(v) for k, v in (panel.get("map") or {}).items()}
    themes = _themes(colours, data["color"].get("themes"))
    modes = {m: _mode_vars(data, themes[m], mapping) for m in MODES if m in themes}

    radii = _tokens(data.get("radius"))
    shape = {role: _value(_first(radii, names), "Radius")
             for role, names in RADII.items() if _first(radii, names) is not None}
    families = (data.get("type") or {}).get("families") or data.get("font") or {}
    for role, names in FAMILIES.items():
        value = _first(families, names)
        if value is not None:
            shape[role] = _value(value, "Font family")
    fonts = _fonts(data, root)
    packed = {f["family"] for f in fonts}
    for role in FAMILIES:
        first = shape.get(role, "system-ui").split(",")[0].strip("\"' ")
        if first not in packed and not first.startswith(("system-ui", "ui-")):
            notes.append(f"The {first} font is not included, so it only shows if this PC has it.")
    for mode, v in modes.items():
        for fg in ("ink", "mute"):
            ratio = contrast(v[fg], v["panel"]) if fg in v else None
            if ratio is not None and ratio < 4.5:
                notes.append(f"{'Text' if fg == 'ink' else 'Quiet text'} on cards is hard to read in "
                             f"{mode} ({ratio:.1f}:1; 4.5:1 is the usual minimum).")
    return check({
        "format": FORMAT, "version": VERSION, "id": sid, "name": title,
        "blurb": str(panel.get("blurb") or data.get("description") or ""),
        "layout": panel.get("layout", "columns"), "tabs": panel.get("tabs", False),
        "scene": panel.get("scene", ""), "modes": modes, "shape": shape,
        "fonts": fonts, "css": css, "notes": list(dict.fromkeys(notes)),
    })


def check(style: Any) -> dict[str, Any]:
    """Refuse a compiled style the panel could not show safely; returns a clean copy."""
    if not isinstance(style, dict) or style.get("format") != FORMAT:
        raise StyleError("This is not a panel style file.")
    if style.get("version") != VERSION:
        raise StyleError(f"This style file is version {style.get('version')}; this panel reads version {VERSION}.")
    sid, title = style.get("id"), style.get("name")
    if not isinstance(title, str) or not title.strip() or len(title) > 60:
        raise StyleError("The design system needs a name (up to 60 characters).")
    if not isinstance(sid, str) or not _ID.match(sid) or len(sid) > 60 or sid.endswith(("-light", "-dark")):
        raise StyleError(f"The style id {sid!r} must be lowercase words joined by hyphens, and not end "
                         "in -light or -dark.")
    modes = style.get("modes")
    if not isinstance(modes, dict) or not modes or set(modes) - set(MODES):
        raise StyleError("The style needs light colours, dark colours or both.")
    clean_modes = {}
    for mode in (m for m in MODES if m in modes):
        v = modes[mode]
        if not isinstance(v, dict) or any(r not in v for r in REQUIRED):
            raise StyleError(f"The {mode} colours need: {', '.join(REQUIRED)}.")
        clean_modes[mode] = {k: _value(x, f"{mode} {k}") for k, x in v.items() if k in ROLES or k == "shadow"}
    shape = {k: _value(x, k) for k, x in (style.get("shape") or {}).items() if k in {*RADII, *FAMILIES}}
    fonts = []
    for f in style.get("fonts") or []:
        try:
            raw = base64.b64decode(f["data"], validate=True)
        except (KeyError, TypeError, ValueError):
            raise StyleError("A font in the style file is damaged.") from None
        if raw[:4] not in _FONT_MAGIC:
            raise StyleError(f"The font {f.get('family')!r} is not WOFF2, TTF or OTF.")
        fonts.append({k: f["data"] if k == "data" else _value(f[k], f"Font {k}").replace('"', "")
                      for k in ("family", "weight", "unicodeRange", "data") if k in f})
        if "family" not in fonts[-1]:
            raise StyleError("A font in the style file has no family name.")
    css = style.get("css") or ""
    if not isinstance(css, str):
        raise StyleError("The style's css must be text.")
    scene = style.get("scene") or ""
    if scene not in ("", *SCENES):
        raise StyleError(f"There is no scene called {scene!r}. The panel has: {', '.join(SCENES)}.")
    return {"format": FORMAT, "version": VERSION, "id": sid, "name": title.strip(),
            "blurb": str(style.get("blurb") or "")[:200],
            "layout": "bridge" if style.get("layout") == "bridge" else "columns",
            "tabs": style.get("tabs") is True, "scene": scene,
            "modes": clean_modes, "shape": shape, "fonts": fonts, "css": css,
            "notes": [str(n) for n in style.get("notes") or []]}


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise StyleError(f"Could not read {path}: {exc}") from None


def _find_tokens(folder: Path) -> Path:
    if (folder / "tokens.json").is_file():
        return folder / "tokens.json"
    # e.g. packages/helix-css/tokens.json
    found = sorted(folder.glob("*/tokens.json")) or sorted(folder.glob("*/*/tokens.json"))
    if not found:
        raise StyleError(f"No tokens.json in {folder}.")
    return found[0]


def pack(source: str | Path) -> dict[str, Any]:
    """Compile a design system folder, a tokens.json, or read an already compiled file."""
    src = Path(source).expanduser()
    if src.is_dir():
        tokens = _find_tokens(src)
        panel = _json(src / "panel.json") if (src / "panel.json").is_file() else {}
        css = (src / "panel.css").read_text(encoding="utf-8") if (src / "panel.css").is_file() else ""
        name = src.resolve().name.replace("-", " ").strip()
        # a repository named "Atomic-design-system" is "Atomic" in the list
        name = re.sub(r"\s*design system$", "", name, flags=re.I) or name
        name = name[:1].upper() + name[1:]
        return compile_tokens(_json(tokens), panel=panel, css=css, root=tokens.parent, name=name)
    if not src.is_file():
        raise StyleError(f"{src} does not exist.")
    data = _json(src)
    if isinstance(data, dict) and data.get("format") == FORMAT:
        return check(data)
    if src.name == "tokens.json":
        return pack(src.parent)
    return from_upload(data, src.stem)


def from_upload(data: Any, filename: str = "") -> dict[str, Any]:
    """A style from JSON picked in the panel: a compiled file, or a bare tokens.json."""
    if not isinstance(data, dict):
        raise StyleError("The file must hold a JSON object.")
    if data.get("format") == FORMAT:
        return check(data)
    stem = Path(filename).stem
    name = None if stem.lower() in {"", "tokens"} else stem.replace("-", " ")
    return compile_tokens(data, name=name or "My design system")


# ---- the installed styles -------------------------------------------------------------

class Library:
    """Every style the panel can show: the classic ones, the built-in folders, the user's files."""

    def __init__(self) -> None:
        self._builtin = {i: pack(BUILTIN / i) for i in BUILTIN_ORDER}
        self._user: dict[str, tuple[int, dict[str, Any]]] = {}

    def _load_user(self) -> dict[str, dict[str, Any]]:
        fresh: dict[str, tuple[int, dict[str, Any]]] = {}
        for p in sorted(user_dir().glob("*.json")):
            try:
                stamp = p.stat().st_mtime_ns
                old = self._user.get(p.stem)
                style = old[1] if old and old[0] == stamp else check(_json(p))
            except (OSError, StyleError):
                continue  # a broken file must not take the panel down
            if style["id"] == p.stem and not self.reserved(p.stem):
                fresh[p.stem] = (stamp, style)
        self._user = fresh
        return {k: v[1] for k, v in fresh.items()}

    def reserved(self, sid: str) -> bool:
        # panel.css matches ids that start with these, so an added style can't use them
        return sid in self._builtin or sid.startswith(("smolagent", "unsloth", "revline"))

    def get(self, sid: str) -> dict[str, Any] | None:
        return self._builtin.get(sid) or self._load_user().get(sid)

    def valid(self, style_id: str) -> bool:
        """Is this a style, or a style's -light / -dark version?"""
        for item in self.listing():
            if style_id == item["id"] or (len(item["modes"]) > 1 and
                                          style_id in {f"{item['id']}-{m}" for m in MODES}):
                return True
        return False

    def listing(self) -> list[dict[str, Any]]:
        def entry(s: dict[str, Any], group: str) -> dict[str, Any]:
            return {"id": s["id"], "name": s["name"], "blurb": s["blurb"], "group": group,
                    "modes": list(s["modes"]), "vars": {m: variables(s, m) for m in s["modes"]}}
        return ([{**c, "group": "classic"} for c in CLASSIC] +
                [entry(s, "preset") for s in self._builtin.values()] +
                [entry(s, "yours") for s in self._load_user().values()])

    def add(self, style: dict[str, Any]) -> Path:
        style = check(style)
        if self.reserved(style["id"]):
            raise StyleError(f"{style['id']!r} is the id of an included style. Give yours another name.")
        text = json.dumps(style, ensure_ascii=False)
        if len(text) > MAX_BYTES:
            raise StyleError(f"The style is {len(text) / 1e6:.1f} MB; the limit is {MAX_BYTES / 1e6:.0f} MB. "
                             "Remove fonts it does not need.")
        folder = user_dir()
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{style['id']}.json"
        path.write_text(text, encoding="utf-8")
        return path

    def remove(self, sid: str) -> None:
        if sid not in self._load_user():
            raise StyleError(f"{sid!r} is not a style you added.")
        (user_dir() / f"{sid}.json").unlink()


# ---- CSS ------------------------------------------------------------------------------

def variables(style: dict[str, Any], mode: str) -> dict[str, str]:
    """Every custom property panel.css needs, for one mode."""
    v, shape = style["modes"][mode], style["shape"]
    panel = v["panel"]

    def wash(colour: str, part: int) -> str:
        return f"color-mix(in srgb,{colour} {part}%,{panel})"
    # a strong button colour is often too dark or pale for text, so links lean towards the text colour
    faint = (contrast(v["acc"], panel) or 9) < 4.5
    link = v.get("acc-ink", f"color-mix(in srgb,{v['acc']} 50%,{v['ink']})" if faint else v["acc"])
    ok, warn, bad = v.get("ok", v["acc"]), v.get("warn", v["ink"]), v.get("bad", v["ink"])
    font = shape.get("font", 'system-ui,"Segoe UI",sans-serif')
    return {
        "bg": v["bg"], "panel": panel, "panel2": v.get("panel2", wash(v["ink"], 7)),
        "line": v.get("line", wash(v["ink"], 16)), "ink": v["ink"],
        "mute": v.get("mute", wash(v["ink"], 70)), "acc": v["acc"], "acc-ink": link,
        "on-acc": v["on-acc"] if "on-acc" in v else "#ffffff",
        "pri-bg": v["acc"], "pri-ink": v.get("on-acc", "#ffffff"), "fill": v["acc"], "sel": v["acc"],
        "sel-bg": wash(v["acc"], 14), "ok": ok, "ok-bg": wash(ok, 16), "warn": warn,
        "warn-bg": wash(warn, 16), "bad": bad, "bad-bg": wash(bad, 16),
        "shadow": v.get("shadow", "none"), "r": shape.get("r", "12px"), "r-sm": shape.get("r-sm", "8px"),
        "bw": "1px", "font": font, "head": shape.get("head", font),
        "mono": shape.get("mono", "ui-monospace,Consolas,monospace"),
        "lbl-tt": "none", "lbl-ls": "0", "lbl-fw": "600", "lbl-ff": "var(--font)", "lbl-size": "13px",
        "bg-image": "none",
    }


def font_file(style: dict[str, Any], index: int) -> tuple[bytes, str] | None:
    if not 0 <= index < len(style["fonts"]):
        return None
    raw = base64.b64decode(style["fonts"][index]["data"])
    return raw, _FONT_MAGIC[raw[:4]][1]


def stylesheet(style: dict[str, Any]) -> str:
    """The style as CSS. The panel loads it after panel.css, one style at a time."""
    sid = style["id"]
    out = []
    for n, f in enumerate(style["fonts"]):
        kind = _FONT_MAGIC[base64.b64decode(f["data"][:8])[:4]][0]
        rng = f";unicode-range:{f['unicodeRange']}" if "unicodeRange" in f else ""
        out.append(f'@font-face{{font-family:"{f["family"]}";font-weight:{f.get("weight", "400")};'
                   f'font-display:swap;src:url({sid}/font/{n}) format("{kind}"){rng}}}')

    def block(selector: str, mode: str) -> str:
        decls = ";".join(f"--{k}:{x}" for k, x in variables(style, mode).items())
        extras = (";--tabs:on" if style["tabs"] else "") + (f";--scene:{style['scene']}" if style["scene"] else "")
        return f"{selector}{{color-scheme:{mode};--layout:{style['layout']}{extras};{decls}}}"
    modes = list(style["modes"])
    out.append(block(f"[data-style={sid}],[data-style={sid}-{modes[0]}]", modes[0]))
    if len(modes) == 2:
        out.append(block(f"[data-style={sid}-dark]", "dark"))
        out.append("@media(prefers-color-scheme:dark){" + block(f"[data-style={sid}]", "dark") + "}")
    out.append(".card{box-shadow:var(--shadow)}")
    out.append(style["css"])
    return "\n".join(out)


def palette(style_id: str) -> dict[str, str] | None:
    """Hex colours for the tray's popup window, dark if the style has it; None if not all hex."""
    base = re.sub(r"-(light|dark)$", "", style_id)
    try:
        style = pack(BUILTIN / base) if base in BUILTIN_ORDER else check(_json(user_dir() / f"{base}.json"))
    except StyleError:
        return None
    modes = style["modes"]
    mode = "light" if style_id.endswith("-light") and "light" in modes else "dark" if "dark" in modes else "light"
    v = variables(style, mode)
    out = {"bg": v["bg"], "card": v["panel"], "line": v["line"], "fg": v["ink"], "mute": v["mute"],
           "acc": v["acc"], "on_acc": v["on-acc"], "bad": v["bad"]}
    if any(not _HEX.match(c) or len(c) != 7 for c in out.values()):
        return None
    return {**out, "font": v["font"].split(",")[0].strip('"\' ')}
