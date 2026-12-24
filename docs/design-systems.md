# Design systems for the control panel

The panel can take its look from any design system that has a `tokens.json` in the layout used
by Atomic-design-system and Helix-Design-System. The five included presets are made the same way.

## Add one

From a clone of the design system, with its fonts:

```
unsloth-mcp add-style D:\GitHub\Atomic-design-system
```

Or in the panel: open the style drawer, press **Add a design system** and pick its
`tokens.json`. A browser can only read the one file you pick, so the fonts are left out unless
this PC has them. To keep them, pack the folder first and pick the packed file:

```
unsloth-mcp pack-style D:\GitHub\Atomic-design-system -o atomic.json
```

Added styles are saved in `~/.unsloth-mcp/styles`. The drawer has a **Remove** button for each.

## The packed file

One JSON file holds the colours, sizes, extra CSS and fonts (as base64). It is made for
convenience, not required: the folder stays the source, and packing again replaces it. A packed
file can be at most 4 MB.

## The folder

| File | Needed | Holds |
| --- | --- | --- |
| `tokens.json` | yes | `color.tokens` (one value, or `light` and `dark`), `type.fonts`, `type.families`, `radius`, `shadow` |
| `fonts/` | no | the WOFF2, TTF or OTF files that `tokens.json` names |
| `panel.json` | no | how this panel uses the tokens (below) |
| `panel.css` | no | extra rules for this panel: gauges, backgrounds, motion |

The panel looks for familiar token names: `bg`, `background` or `well` for the page; `card`,
`surface` or `lift` for cards; `ink`, `foreground` or `text` for text; `brand`, `primary` or
`accent` for the main button. When a name is not recognised, say which token to use:

```json
{
  "id": "my-system",
  "name": "My system",
  "blurb": "One line for the drawer.",
  "map": {"bg": "paper-2", "acc": "signal"},
  "layout": "bridge",
  "tabs": true,
  "scene": "heat"
}
```

- `layout`: `bridge` puts the GPU gauges full width at the top; `columns` is the original layout.
- `tabs`: `true` splits the cards into Run, Find models, Apps and speed, and System.
- `scene`: a 3D scene behind the gauges: `spectrum`, `armillary`, `heat`, `canopy` or
  `graphics-card`. A design system can name one of these but cannot bring its own code.
  Its `panel.css` places the picture (`#scene`).

## Motion in panel.css

- `.opening` is on each card of a tab that has just opened. `--i` is the card's turn, `--dir` is
  1 or -1 for the side it comes from, and `--from-x`/`--from-y` is the pressed tab as seen from
  the card.
- `.press` is a mark left where a button was pressed; `.press.big` is for the main button. Hide it
  with `.press{display:none}` and give `button:active` a look of its own for a quieter press.
- `--extra` is height the person or the monitor adds to the Memory card (it can be negative). Add it to
  the card's padding and the scene's height, as the built-in designs do.
- `.inst[data-state=starting]` is a model that is loading, and `.now-ready` one that just
  finished. For a loop, use `var(--clock)` as the delay so it stays smooth when the card redraws.
- `.meter` has `--pct` (0 to 100, animated) and `--gauge` (the GPU's own colour).
- Start motion rules with `[data-fx=full]` so the Effects setting and the system's reduced motion
  setting turn them off.

`panel.css` can restyle the whole panel, so only add files from people you trust. The page's
security policy stops a style from loading anything from another site or running scripts.

## What the scenes cost

Only styles with a scene load three.js. A scene draws at most 1.8 million pixels per frame, at up to
60 frames a second while you move or something changes and 30 otherwise. It stops when the
window is hidden, and after 90 seconds without input unless a model is loading. **Off** frees
its video memory at once.

## Rebuild static/vendor/three.js

It is three.js 0.188.0 (MIT) with only the parts `static/scenes.js` imports. To add a part, list
the names from that file's `T.` uses in an `entry.js` as `export {...} from "three"`, then run:

```
npm install three@0.188.0 esbuild
npx esbuild entry.js --bundle --minify --format=esm --outfile=three.js
```
