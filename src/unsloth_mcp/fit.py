"""Will this model fit on these cards? Grades and card picks for any PC's GPUs.

The memory rule is Unsloth Studio's, so the panel and Studio agree on a model
(studio/frontend/src/lib/gguf-fit.ts and llama_cpp.py `_select_gpus`):

- a GGUF needs its file size + 15% for runtime activations + 1 GiB for a typical context;
- each card keeps 3% of its memory back (Studio's 0.97 VRAM budget);
- a model that is over that budget but under the cards' free memory is "tight";
- one that only fits with part of it in system RAM is "partial" (llama.cpp's --fit offloads it).

Two additions of ours, for splits across cards: each card beyond the first costs
SPLIT_OVERHEAD_GIB for its own copy of the compute buffers, and a card on a narrow
PCIe link (x4 or less, like a 4070 in an x1 slot) is "slow": it is never picked
automatically alongside faster cards, only on its own or when the user ticks it.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

GIB = 1024 ** 3
ACTIVATIONS_RATIO = 0.15      # Unsloth: runtime activations as a share of the weights
CONTEXT_OVERHEAD_GIB = 1.0    # Unsloth: flat KV/context allowance at a typical window
BUDGET_FRACTION = 0.97        # Unsloth: share of each card a load may use
SPLIT_OVERHEAD_GIB = 0.5      # ours: compute buffers repeated on each extra card
SLOW_LINK_WIDTH = 4           # x4 or narrower counts as a slow slot

GRADES = ("fits", "tight", "partial", "oom")


def required_gib(size_bytes: int, context_gib: float = CONTEXT_OVERHEAD_GIB, cards: int = 1) -> float:
    """Memory a GGUF of `size_bytes` needs, in GiB, spread over `cards` cards."""
    return (size_bytes / GIB) * (1 + ACTIVATIONS_RATIO) + context_gib + SPLIT_OVERHEAD_GIB * max(0, cards - 1)


def is_slow(gpu: dict) -> bool:
    width = gpu.get("link_width")
    return isinstance(width, int) and 0 < width <= SLOW_LINK_WIDTH


def free_gib(gpu: dict) -> float:
    return max(0, gpu["total_mib"] - gpu["used_mib"]) / 1024


def budget_gib(gpu: dict) -> float:
    """What a load may use on this card: its free memory less 3% of the card."""
    return max(0.0, free_gib(gpu) - (1 - BUDGET_FRACTION) * gpu["total_mib"] / 1024)


@dataclass
class Grade:
    grade: str          # fits | tight | partial | oom
    need_gib: float
    budget_gib: float
    free_gib: float
    note: str

    def as_dict(self) -> dict:
        return {"grade": self.grade, "need_gb": round(self.need_gib, 1),
                "budget_gb": round(self.budget_gib, 1), "free_gb": round(self.free_gib, 1),
                "note": self.note}


def grade(size_bytes: int, cards: list[dict], ram_free_gib: float = 0.0,
          context_gib: float = CONTEXT_OVERHEAD_GIB) -> Grade:
    """How a model of `size_bytes` fits on exactly these cards."""
    if not cards:
        need = required_gib(size_bytes, context_gib)
        ok = need <= ram_free_gib
        return Grade("partial" if ok else "oom", need, 0.0, 0.0,
                     "No GPU picked: it would run from system RAM (slow)." if ok
                     else "No GPU picked, and it is larger than the free RAM.")
    need = required_gib(size_bytes, context_gib, len(cards))
    budget = sum(budget_gib(g) for g in cards)
    free = sum(free_gib(g) for g in cards)
    if need <= budget:
        g, note = "fits", "Fits in GPU memory with room to spare."
    elif need <= free:
        g, note = "tight", "Fits, but with very little GPU memory left; shorten the context if it fails."
    elif need <= budget + ram_free_gib:
        g, note = "partial", f"About {need - budget:.1f} GB would spill into system RAM, which is much slower."
    else:
        g, note = "oom", "Too big for these cards and the free RAM."
    if len(cards) > 1 and any(is_slow(c) for c in cards) and not all(is_slow(c) for c in cards):
        note += " One card is on a slow PCIe link, which slows the whole split."
    return Grade(g, need, budget, free, note)


def pick_cards(size_bytes: int, gpus: list[dict], ram_free_gib: float = 0.0,
               context_gib: float = CONTEXT_OVERHEAD_GIB) -> dict:
    """The cards a model should go on: the fewest fast cards that hold it, like Unsloth Studio.

    Fast cards are tried first, the roomiest first. A slow card is used only on its own, when
    the model fits it and no fast card is free enough. Returns the pick, its grade, and why.
    """
    fast = sorted((g for g in gpus if not is_slow(g)), key=budget_gib, reverse=True)
    slow = sorted((g for g in gpus if is_slow(g)), key=budget_gib, reverse=True)
    for n in range(1, len(fast) + 1):
        cards = fast[:n]
        g = grade(size_bytes, cards, ram_free_gib, context_gib)
        if g.grade == "fits":
            return _pick(cards, g, f"Fits on {_names(cards)}.")
    for card in slow:
        g = grade(size_bytes, [card], ram_free_gib, context_gib)
        if g.grade == "fits":
            return _pick([card], g, f"Fits on {_names([card])} on its own (slow slot: loading takes longer).")
    if fast:  # nothing fits outright: the best the fast cards can do (tight or partial)
        g = grade(size_bytes, fast, ram_free_gib, context_gib)
        return _pick(fast, g, f"Best option is {_names(fast)}: {g.note}")
    return _pick([], grade(size_bytes, [], ram_free_gib, context_gib), "No GPUs found.")


def _pick(cards: list[dict], g: Grade, why: str) -> dict:
    return {"gpus": [c["index"] for c in cards], **g.as_dict(), "why": why}


def _names(cards: list[dict]) -> str:
    return " + ".join(f"GPU {c['index']} ({short_name(c['name'])})" for c in cards)


def short_name(name: str) -> str:
    for prefix in ("NVIDIA GeForce ", "NVIDIA "):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def combos(gpus: list[dict]) -> list[list[dict]]:
    """Every set of cards a user could tick, single cards first."""
    return [list(c) for n in range(1, len(gpus) + 1) for c in combinations(gpus, n)]


def grade_models(models: list[dict], cards: list[dict], ram_free_gib: float = 0.0) -> list[dict]:
    """Each local model graded for these cards, best fits first, then by size (largest first)."""
    out = []
    for m in models:
        if m.get("helper"):
            continue
        size = int(float(m.get("size_gb") or 0) * 1e9)
        out.append({"name": m["name"], "path": m["path"], "size_gb": m.get("size_gb"),
                    **grade(size, cards, ram_free_gib).as_dict()})
    order = {g: n for n, g in enumerate(GRADES)}
    return sorted(out, key=lambda r: (order[r["grade"]], -(r["size_gb"] or 0)))
