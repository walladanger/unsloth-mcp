"""fit.py: Unsloth Studio's memory rule, applied to any set of cards."""

from unsloth_mcp import fit

GB = 10 ** 9


def card(index, name, total_gib, used_gib=0.3, width=8):
    return {"index": index, "name": f"NVIDIA GeForce {name}", "total_mib": int(total_gib * 1024),
            "used_mib": int(used_gib * 1024), "link_width": width}


# Warwick's PC: two 3090s on x8, a 4070 on x1 that also drives the displays
A, B = card(0, "RTX 3090", 24), card(1, "RTX 3090", 24)
C = card(2, "RTX 4070", 12, used_gib=1.6, width=1)
PC = [A, B, C]


def test_required_matches_unsloth_rule():
    # 10 GiB file: 10 * 1.15 + 1 GiB context, nothing extra on one card
    assert fit.required_gib(10 * fit.GIB) == 12.5
    # each extra card in a split adds its own compute buffers
    assert fit.required_gib(10 * fit.GIB, cards=2) == 13.0


def test_slow_slot_detected_from_link_width():
    assert fit.is_slow(C) and not fit.is_slow(A)
    assert not fit.is_slow({"index": 0, "name": "x", "total_mib": 1, "used_mib": 0})  # unknown width


def test_grades():
    assert fit.grade(10 * GB, [A]).grade == "fits"
    assert fit.grade(21 * GB, [A]).grade == "tight"          # 23.5 GiB needed: over the 23.0 budget, under 23.7 free
    assert fit.grade(30 * GB, [A], ram_free_gib=30).grade == "partial"
    assert fit.grade(30 * GB, [A], ram_free_gib=0).grade == "oom"
    assert fit.grade(30 * GB, [A, B]).grade == "fits"
    # the 60 GB Q8_0 does not fit on the two 3090s alone: it needs RAM
    q8 = fit.grade(int(59.99 * GB), [A, B], ram_free_gib=33.8)
    assert q8.grade == "partial" and "system RAM" in q8.note


def test_mixed_split_warns_about_the_slow_card():
    g = fit.grade(40 * GB, PC)
    assert "slow PCIe link" in g.note


def test_pick_uses_fewest_fast_cards():
    assert fit.pick_cards(10 * GB, PC)["gpus"] == [0]          # one 3090 is enough
    assert fit.pick_cards(30 * GB, PC)["gpus"] == [0, 1]       # needs both 3090s
    # the 4070 is never added to a 3090 split automatically, even when nothing fits outright
    big = fit.pick_cards(int(59.99 * GB), PC, ram_free_gib=33.8)
    assert big["gpus"] == [0, 1] and big["grade"] == "partial"


def test_pick_uses_the_slow_card_alone_when_the_fast_ones_are_busy():
    busy = [card(0, "RTX 3090", 24, used_gib=22), card(1, "RTX 3090", 24, used_gib=22), C]
    pick = fit.pick_cards(5 * GB, busy)
    assert pick["gpus"] == [2] and "slow slot" in pick["why"]


def test_grade_models_skips_helpers_and_sorts_best_first():
    models = [{"name": "big", "path": "/m/big.gguf", "size_gb": 40.0},
              {"name": "small", "path": "/m/small.gguf", "size_gb": 8.0},
              {"name": "mid", "path": "/m/mid.gguf", "size_gb": 16.0},
              {"name": "mtp-draft", "path": "/m/mtp.gguf", "size_gb": 1.0, "helper": True}]
    rows = fit.grade_models(models, [A], ram_free_gib=30)
    assert [r["name"] for r in rows] == ["mid", "small", "big"]
    assert [r["grade"] for r in rows] == ["fits", "fits", "partial"]


def test_other_pcs_work_too():
    # a single 16 GB card, or four mixed cards: nothing is specific to one machine
    solo = [card(0, "RTX 4080", 16)]
    assert fit.pick_cards(8 * GB, solo)["gpus"] == [0]
    four = [card(i, n, t) for i, (n, t) in enumerate([("RTX 4090", 24), ("RTX 3060", 12),
                                                         ("RTX 4090", 24), ("RTX 3060", 12)])]
    assert fit.pick_cards(30 * GB, four)["gpus"] == [0, 2]   # the two roomiest cards
    assert len(fit.combos(four)) == 15
