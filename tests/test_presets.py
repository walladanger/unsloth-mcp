"""presets.py: picking a load preset from the VRAM and RAM that are free right now."""

from unsloth_mcp.config import Config, Preset
from unsloth_mcp.presets import choose_preset, fits


def preset(name, vram=0.0, ram=0.0, auto=True):
    return Preset(name=name, min_free_vram_gb=vram, min_free_ram_gb=ram, auto=auto)


def cfg_with(*presets):
    return Config(presets={p.name: p for p in presets})


def test_fits_when_free_memory_equals_the_minimum():
    assert fits(preset("full", vram=24.0, ram=16.0), 24.0, 16.0) == (True, "enough free memory")


def test_slightly_too_little_vram_or_ram_does_not_fit():
    ok, why = fits(preset("full", vram=24.0, ram=16.0), 23.9, 16.0)
    assert not ok and why == "needs 24.0 GB free VRAM, 23.9 GB free"
    # the RAM check is separate: plenty of VRAM, not enough RAM
    ok, why = fits(preset("full", vram=24.0, ram=16.0), 24.0, 15.9)
    assert not ok and why == "needs 16.0 GB free RAM, 15.9 GB free"


def test_unknown_vram_only_blocks_presets_that_ask_for_vram():
    ok, why = fits(preset("full", vram=24.0, ram=16.0), None, 64.0)
    assert not ok and why == "free VRAM unknown (nvidia-smi not found)"
    # no VRAM requirement: unknown VRAM is fine, even with a RAM requirement
    assert fits(preset("lean", ram=16.0), None, 64.0) == (True, "enough free memory")
    # no requirements at all: always fits
    assert fits(preset("any"), None, 0.0) == (True, "enough free memory")


def test_presets_are_tried_in_config_order():
    cfg = cfg_with(preset("full", vram=46.0), preset("lean", vram=20.0), preset("tiny", vram=1.0))
    # the first one that fits wins, even though leaner presets come after it
    assert choose_preset(cfg, 50.0, 64.0)[0].name == "full"
    picked, why = choose_preset(cfg, 22.0, 64.0)
    assert picked.name == "lean"
    assert "auto picked 'lean'" in why and "skipped: full" in why


def test_presets_with_auto_false_are_never_picked():
    # "single" needs no VRAM, so it would fit - but it is only used when named
    cfg = cfg_with(preset("full", vram=46.0), preset("single", auto=False))
    picked, _ = choose_preset(cfg, 1.0, 64.0)
    assert picked.name == "full"  # the last auto preset, not "single"


def test_falls_back_to_the_last_auto_preset_and_names_the_skipped_ones():
    # "full" is out on VRAM, "lean" is out on RAM: both reasons are named
    cfg = cfg_with(preset("full", vram=46.0, ram=24.0), preset("lean", ram=24.0))
    picked, why = choose_preset(cfg, 10.0, 2.0)
    assert picked.name == "lean"
    assert why.startswith("no preset fits (")
    assert "full: needs 46.0 GB free VRAM, 10.0 GB free" in why
    assert "lean: needs 24.0 GB free RAM, 2.0 GB free" in why
    assert "using the leanest, 'lean'" in why


def test_fallback_reason_also_names_unknown_vram():
    cfg = cfg_with(preset("full", vram=1.0), preset("lean", vram=1.0))
    picked, why = choose_preset(cfg, None, 64.0)
    assert picked.name == "lean"
    assert "full: free VRAM unknown (nvidia-smi not found)" in why


def test_no_auto_presets_at_all():
    cfg = cfg_with(preset("single", auto=False))
    picked, why = choose_preset(cfg, 64.0, 64.0)
    assert picked is None and why == "no presets defined for auto"
