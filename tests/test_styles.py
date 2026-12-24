"""Design systems: the included presets, the token formats that can be added, and what is refused."""

import json
import re

import httpx
import pytest

from test_end_to_end import server  # noqa: F401  the running server fixture
from unsloth_mcp import styles
from unsloth_mcp.__main__ import main

TOKENS = {  # the layout of Warwick's design system repositories
    "name": "Sample",
    "color": {
        "themes": [{"id": "light", "name": "Paper"}, {"id": "dark", "name": "Ink"}],
        "tokens": [
            {"name": "color-well", "value": {"light": "#f1f2f4", "dark": "#0b0c0d"}},
            {"name": "color-lift", "value": {"light": "#ffffff", "dark": "#1a1c1f"}},
            {"name": "color-ink", "value": {"light": "#101112", "dark": "#edeff1"}},
            {"name": "color-brand", "value": "#006aff"}]},
    "type": {"fonts": [{"family": "Tiny", "file": "tiny.woff2", "weight": "400"}],
             "families": {"ui": "\"Tiny\", sans-serif"}},
    "radius": {"tokens": [{"name": "r-card", "value": 20}]},
}


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(styles.Path, "home", classmethod(lambda cls: tmp_path))
    return tmp_path


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "Sample-design-system"
    (d / "fonts").mkdir(parents=True)
    (d / "fonts" / "tiny.woff2").write_bytes(b"wOF2" + b"\0" * 20)
    (d / "tokens.json").write_text(json.dumps(TOKENS), encoding="utf-8")
    return d


def test_included_presets_are_complete_and_readable(home):
    lib = styles.Library()
    presets = [s for s in lib.listing() if s["group"] == "preset"]
    assert [p["id"] for p in presets] == styles.BUILTIN_ORDER and len(presets) == 5
    for p in presets:
        style = lib.get(p["id"])
        assert style["notes"] == [], p["id"]  # fonts included, text readable
        assert lib.valid(p["id"])
        for mode, v in p["vars"].items():
            pairs = [("ink", "bg"), ("mute", "bg"), ("ink", "panel2"), ("pri-ink", "pri-bg"),
                     ("ok", "panel"), ("warn", "panel"), ("bad", "panel"), ("mute", "panel2")]
            for fg, bg in pairs:
                assert styles.contrast(v[fg], v[bg]) >= 4.5, (p["id"], mode, fg, bg)
        assert styles.palette(p["id"])["bg"].startswith("#")  # the tray popup can use it
    assert not lib.valid("observatory-light")  # dark only
    assert not lib.valid("nope")


def test_tokens_fill_the_panel_roles(folder):
    style = styles.pack(folder)
    assert style["id"] == "sample" and list(style["modes"]) == ["light", "dark"]
    v = styles.variables(style, "dark")
    assert (v["bg"], v["panel"], v["acc"], v["pri-ink"]) == ("#0b0c0d", "#1a1c1f", "#006aff", "#ffffff")
    assert v["r"] == "20px" and v["font"] == '"Tiny", sans-serif'
    assert styles.font_file(style, 0) == (b"wOF2" + b"\0" * 20, "font/woff2")
    css = styles.stylesheet(style)
    assert "[data-style=sample-dark]" in css and "src:url(sample/font/0)" in css


def test_plain_name_value_tokens_and_nested_folder(tmp_path):
    root = tmp_path / "plain-design-system"
    (root / "packages" / "css").mkdir(parents=True)
    (root / "packages" / "css" / "tokens.json").write_text(json.dumps({"color": {
        "chrome": {"light": "#fcfcfc", "dark": "#121212"}, "elevated": {"light": "#ffffff", "dark": "#1f1f1f"},
        "fg": {"light": "#1c1c1c", "dark": "#f5f5f5"}, "primary": {"light": "#1c1c1c", "dark": "#f5f5f5"},
        "fg-on-primary": {"light": "#ffffff", "dark": "#f5f5f5"}}}), encoding="utf-8")
    style = styles.pack(root)
    assert style["name"] == "Plain"
    assert style["modes"]["dark"]["on-acc"] == "#101112"  # the given one was invisible on the button


def test_map_names_the_tokens(folder):
    (folder / "panel.json").write_text(json.dumps({"map": {"panel": "color-well"}}), encoding="utf-8")
    assert styles.pack(folder)["modes"]["light"]["panel"] == "#f1f2f4"
    (folder / "panel.json").write_text(json.dumps({"map": {"panel": "gone"}}), encoding="utf-8")
    with pytest.raises(styles.StyleError, match="gone"):
        styles.pack(folder)


@pytest.mark.parametrize("change, message", [
    (lambda s: s.update(id="unsloth-mine"), "included style"),
    (lambda s: s.update(id="faceplate"), "included style"),
    (lambda s: s.update(id="../up"), "style id"),
    (lambda s: s.update(version=9), "version 9"),
    (lambda s: s["modes"]["dark"].update(bg="red;} body{display:none"), "plain CSS value"),
    (lambda s: s["modes"]["dark"].update(bg="url(//example.org/x)"), "plain CSS value"),
    (lambda s: s["fonts"][0].update(data="PGh0bWw+"), "not WOFF2"),
])
def test_unsafe_or_clashing_files_are_refused(home, folder, change, message):
    style = styles.pack(folder)
    change(style)
    with pytest.raises(styles.StyleError, match=message):
        styles.Library().add(style)
    assert not styles.user_dir().exists()


def test_fonts_outside_the_folder_are_not_read(tmp_path, folder):
    (tmp_path / "secret.woff2").write_bytes(b"wOF2secret")
    data = json.loads(json.dumps(TOKENS))
    data["type"]["fonts"][0]["file"] = "../../secret.woff2"
    (folder / "tokens.json").write_text(json.dumps(data), encoding="utf-8")
    assert styles.pack(folder)["fonts"] == []


def test_command_line_packs_adds_and_a_broken_file_is_skipped(home, folder, tmp_path, capsys):
    out = tmp_path / "sample.json"
    assert main(["pack-style", str(folder), "-o", str(out)]) == 0
    assert main(["add-style", str(out)]) == 0
    assert "Added Sample" in capsys.readouterr().out
    (styles.user_dir() / "broken.json").write_text("{", encoding="utf-8")
    lib = styles.Library()
    assert [s["id"] for s in lib.listing() if s["group"] == "yours"] == ["sample"]
    lib.remove("sample")
    assert not lib.valid("sample")
    assert main(["add-style", str(tmp_path / "missing")]) == 1


def test_panel_serves_and_adds_styles(server):  # noqa: F811
    base = f"http://127.0.0.1:{server[3]}"
    page = httpx.get(base + "/")
    assert "font-src 'self'" in page.headers["content-security-policy"]
    css = httpx.get(base + "/styles/observatory.css")
    assert css.status_code == 200 and css.headers["content-type"].startswith("text/css")
    assert httpx.get(base + "/styles/observatory/font/0").headers["content-type"] == "font/woff2"
    assert httpx.get(base + "/styles/observatory/font/99").status_code == 404
    assert httpx.get(base + "/styles/nope.css").status_code == 404

    body = {"file": TOKENS, "filename": "tokens.json"}
    assert httpx.post(base + "/api/styles", json=body, headers={"Origin": "https://evil.example"}).status_code == 403
    r = httpx.post(base + "/api/styles", json=body, headers={"Origin": base}).json()
    assert r["added"] == "sample" and any("Tiny" in n for n in r["notes"])
    assert httpx.get(base + "/styles/sample.css").status_code == 200
    bad = httpx.post(base + "/api/styles", json={"file": {"a": 1}})
    assert bad.status_code == 400 and "color" in bad.json()["error"]
    r = httpx.post(base + "/api/styles", json={"remove": "sample"}).json()
    assert "sample" not in [s["id"] for s in r["styles"]]
    assert httpx.post(base + "/api/styles", json={"remove": "thermal"}).status_code == 400
    assert httpx.get(base + "/static/vendor/three.js").status_code == 200


def test_tabs_and_scenes(home, folder):
    def sheet(**panel):
        (folder / "panel.json").write_text(json.dumps(panel), encoding="utf-8")
        return styles.stylesheet(styles.pack(folder))
    plain = sheet()
    assert "--tabs" not in plain and "--scene" not in plain
    both = sheet(tabs=True, scene="heat")
    assert "--tabs:on" in both and "--scene:heat" in both
    with pytest.raises(styles.StyleError, match="no scene called"):
        sheet(scene="x;}body{display:none")


def test_scene_names_match_the_code():
    static = styles.BUILTIN.with_name("static")
    code = (static / "scenes.js").read_text(encoding="utf-8")
    listed = code.split("const SCENES = {")[1].split("}")[0]
    assert all(name in listed for name in styles.SCENES)
    vendor = (static / "vendor" / "three.js").read_text(encoding="utf-8")
    exported = {x.split(" as ")[-1].strip() for x in vendor.rsplit("export{", 1)[1].split("}")[0].split(",")}
    assert set(re.findall(r"\bT\.([A-Z]\w+)", code)) - {"MathUtils"} <= exported
