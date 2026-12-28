"""scripts/prepare_my_studio.py must stop when Unsloth's code no longer matches."""

import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "prepare_my_studio", Path(__file__).parents[1] / "scripts" / "prepare_my_studio.py"
)
studio = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(studio)


def test_edit_keeps_windows_line_endings(tmp_path):
    (tmp_path / "a.ps1").write_bytes(b"one\r\ntwo\r\n")
    studio.edit(tmp_path, "a.ps1", ("one\n", "1\nand\n"))
    assert (tmp_path / "a.ps1").read_bytes() == b"1\r\nand\r\ntwo\r\n"


@pytest.mark.parametrize("text", ["nothing", "one one"])
def test_edit_refuses_missing_or_repeated_text(tmp_path, text):
    (tmp_path / "a.txt").write_text(text)
    with pytest.raises(studio.PatchError, match="a.txt"):
        studio.edit(tmp_path, "a.txt", ("one", "1"))
    assert (tmp_path / "a.txt").read_text() == text


def test_json_refuses_a_missing_setting(tmp_path):
    (tmp_path / "a.json").write_text('{"app": {}}')
    with pytest.raises(studio.PatchError, match="windows"):
        studio.edit_json(tmp_path, "a.json", studio.windows_config)


def test_base_version(tmp_path):
    (tmp_path / "unsloth").mkdir()
    (tmp_path / "unsloth/_version.py").write_text('__version__ = "2026.12.16.post2"\n')
    assert studio.base_version(tmp_path) == "2026.12.16"
