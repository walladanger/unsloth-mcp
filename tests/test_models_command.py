"""`unsloth-mcp models` lists local GGUF files and exits without starting the server."""

from __future__ import annotations

import io
import json
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from unsloth_mcp.__main__ import _main


def _gguf(folder: Path, name: str, size: int = 4096) -> Path:
    path = folder / name
    path.write_bytes(b"\0" * size)
    return path


class ModelsCommandTests(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def _config(self, *dirs: Path) -> str:
        listed = ", ".join(json.dumps(str(d)) for d in dirs)
        path = self.root / "config.toml"
        path.write_text(f"[models]\ndirs = [{listed}]\n", encoding="utf-8")
        return str(path)

    def _run(self, *argv: str) -> tuple[int, str]:
        out = io.StringIO()
        with redirect_stdout(out):
            code = _main(["models", *argv])
        return code, out.getvalue()

    def _line(self, path: Path) -> str:
        size = round(os.path.getsize(path) / 1e9, 2)
        return f"{path.stem}  ({size} GB)  {path}"

    def test_lists_models_from_config_dirs(self):
        here = self.root / "models"
        elsewhere = self.root / "other"
        here.mkdir()
        elsewhere.mkdir()
        model = _gguf(here, "Alpha-7B-Q4_K_M.gguf", 12345)
        helper = _gguf(here, "Alpha-7B-Q4_K_M-mtp.gguf", 999)
        _gguf(here, "mmproj-Alpha.gguf")  # not a standalone model at all
        _gguf(elsewhere, "Beta-3B-Q4_K_M.gguf")  # not in [models] dirs
        code, out = self._run("--config", self._config(here))
        self.assertEqual(code, 0)
        self.assertEqual(out.splitlines(), [self._line(model)])
        self.assertNotIn(helper.stem, out)
        self.assertNotIn("Beta", out)

    def test_all_includes_helpers(self):
        here = self.root / "models"
        here.mkdir()
        model = _gguf(here, "Alpha-7B-Q4_K_M.gguf")
        helper = _gguf(here, "Alpha-7B-Q4_K_M-dflash2.gguf")
        code, out = self._run("--config", self._config(here), "--all")
        self.assertEqual(code, 0)
        self.assertEqual(out.splitlines(), [self._line(model), self._line(helper)])

    def test_json(self):
        here = self.root / "models"
        here.mkdir()
        model = _gguf(here, "Alpha-7B-Q4_K_M.gguf")
        _gguf(here, "Alpha-7B-Q4_K_M-mtp.gguf")
        code, out = self._run("--config", self._config(here), "--json")
        self.assertEqual(code, 0)
        found = json.loads(out)  # nothing else on stdout
        self.assertEqual([m["name"] for m in found], ["Alpha-7B-Q4_K_M"])
        self.assertEqual(found[0]["path"], str(model))
        self.assertEqual(found[0]["folder"], str(here))
        self.assertEqual(found[0]["shards"], 1)
        self.assertFalse(found[0]["helper"])
        code, out = self._run("--config", self._config(here), "--json", "--all")
        self.assertEqual(code, 0)
        self.assertEqual([m["name"] for m in json.loads(out)],
                         ["Alpha-7B-Q4_K_M", "Alpha-7B-Q4_K_M-mtp"])
        self.assertTrue(json.loads(out)[1]["helper"])

    def test_no_models(self):
        empty = self.root / "empty"
        empty.mkdir()
        cfg = self._config(empty)
        code, out = self._run("--config", cfg)
        self.assertEqual(code, 0)
        self.assertEqual(out.splitlines(), ["No models found"])
        code, out = self._run("--config", cfg, "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), [])
        self.assertEqual(out.strip(), "[]")
        code, out = self._run("--config", self._config())  # no dirs at all
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), "No models found")

    def test_missing_config_file(self):
        with self.assertRaises(FileNotFoundError):
            self._run("--config", str(self.root / "nope.toml"))


if __name__ == "__main__":
    unittest.main()
