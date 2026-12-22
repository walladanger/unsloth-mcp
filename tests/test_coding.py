"""Local coding profile regression tests."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from unsloth_mcp.coding import apply_coding_defaults, coding_system
from unsloth_mcp.config import Config


class CodingTests(unittest.TestCase):
    def test_override(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test model.gguf"
            path.touch()
            cfg = Config()
            original = cfg.defaults
            for bad in ("", "0,0", "0,-1", "0,", "00", "a"):
                with self.assertRaises(ValueError):
                    apply_coding_defaults(cfg, str(path), bad)
                self.assertIs(cfg.defaults, original)
            apply_coding_defaults(cfg, str(path), "2, 0,1")
            self.assertEqual(cfg.defaults.gpus, ["2", "0", "1"])
            self.assertEqual(cfg.defaults.tensor_split, "1,1,1")
            self.assertEqual(cfg.defaults.context_length, 32768)
            self.assertEqual(cfg.defaults.model, str(path.resolve()))
            self.assertFalse(cfg.defaults.mtp or cfg.defaults.offload_engram)
            self.assertEqual(cfg.defaults.preset, "")
            self.assertFalse(cfg.mcp.autoload_on_start)
            apply_coding_defaults(cfg, str(path))
            self.assertEqual(cfg.defaults.tensor_split, "1,1,1")
            apply_coding_defaults(cfg, str(path), "2")
            self.assertEqual(cfg.defaults.tensor_split, "")

    def test_missing(self):
        with self.assertRaises(ValueError):
            apply_coding_defaults(Config(), "missing.gguf")

    def test_worker(self):
        for role in ("gui", "engine", "packaging"):
            self.assertIn("BLOCKED", coding_system(role))
        with self.assertRaises(ValueError):
            coding_system("unknown")
