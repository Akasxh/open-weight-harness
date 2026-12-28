"""Public release names must route to the same local types and task manifest."""

import importlib
import importlib.util
import json
import subprocess
import sys
import unittest

import open_weight_harness as api


class PackageNames(unittest.TestCase):
    def test_top_level_identity(self):
        for name in ("owh", "weightloom"):
            with self.subTest(name=name):
                alias = importlib.import_module(name)
                self.assertEqual(set(alias.__all__), set(api.__all__))
                for export in api.__all__:
                    self.assertIs(getattr(alias, export), getattr(api, export))

    def test_optional_sdk(self):
        enabled = all(importlib.util.find_spec(m) for m in ("tokenizers", "huggingface_hub"))
        for module in ("open_weight_harness.sdk", "owh.sdk", "weightloom.sdk"):
            with self.subTest(module=module):
                if enabled:
                    import wsp
                    sdk = importlib.import_module(module)
                    self.assertIs(sdk.Column, wsp.Column)
                    self.assertIs(sdk.Session, wsp.Session)
                else:
                    with self.assertRaisesRegex(ImportError, "sdk"):
                        importlib.import_module(module)

    def test_discovery_matches_through_all_names(self):
        def invoke(name, *args):
            return subprocess.check_output(
                [sys.executable, "-B", "-m", name, *args], text=True, timeout=30
            )

        guide = invoke("open_weight_harness", "guide", "--json")
        rows = json.loads(guide)
        self.assertTrue(rows)
        for row in rows:
            self.assertTrue(row["command"].startswith(("owh ", "owh-")), row["id"])
        for name in ("open_weight_harness", "owh", "weightloom"):
            with self.subTest(name=name):
                self.assertEqual(invoke(name, "--version").strip(), api.__version__)
                self.assertEqual(invoke(name, "guide", "--json"), guide)
