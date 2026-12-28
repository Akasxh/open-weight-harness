"""Installation contract for the lightweight public surface."""

from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from open_weight_harness import Weights, Patch, __version__
from open_weight_harness._cli import pythia
from wsp_studio import entry


class PublicAPI(unittest.TestCase):
    def test_branch_rolls_back_an_interrupted_edit(self):
        original = np.eye(2, dtype=np.float32)
        model = Weights({"head": original})
        start = model.digest
        change = model.propose({"head": np.array([[1, 1.25], [0, 1]], dtype=np.float32)})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "edit.npz"
            change.save(path)
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                with model.branch(Patch.load(path)):
                    self.assertNotEqual(model.digest, start)
                    self.assertEqual(model["head"][0, 1], 1.25)
                    raise RuntimeError("interrupted")
        self.assertEqual(model.digest, start)
        np.testing.assert_array_equal(model["head"], original)

    def test_catalog_is_searchable_without_model_access(self):
        self.assertEqual(__version__, entry.VERSION)
        with redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(entry.guide(["--json"]), 0)
        catalog = json.loads(buf.getvalue())
        ids = {row["id"] for row in catalog}
        self.assertEqual(len(ids), len(catalog))
        self.assertTrue({"desk", "example", "pipeline", "scores"} <= ids)
        with redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(entry.guide(["remove CSV", "--json"]), 0)
        self.assertIn("pipeline", [row["id"] for row in json.loads(buf.getvalue())])

    def test_sdk_extra_failure_is_actionable(self):
        missing = ModuleNotFoundError("missing", name="tokenizers")
        with patch("builtins.__import__", side_effect=missing), redirect_stderr(io.StringIO()) as err:
            self.assertEqual(pythia(), 2)
        self.assertIn(".[sdk]", err.getvalue())
