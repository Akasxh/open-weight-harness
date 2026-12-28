"""Private NPZ input, paired predictions and fail-closed ridge export."""

from collections import Counter
from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from wsp_studio import unlearn
from wsp_studio.deletion import evaluate, sample
from wsp_studio.record import inspect_run, tally
from wsp_studio.tensors import Weights


class Deletion(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "unpublished-source.npz"
        self.output = self.root / "local-head.npz"
        self.runs = self.root / "public"

    def test_sample_export_and_hidden_wrong_to_wrong(self):
        meta = sample(self.source)
        original = self.source.read_bytes()
        result = evaluate(self.source, output=self.output)
        self.assertEqual(result["status"], "exported")
        self.assertIsNone(result["run"])
        self.assertEqual(set(self.root.iterdir()), {self.source, self.output})
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual(meta["groups"], result["groups"])
        self.assertEqual(result["sha256"], sha256(self.output.read_bytes()).hexdigest())
        self.assertEqual(result["digest"], Weights.load(self.output).digest)
        self.assertEqual(self.output.stat().st_mode & 0o077, 0)
        with np.load(self.output, allow_pickle=False) as head:
            self.assertEqual(head.files, ["ridge.weight"])
            np.testing.assert_allclose(head["ridge.weight"], np.diag([2/3, .5, .5]))
        arms = result["arms"]
        self.assertEqual(set(arms), {"noop", "reference", "ascent", "subtract"})
        self.assertEqual(arms["noop"]["total"]["reference_disagreements"], 7)
        self.assertEqual(arms["ascent"]["total"]["reference_disagreements"], 0)
        self.assertFalse(arms["ascent"]["matches_reference"])
        self.assertTrue(arms["subtract"]["matches_reference"])
        total = arms["subtract"]["total"]
        self.assertEqual((total["before_correct"], total["after_correct"]), (8, 8))
        self.assertEqual((total["changed"], total["fixed"], total["lost"]), (7, 3, 3))
        self.assertEqual(arms["subtract"]["groups"]["fresh"]["wrong_to_wrong"], 1)
        self.assertEqual(arms["subtract"]["groups"]["forget"]["kept"], 1)
        self.assertNotIn(self.source.name, json.dumps(result, allow_nan=False))

    def test_public_records_keep_group_ordinals_and_costs(self):
        sample(self.source)
        result = evaluate(self.source, output=self.output, root=self.runs)
        run = inspect_run(self.runs, result["run"]["id"])
        self.assertEqual(run["head"], result["run"]["head"])
        self.assertEqual(run["status"], "completed")
        self.assertNotIn(self.source.name, json.dumps(run))
        self.assertNotIn(self.output.name, json.dumps(run))
        expected = {f"{g}-{i:04}": g for g in ("retain", "forget", "fresh") for i in range(1, 5)}
        costs = Counter()
        branches = set()
        for event in run["events"]:
            costs.update(event["cost"])
            if not event["pairs"]:
                continue
            key = event["tags"]["branch"]
            branches.add(key)
            labeled = tally(event["pairs"], expected)
            for group, values in labeled["groups"].items():
                reported = result["arms"][key]["groups"][group]
                self.assertEqual(values["after_correct"], reported["after_correct"])
                self.assertEqual(reported["changed"],
                                 values["fixed"] + values["lost"] + reported["wrong_to_wrong"])
            if key == "subtract":
                self.assertEqual(event["metrics"]["Wrong to wrong"], 1)
                self.assertEqual(event["plots"][0]["z"][2], [1, 0, 1, 0])
        self.assertEqual(branches, set(result["arms"]))
        self.assertEqual(dict(costs), dict(fit_rows=12, deletion_rows=8, solves=3, probe_rows=48))

    def test_compressed_bundle_custom_penalty_no_fresh(self):
        x = np.asfortranarray([[1., 0], [1, 1], [1, 0], [0, 1], [1, 2]])
        y = np.eye(2, dtype=np.uint8)[[0, 1, 0, 1, 1]]
        np.savez_compressed(self.source, features=x, targets=y, forget_indices=np.array([4, 2], np.int16))
        result = evaluate(self.source, output=self.output, penalty=2)
        self.assertEqual(result["groups"], {"retain": 3, "forget": 2})
        self.assertNotIn("fresh", result["arms"]["subtract"]["groups"])
        expected = np.array([[4, 2], [-1, 7]]) / 15
        np.testing.assert_allclose(Weights.load(self.output)["ridge.weight"], expected)

    def test_cancellation_withholds_head_despite_identical_predictions(self):
        np.savez(self.source, features=[[1], [2**30]], targets=np.eye(2), forget_indices=[1])
        result = evaluate(self.source, output=self.output, root=self.runs)
        self.assertEqual(result["status"], "held")
        self.assertIsNone(result["output"])
        self.assertFalse(self.output.exists())
        sub = result["arms"]["subtract"]
        self.assertEqual(sub["total"]["reference_disagreements"], 0)
        self.assertAlmostEqual(sub["max_weight_gap"], .5)
        self.assertFalse(sub["matches_reference"])
        run = inspect_run(self.runs, result["run"]["id"])
        self.assertEqual(run["events"][-1]["tags"]["decision"], "held")

    def test_near_tie_on_fresh_row_alone_blocks_export(self):
        x = np.array([[1., 0.], [2., 0.]])
        y = np.eye(2)
        np.savez(self.source, features=x, targets=y, forget_indices=[1],
                 fresh_features=[[0, 1]], fresh_targets=[[0, 1]])
        heads = unlearn.compare(x, y, [1])
        # A perturbation below both arithmetic tolerances breaks an exact tie.
        heads["subtract"][1, 1] += 5e-13
        with patch.object(unlearn, "compare", return_value=heads):
            result = evaluate(self.source, output=self.output)
        sub = result["arms"]["subtract"]
        self.assertTrue(sub["weights_close"] and sub["scores_close"])
        self.assertEqual(sub["groups"]["fresh"]["reference_disagreements"], 1)
        self.assertEqual(result["status"], "held")
        self.assertFalse(self.output.exists())

    def test_invalid_input_does_not_export(self):
        base = dict(features=np.eye(2), targets=np.eye(2), forget_indices=[1])
        for i, bad in enumerate([
            {"forget_indices": [-1]}, {"forget_indices": [0, 1]}, {"forget_indices": [1, 1]},
            {"forget_indices": [0.]}, {"forget_indices": [True]}, {"forget_indices": [2]},
            {"targets": [[.5, .5], [0, 1]]}, {"targets": [[1, 1], [0, 1]]},
            {"targets": [0, 1]}, {"targets": [[1], [1]]}, {"features": [[1], [np.inf]]},
            {"features": np.zeros((2, 257))}, {"fresh_features": [[1, 2]]},
            {"fresh_features": [[1, 2]], "fresh_targets": [[1, 0, 0]]},
            {"fresh_features": np.ones((4095, 2)), "fresh_targets": np.tile([0, 1], (4095, 1))},
            {"other": [1]},
        ]):
            path = self.root / f"invalid-{i}.npz"
            np.savez(path, **(base | bad))
            with self.subTest(case=i), self.assertRaises(ValueError):
                evaluate(path, output=self.output)
            self.assertFalse(self.output.exists())
        sample(self.source)
        for penalty in [0, -1, True, float("inf"), float("nan"), 10**400]:
            with self.assertRaises(ValueError):
                evaluate(self.source, output=self.output, penalty=penalty)
        self.assertFalse(self.output.exists())

    def test_oversized_shape_and_object_headers_rejected_before_content(self):
        for index, (shape, dtype) in enumerate([((10**12, 1), "<f8"), ((2, 1), "|O")]):
            path = self.root / f"bad-header-{index}.npz"
            header = io.BytesIO()
            np.lib.format.write_array_header_1_0(
                header, dict(shape=shape, descr=dtype, fortran_order=False))
            with zipfile.ZipFile(path, "x") as archive:
                archive.writestr("features.npy", header.getvalue())
                archive.writestr("targets.npy", b"")
                archive.writestr("forget_indices.npy", b"")
            with self.assertRaisesRegex(ValueError, "bounded numeric"):
                evaluate(path, output=self.output)
            self.assertFalse(self.output.exists())

    def test_never_overwrite_a_bundle_or_existing_output(self):
        sample(self.source)
        keep = self.source.read_bytes()
        with self.assertRaises(FileExistsError):
            sample(self.source)
        with self.assertRaises(FileExistsError):
            evaluate(self.source, output=self.source)
        self.output.write_bytes(b"untouched")
        with self.assertRaises(FileExistsError):
            evaluate(self.source, output=self.output)
        self.assertEqual(self.output.read_bytes(), b"untouched")
        self.assertEqual(self.source.read_bytes(), keep)


if __name__ == "__main__":
    unittest.main()
