"""Offline arithmetic and Open Weight Harness schema checks for the synthetic deletion fixture."""

from collections import Counter
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from wsp_studio.record import Run, tally
from wsp_studio.unlearn import compare, demo, relearn, ridge_fit, subtract_rows


class TestRidgeDeletion(unittest.TestCase):
    def test_multitarget_independent_reference_and_immutable_inputs(self):
        x = np.array([[1, 0], [1, 1], [1, 0], [0, 1], [1, 2]])
        y = np.eye(2)[[0, 1, 0, 1, 1]]
        x0, y0 = x.copy(), y.copy()
        arms = compare(x, y, [4, 2], penalty=2.0)
        # Retain rows 0, 1, 3. Solve [[4,1],[1,4]] W = [[1,1],[0,2]] by hand.
        expected = np.array([[4, 2], [-1, 7]]) / 15
        for key in ("reference", "subtract"):
            np.testing.assert_allclose(arms[key], expected, atol=1e-12)
        for key in ("noop", "ascent"):
            self.assertFalse(np.allclose(arms[key], expected))
        np.testing.assert_array_equal(x0, x)
        np.testing.assert_array_equal(y0, y)
        self.assertFalse(np.shares_memory(arms["noop"], arms["subtract"]))

    def test_duplicate_counts_and_scalar_regression(self):
        x = np.array([[1], [1], [2]], dtype=np.float64)
        y = np.array([1, 1, 0], dtype=np.float64)
        arms = compare(x, y, [0])
        np.testing.assert_allclose(arms["subtract"], [[1 / 6]])
        np.testing.assert_allclose(arms["noop"], [[2 / 7]])
        np.testing.assert_allclose(compare(x, y, [1, 0])["reference"], [[0]])
        np.testing.assert_allclose(ridge_fit(x[1:], y[1:]), arms["reference"])
        got = subtract_rows(x.T @ x, x.T @ y, x[:1], y[:1])
        np.testing.assert_allclose(got, arms["reference"])

    def test_numerical_cancellation_is_visible(self):
        # (1 + 2**60) rounded to float64 loses the retained 1.
        arms = compare([[1], [2**30]], [1, 0], [1])
        np.testing.assert_allclose(arms["reference"], [[0.5]])
        np.testing.assert_allclose(arms["subtract"], [[1.0]])

    def test_shapes_and_row_identity(self):
        for bad in ([], [0, 0], [-1], [2], [0, 1], [0.5], [True], [[1]]):
            with self.subTest(ids=bad), self.assertRaises(ValueError):
                compare([[1], [1]], [1, 2], bad)
        for bad in (0, -1, float("nan"), float("inf")):
            with self.subTest(penalty=bad), self.assertRaises(ValueError):
                ridge_fit([[1]], [1], penalty=bad)
        with self.assertRaises(ValueError):
            ridge_fit([[0], [1]], [1])
        with self.assertRaises(ValueError):
            compare([[0], [np.nan]], [1, 2], [0])
        with self.assertRaises(ValueError):
            subtract_rows(np.eye(2), [[1]], [[1]], [1])

    def test_identical_reexposure_includes_unmodified_step_zero(self):
        w = np.array([[0.0]])
        np.testing.assert_allclose(relearn(w, [[1]], [1], [[2]], steps=2),
                                   [[[0.0]], [[1.0]], [[1.5]]])
        np.testing.assert_allclose(w, [[0]])
        with self.assertRaises(ValueError):
            relearn(w, [[1]], [1], [[2]], steps=-1)

    def test_studio_fixture_records_real_pairs_costs_and_limits(self):
        with TemporaryDirectory() as tmp:
            with Run(tmp, task="unlearn", title="Deletion", model="Ridge",
                     actor="Script", kind="Fixture", goal="Compare with retraining") as run:
                demo(run)
            state = run.data()
        self.assertEqual(state["status"], "completed")
        events = state["events"]
        branches = {e["tags"]["branch"]: e for e in events if "branch" in e["tags"]}
        self.assertEqual(set(branches), {"noop", "ascent", "subtract"})
        manifest = {f"row-{i:02}": "retain" if i <= 6 else "forget-copy" if i == 7
                    else "forget-unique" if i <= 9 else "fresh" for i in range(1, 14)}
        original = branches["noop"]["changes"][0]["before"]
        for key, event in branches.items():
            result = tally(event["pairs"], expected=manifest)
            self.assertEqual(result["total"]["invalid"], 0)
            self.assertEqual(result["groups"]["forget-copy"]["kept"], 1)
            self.assertEqual(event["changes"][0]["before"], original)
            cells = np.array(event["plots"][0]["z"])
            self.assertEqual(cells.shape, (13, 6))
            if key == "subtract":
                self.assertGreater(np.max(np.abs(cells[:, :3])), 0.1)
                self.assertLess(np.max(np.abs(cells[:, 3:])), 1e-12)
            self.assertEqual(event["tags"]["reference match"], "yes" if key == "subtract" else "no")
        groups = tally(branches["subtract"]["pairs"])["groups"]
        self.assertEqual(groups["forget-unique"]["lost"], 2)
        self.assertEqual(groups["fresh"]["fixed"], 2)
        self.assertEqual(groups["retain"]["kept"], 6)
        self.assertLess(events[-2]["metrics"]["Peak subtract gap"], 1e-12)
        self.assertGreater(events[-2]["metrics"]["Reference movement"], 0)
        costs = Counter()
        for event in events:
            costs.update(event["cost"])
        self.assertEqual(dict(costs), {"fit_rows": 15, "deletion_rows": 6,
                                     "solves": 3, "probe_rows": 196, "relearn_rows": 96})
        self.assertIn("privacy", events[-1]["note"])


if __name__ == "__main__":
    unittest.main()
