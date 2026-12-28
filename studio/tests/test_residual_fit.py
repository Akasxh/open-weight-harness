"""Small synthetic arrays only. No weights, tokenizers or decoder execution."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from wsp_studio.residual_fit import fit


class ResidualFitTests(unittest.TestCase):
    def setUp(self):
        # Rows 0 and 3 are identical, but only the second is withdrawn.
        self.hidden = (2 * np.eye(8, dtype=np.float32))[[1, 5, 3, 1, 5, 7]]
        self.parent = np.full((2, 8), .125, dtype=np.float32)
        self.base = self.hidden @ self.parent.T
        self.peak = np.full(6, 3.25, dtype=np.float32)  # third, unselected token
        self.labels = np.array([0, 1, 1, 0, 1, -1])
        self.roles = ["early", "probe", "late", "forget", "forget", "control"]
        self.kw = dict(hidden=self.hidden, base=self.base, peak=self.peak, labels=self.labels,
                       roles=self.roles, parent=self.parent, width=4, penalty=1.)

    def test_closed_form_duplicate_peak_and_absolute_patch(self):
        for a in (self.hidden, self.parent, self.base, self.peak, self.labels):
            a.flags.writeable = False
        result = fit(**self.kw)
        self.assertEqual(result["columns"].dtype, np.int64)
        self.assertEqual(result["columns"].tolist(), [1, 3, 5, 7])
        # Each target is 5 + 3.25 - .25 = 8. Features on the chosen columns are
        # one-hot. Each solved coefficient is divided by sqrt(4) for installation.
        expected = dict(early=[[2, 0, 0, 0], [0, 0, 0, 0]],
                        full=[[8/3, 0, 0, 0], [0, 2, 2, 0]],
                        removed=[[2, 0, 0, 0], [0, 2, 0, 0]])
        expected["refit"] = expected["removed"]
        self.assertEqual(set(result["values"]), set(expected))
        for arm, value in result["values"].items():
            self.assertEqual(value.dtype, np.float32)
            np.testing.assert_array_equal(value, (.125 + np.array(expected[arm])).astype("f"))
            self.assertFalse(np.shares_memory(value, self.parent))
        report = result["report"]
        self.assertTrue(report["numeric_ok"])
        self.assertTrue(report["native_equal"])
        self.assertEqual(report["systems"]["full"]["rank"], 3)
        self.assertEqual(report["systems"]["removed"]["regularized_rank"], 4)
        self.assertEqual(report["systems"]["removed"]["condition"], 2.)
        self.assertEqual(report["cost"]["subtracted_rows"], 2)
        self.assertEqual(report["cost"]["refit_rows"], 2)
        self.assertEqual(report["cost"]["checked_scores"], 12)
        self.assertEqual(report["cost"]["checked_weights"], 8)

    def test_default_shape_and_no_raw_arrays_in_report(self):
        rng = np.random.default_rng(107)
        roles = ["early"] * 9 + ["late"] * 9 + ["forget"] * 18 + ["probe"] * 30 + ["control"] * 15
        labels = rng.integers(3, size=len(roles))
        labels[-15:] = -1
        hidden = rng.normal(size=(81, 259)).astype("f")
        parent = (.01 * rng.normal(size=(3, 259))).astype("f")
        base = hidden @ parent.T
        result = fit(hidden, base, base.max(axis=1) + 10, labels, roles, parent)
        cols = result["columns"]
        self.assertEqual(cols.tolist(), [int((i + .5) * 259 / 128) for i in range(128)])
        report = result["report"]
        json.dumps(report, allow_nan=False)
        self.assertTrue(report["numeric_ok"])
        self.assertEqual((report["width"], report["penalty"], report["gap"]), (128, .001, 5.))
        self.assertEqual(report["cost"]["checked_scores"], 243)
        self.assertEqual(report["cost"]["checked_weights"], 384)
        self.assertEqual(result["values"]["full"].shape, (3, 128))
        for seconds in report["seconds"].values():
            self.assertGreaterEqual(seconds, 0)
        self.assertNotIn("[", json.dumps(report))

    def test_independent_augmented_solve_uses_retained_rows_only(self):
        with patch.object(np.linalg, "lstsq", wraps=np.linalg.lstsq) as refit, \
                patch.object(np.linalg, "solve", wraps=np.linalg.solve) as normal:
            result = fit(**self.kw)
        refit.assert_called_once()
        self.assertEqual(normal.call_count, 3)
        design, response = refit.call_args.args[:2]
        np.testing.assert_array_equal(design, np.vstack((np.eye(4)[:2], np.eye(4))))
        np.testing.assert_array_equal(response, np.vstack((8 * np.eye(2), np.zeros((4, 2)))))
        # Only probe and control values change. Neither is allowed into a solve.
        self.hidden[[1, 5]] *= 3
        self.base[[1, 5]] *= 3
        self.labels[1] = 0
        self.peak[[1, 5]] += 30
        changed = fit(**self.kw)
        for arm, value in result["values"].items():
            np.testing.assert_array_equal(changed["values"][arm], value)

    def test_forget_targets_enter_full_fit_but_leave_refit_unchanged(self):
        first = fit(**self.kw)
        self.peak[[3, 4]] += 20
        self.labels[3] = 1
        next_fit = fit(**self.kw)
        self.assertFalse(np.array_equal(first["values"]["full"], next_fit["values"]["full"]))
        for arm in ("early", "removed", "refit"):
            np.testing.assert_array_equal(first["values"][arm], next_fit["values"][arm])

    def test_native_one_bit_mismatch_blocks_approval_even_when_float64_is_close(self):
        self.parent.fill(0)
        self.base.fill(0)
        self.peak.fill(3)
        actual = np.linalg.lstsq

        def perturb(*args, **kwargs):
            b, *rest = actual(*args, **kwargs)
            # A single FP32 subnormal unit at an otherwise unchanged zero site.
            b[3, 1] = 2. * float(np.finfo(np.float32).smallest_subnormal)
            return (b, *rest)

        with patch.object(np.linalg, "lstsq", side_effect=perturb):
            report = fit(**self.kw)["report"]
        self.assertTrue(report["coefficients_close"] and report["scores_close"])
        self.assertFalse(report["numeric_ok"] or report["native_equal"])
        self.assertEqual(report["native_mismatches"], 1)

    def test_native_rounding_cannot_hide_bad_coefficients_or_scores(self):
        actual = np.linalg.lstsq

        def perturb(*args, **kwargs):
            b, *rest = actual(*args, **kwargs)
            b[0, 0] += 1e-7  # The absolute installed FP32 value still rounds to 2.125.
            return (b, *rest)

        with patch.object(np.linalg, "lstsq", side_effect=perturb):
            report = fit(**self.kw)["report"]
        self.assertTrue(report["native_equal"])
        self.assertFalse(report["coefficients_close"] or report["scores_close"] or report["numeric_ok"])

    def test_missing_augmentation_rank_and_ill_conditioned_system_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "ill conditioned"):
            fit(**(self.kw | dict(penalty=1e-12)))
        with patch.object(np.linalg, "lstsq", return_value=(None, None, 3, None)), \
                self.assertRaisesRegex(ValueError, "rank-deficient"):
            fit(**self.kw)
        with self.assertRaises(ValueError):
            fit(**self.kw, gap=1e80)

    def test_input_validation(self):
        bad = [dict(roles=["late"] * 6), dict(roles=self.roles[:-1]),
               dict(labels=np.array([0, 1, 1, 0, 1, 0])), dict(labels=self.labels.astype("f")),
               dict(labels=np.array([0, -1, 1, 0, 1, -1])), dict(labels=self.labels + 3),
               dict(parent=self.parent[:, :-1]), dict(peak=self.peak[:, None]),
               dict(peak=np.zeros(6, dtype="f")), dict(base=self.base.astype(float)),
               dict(hidden=self.hidden[:-1]), dict(width=0), dict(width=True), dict(width=9),
               dict(penalty=0), dict(penalty=float("inf")), dict(gap=-1), dict(gap=float("nan"))]
        for name in ("base", "hidden", "parent", "peak"):
            bad.append({name: np.full_like(self.kw[name], np.nan)})
        for change in bad:
            with self.subTest(key=next(iter(change))), self.assertRaises(ValueError):
                fit(**(self.kw | change))


if __name__ == "__main__":
    unittest.main()
