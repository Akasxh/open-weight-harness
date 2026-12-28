"""Small analytic arrays only. No tokenizer, weights on disk, or model runtime."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from wsp_studio import interference as tool


def isolated():
    x = np.array([[1, 0, 0], [1, .25, 0], [1, -.25, 0]] + [[0, 0, 1]]*5, np.float32)
    h = np.array([[0, 1, 0]]*3 + [[0, 0, 1]]*5, np.float32)
    return [x, h, np.ones(3, np.float32), 2/3, np.eye(3, dtype=np.float32), 0, h.copy()]


def two_dimensional(unembedding, state):
    x = isolated()[0]
    u = np.array(unembedding, np.float32)
    h = np.tile(np.array(state, np.float32), (8, 1))
    eps = 1. - float(np.mean(h[0]**2))
    return tool.build_menu(x, h, np.ones(2, np.float32), eps, u, 0, h @ u.T)


class InterferenceTests(unittest.TestCase):
    def test_orthogonal_baseline_and_stable_menu(self):
        args = isolated()
        saved = [x.copy() if isinstance(x, np.ndarray) else x for x in args]
        menu = tool.build_menu(*args)
        self.assertEqual([c.id for c in menu.candidates], ["T1R", "T1O", "T2R", "T2O", "T3R", "T3O"])
        self.assertEqual(menu.baseline.winners, (1,)*3 + (2,)*5)
        self.assertEqual(menu.baseline.margins, (-1.,)*3 + (1.,)*5)
        first = menu.candidates[0]
        self.assertEqual((first.anchor, first.mode, first.calibration.exposure), (0, "raw", 3.))
        np.testing.assert_array_equal(first.d, [3., 0., 0.])
        np.testing.assert_array_equal(first.k, [1., 0., 0.])
        self.assertEqual(first.predicted.margins, (2.,)*3 + (1.,)*5)
        self.assertEqual(first.predicted.winners, (0,)*3 + (2,)*5)
        self.assertEqual(first.response, (1.,)*3 + (0.,)*5)
        for item, old in zip(args, saved, strict=True):
            np.testing.assert_array_equal(item, old)
        snapshot = json.dumps(menu.summary(), allow_nan=False, sort_keys=True)
        first.k[:] = 42.
        first.d[:] = 42.
        menu.counts.clear()
        self.assertEqual(snapshot, json.dumps(menu.summary(), allow_nan=False, sort_keys=True))
        self.assertEqual(snapshot, json.dumps(tool.build_menu(*args).summary(), sort_keys=True))

    def test_nonorthogonal_tie_changes_lower_index_and_centering_preserves(self):
        args = isolated()
        args[0][:3] = [1., 1., 0.]
        args[0][3:] = [1., 0., 0.]
        args[2][2] = 1.5
        args[6] = args[1] * args[2]
        raw, ortho = tool.build_menu(*args).candidates[:2]
        np.testing.assert_array_equal(raw.k, [.5, .5, 0.])
        np.testing.assert_array_equal(ortho.k, [0., 1., 0.])
        self.assertEqual(raw.predicted.ties, (False,)*3 + (True,)*5)
        self.assertEqual(raw.predicted.winners, (0,)*8)
        self.assertEqual(raw.predicted.margins[3:], (0.,)*5)
        self.assertEqual(ortho.predicted.winners, (0,)*3 + (2,)*5)
        self.assertEqual(ortho.predicted.ties, (False,)*8)
        self.assertEqual(ortho.response[3:], (0.,)*5)

    def test_orthogonal_key_uses_mean_not_individual_constraints(self):
        args = isolated()
        args[0][0] = [1, 1, 0]
        args[0][3:] = [[1, 2, 0], [1, -2, 0]] + [[1, 0, 0]]*3
        c = tool.build_menu(*args).candidates[1]
        self.assertEqual(c.response[3:], (2., -2., 0., 0., 0.))
        self.assertEqual(sum(c.response[3:]), 0)
        self.assertNotEqual(c.predicted.winners[3], 2)

    def test_flat_competitor_uses_contrast_direction(self):
        menu = two_dimensional([[1, 0], [1, 1]], [0, 1])
        c = menu.candidates[0]
        self.assertEqual((c.calibration.ray, c.calibration.status), ("contrast", "calibrated"))
        self.assertEqual(c.calibration.intervals_checked, 4)
        np.testing.assert_array_equal(c.d, [0, -3])
        self.assertEqual(c.predicted.winners[:3], (0, 0, 0))

    def test_narrow_interval_and_impossible_ray(self):
        narrow = two_dimensional([[1, 0], [2, 0], [0, 1]], [1, -.5]).candidates[0]
        self.assertEqual((narrow.calibration.ray, narrow.calibration.status),
                         ("contrast", "small_margin"))
        self.assertAlmostEqual(narrow.calibration.lower, 1.001)
        self.assertAlmostEqual(narrow.calibration.upper, 1.499)
        self.assertGreater(narrow.predicted.margins[0], 0.)
        c = two_dimensional([[1, 0], [2, 0], [0, 0]], [1, 0]).candidates[0]
        self.assertEqual(c.calibration.status, "uncalibrated")
        self.assertEqual(c.calibration.exposure, 2.)
        self.assertIsNone(c.calibration.lower)
        self.assertNotEqual(c.predicted.winners[0], 0)
        equal = two_dimensional([[1, 0], [1, 0]], [0, 1]).candidates[0]
        self.assertFalse(equal.calibration.contrast_available)
        self.assertEqual(equal.calibration.status, "uncalibrated")
        self.assertTrue(equal.predicted.ties[0])

    def test_degenerate_keys_preserve_order_and_flag_fallback(self):
        for mean, reason in (([1, .001, 0], "near_parallel"), ([0, 0, 0], "zero_mean")):
            args = isolated()
            args[0][3:] = mean
            raw, orth = tool.build_menu(*args).candidates[:2]
            self.assertEqual(orth.key_fallback, reason)
            np.testing.assert_array_equal(raw.k, orth.k)
            self.assertEqual(raw.predicted, orth.predicted)

    def test_full_vocabulary_scores_match_independent_frozen_residual_calculation(self):
        rng = np.random.default_rng(115)
        x = rng.normal(size=(8, 7)).astype(np.float32)
        h = rng.normal(size=(8, 5)).astype(np.float32)
        u = rng.normal(size=(5, 11)).astype(np.float32).T
        g = rng.uniform(.3, 2, size=5).astype(np.float32)
        # Deliberately use arbitrary observed logits, not a reprojection of h.
        z = rng.normal(size=(8, 11)).astype(np.float32)
        with patch.object(tool, "_BLOCK_ELEMENTS", 9):
            result = tool.build_menu(x, h, g, .05, u, 4, z)
        self.assertEqual(result.counts["projection_blocks"], 22)
        self.assertEqual(result.counts["projection_scalar_pairs"], 7*11*5)
        self.assertEqual(result.counts["calibration_inequalities"],
                         10*sum(c.calibration.intervals_checked for c in result.candidates[::2]))
        self.assertEqual(result.counts["predicted_logit_offsets"], 48*11)
        for c in result.candidates:
            self.assertEqual((c.d.dtype, c.k.dtype), (np.float32, np.float32))
            dense = np.outer(c.d.astype(float), c.k.astype(float))
            self.assertAlmostEqual(c.response[c.anchor], 1., places=5)
            for i, row in enumerate(x):
                denom = (sum(float(v)**2 for v in h[i])/5 + .05)**.5
                new = z[i] + u @ (g * (dense @ row)) / denom
                ref = 4 if i < 3 else int(z[i].argmax())
                rival = max((j for j in range(11) if j != ref), key=new.__getitem__)
                self.assertEqual(c.predicted.winners[i], int(new.argmax()))
                self.assertEqual(c.predicted.rivals[i], rival)
                self.assertAlmostEqual(c.predicted.margins[i], float(new[ref]-new[rival]), places=10)

    def test_invalid_inputs_never_produce_a_menu(self):
        for i, bad in ((0, np.zeros((8, 0), np.float32)), (1, np.zeros((7, 3), np.float32)),
                       (2, np.ones(3)), (3, True), (3, float("nan")), (3, 0), (4, np.eye(3)),
                       (5, True), (5, 3), (5, -1), (6, np.zeros((7, 3), np.float32))):
            args = isolated()
            args[i] = bad
            with self.assertRaises(ValueError):
                tool.build_menu(*args)
        for i in (0, 4):
            args = isolated()
            args[i][0] = 0.
            with self.assertRaises(ValueError):
                tool.build_menu(*args)
        args = isolated()
        args[4][2, -1] = np.inf
        with self.assertRaises(ValueError):
            tool.build_menu(*args)
