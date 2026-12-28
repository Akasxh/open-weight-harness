"""Analytic arrays only. No task, checkpoint, tokenizer or model dependencies."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from wsp_studio import ray_fit as fit


def capture():
    x = np.eye(8, 10, dtype=np.float32)
    x[np.arange(3, 8), [0, 1, 2, 0, 1]] = [1., -1., 2., .5, -.5]
    h = np.eye(3, dtype=np.float32)[[1]*3 + [2]*5]
    return dict(inputs=x, residuals=h, epsilon=2/3, gain=np.array([2., 1., 1.], np.float32),
                unembedding=np.eye(3, dtype=np.float32), logits=h.copy())


class RayFitTests(unittest.TestCase):
    def test_all_keys_share_exposures_and_are_reproducible(self):
        obs = capture()
        old = {name: a.copy() for name, a in obs.items() if isinstance(a, np.ndarray)}
        first = fit.compile_fit(obs, 0, seed=42)
        repeated = fit.compile_fit(obs, 0, seed=42)
        changed = fit.compile_fit(obs, 0, seed=43)
        self.assertEqual(first["info"]["status"], "ok")
        self.assertEqual(first["info"], repeated["info"])
        json.dumps(first["info"], allow_nan=False)
        for name, a in old.items():
            np.testing.assert_array_equal(obs[name], a)
        np.testing.assert_array_equal(first["d"], [1., 0., 0.])
        np.testing.assert_array_equal(first["projection"], [2., 0., 0.])
        np.testing.assert_allclose(first["rms"], np.ones(8))
        np.testing.assert_allclose(first["responses"], [.75]*3)
        np.testing.assert_allclose(first["bounds"], [[.75, np.inf]]*3 + [[-np.inf, .5]]*5)
        keys = first["variants"]
        self.assertEqual(list(keys), ["target", "mean", "span", "sham"])
        x = obs["inputs"].astype(float)
        for name, v in keys.items():
            self.assertEqual((v.shape, v.dtype), ((10,), np.float32))
            np.testing.assert_array_equal(v, repeated["variants"][name])
            np.testing.assert_allclose(x[:3] @ v, [.75]*3, atol=1e-6)
            if name != "sham":
                np.testing.assert_array_equal(v, changed["variants"][name])
            else:
                self.assertFalse(np.array_equal(v, changed["variants"][name]))
        for name, a in (("target", x[:3]), ("mean", np.vstack((x[:3], x[3:].mean(axis=0)))),
                        ("span", x)):
            rhs = np.r_[np.full(3, .75), np.zeros(len(a) - 3)]
            # Independent Gram solve for these full-row-rank small matrices.
            expected = a.T @ np.linalg.solve(a @ a.T, rhs)
            np.testing.assert_allclose(keys[name], expected, atol=1e-6)
        self.assertGreater(np.max(np.abs(x[3:] @ keys["mean"])), 1.)
        np.testing.assert_allclose(x[3:] @ keys["span"], np.zeros(5), atol=1e-6)
        g = np.random.Generator(np.random.PCG64(42)).standard_normal(10)
        g[:3] = 0.
        length = np.linalg.norm(keys["span"].astype(float) - keys["target"])
        expected = keys["target"] + g * (length / np.linalg.norm(g))
        np.testing.assert_allclose(keys["sham"], expected, atol=1e-6)
        self.assertAlmostEqual(np.linalg.norm(keys["sham"]), np.linalg.norm(keys["span"]), places=5)
        counts = first["info"]["counts"]
        self.assertEqual((counts["svd_calls"], counts["svd_rows"], counts["available_variants"]),
                         (3, 15, 4))
        self.assertEqual((counts["equation_rows64"], counts["equation_rows32"],
                          counts["response_rows32"], counts["gaussian_draws"]), (18, 18, 32, 10))
        self.assertEqual(counts["bound_inequalities"], 16)

    def test_signed_intervals_closed_tie_and_flat_obstruction(self):
        z = np.array([[0., 1., -4.], [0., 3., 0.], [1., 1., 1.]])
        bounds = fit.ray_bounds(z, [2., 1., 1.], [1., 0., 2.], [0]*3, [.5, 0., 0.])
        np.testing.assert_array_equal(bounds, [[3., 7.], [3., 0.], [0., 0.]])
        flat = fit.ray_bounds(z, np.ones(3), np.zeros(3), [0, 1, 0], [0., .5, .5])
        np.testing.assert_array_equal(flat, [[np.inf, -np.inf], [-np.inf, np.inf], [np.inf, -np.inf]])

    def test_original_hit_receives_zero_and_maximum_is_taken_over_every_rival(self):
        obs = capture()
        obs["logits"][0] = [1., 1., -2.]  # lowest ID wins
        obs["logits"][1] = [-.5, .2, 2.]
        out = fit.compile_fit(obs, 0, seed=13)
        self.assertEqual(out["info"]["gaps"][:3], [0., .5, .5])
        np.testing.assert_allclose(out["responses"], [0., 1.5, .75])
        self.assertEqual(out["bounds"][0, 0], 0.)
        np.testing.assert_allclose(obs["inputs"][:3] @ out["variants"]["span"],
                                   out["responses"], atol=1e-6)

    def test_projection_blocks_and_unit_stored_direction(self):
        obs = capture()
        obs["unembedding"] = np.array([[1., 3., 0.], [0., 1., 1.], [.2, 0., 1.]], np.float32).T
        obs["unembedding"].flags.writeable = False
        with patch.object(fit, "_BLOCK", 6):
            result = fit.compile_fit(obs, 0, seed=13)
        self.assertEqual(result["info"]["counts"]["projection_blocks"], 2)
        d = result["d"]
        self.assertEqual(d.dtype, np.float32)
        self.assertAlmostEqual(np.linalg.norm(d), 1., places=6)
        expected = obs["unembedding"].astype(float) @ (obs["gain"].astype(float)*d)
        np.testing.assert_allclose(result["projection"], expected, atol=1e-14)
        np.testing.assert_allclose(fit.project_ray(obs["unembedding"], obs["gain"], d), expected)
        self.assertEqual(result["projection"].dtype, np.float64)

    def test_duplicate_control_blocks_span_only(self):
        obs = capture()
        obs["inputs"][3] = obs["inputs"][0]
        out = fit.compile_fit(obs, 0, seed=41)
        self.assertEqual(out["info"]["status"], "partial")
        self.assertIsNotNone(out["variants"]["target"])
        self.assertIsNotNone(out["variants"]["mean"])
        self.assertIsNone(out["variants"]["span"])
        self.assertIsNone(out["variants"]["sham"])
        self.assertEqual(out["info"]["fits"]["span"]["status"], "incompatible")
        self.assertEqual(out["info"]["fits"]["sham"]["status"], "missing_span")
        self.assertEqual(out["info"]["counts"]["gaussian_draws"], 0)
        self.assertGreater(out["info"]["fits"]["span"]["max_residual64"], .1)

    def test_rank_loss_only_blocks_inconsistent_system(self):
        obs = capture()
        obs["inputs"][1] = obs["inputs"][0]
        obs["inputs"][1, 1] = 1e-13
        out = fit.compile_fit(obs, 0, seed=2)
        self.assertEqual(out["info"]["fits"]["target"]["rank"], 2)
        self.assertIsNotNone(out["variants"]["target"])
        obs["logits"][1, 1] = 2.
        bad = fit.compile_fit(obs, 0, seed=2)
        self.assertEqual(bad["info"]["status"], "no_fit")
        self.assertTrue(all(k is None for k in bad["variants"].values()))

    def test_unattainable_ray_keeps_all_rows_and_has_strict_json_diagnostics(self):
        for case in ("zero_direction", "unreachable", "zero_response"):
            obs = capture()
            if case == "zero_direction":
                obs["gain"][0] = 0.
            elif case == "unreachable":
                obs["unembedding"][1] = obs["unembedding"][0]
            else:
                obs["logits"][:3, 0] = 2.
            out = fit.compile_fit(obs, 0, seed=14)
            self.assertTrue(all(k is None for k in out["variants"].values()))
            self.assertEqual(out["info"]["status"], case)
            self.assertEqual(out["info"]["counts"]["svd_calls"], 0)
            self.assertEqual(len(out["info"]["bounds"]), 8)
            self.assertEqual(out["info"]["responses"], [0.]*3 if case == "zero_response"
                             else [None]*3)
            json.dumps(out["info"], allow_nan=False)

    def test_rounding_leakage_is_reported_without_adjustment(self):
        obs = capture()
        obs["inputs"][3, 0] = 1. + 2.**-23
        out = fit.compile_fit(obs, 0, seed=0)
        a = obs["inputs"].astype(float)
        k = out["variants"]["span"]
        info = out["info"]["fits"]["span"]
        self.assertGreater(info["max_residual32"], info["max_residual64"])
        np.testing.assert_array_equal(info["predicted_responses"], a @ k)
        self.assertAlmostEqual(info["max_residual32"],
                               max(abs(a @ k - np.r_[out["responses"], np.zeros(5)])))

    def test_closed_input_contract(self):
        for name, v in (("epsilon", 0), ("epsilon", float("nan")), ("gain", np.ones(3)),
                        ("residuals", np.zeros((8, 2), np.float32)),
                        ("logits", np.zeros((7, 3), np.float32)),
                        ("inputs", np.zeros((8, 0), np.float32))):
            with self.assertRaises(ValueError):
                fit.compile_fit(dict(capture(), **{name: v}), 0, seed=12)
        for i, seed in ((True, 1), (3, 1), (-1, 1), (0, -2), (0, True)):
            with self.assertRaises(ValueError):
                fit.compile_fit(capture(), i, seed=seed)
        obs = capture()
        obs["unembedding"][2, 0] = np.inf
        with self.assertRaises(ValueError):
            fit.compile_fit(obs, 0, seed=13)
