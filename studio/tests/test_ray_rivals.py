"""Synthetic geometry only. No model, tokenizer or trial data."""

import json
import unittest

import numpy as np

from wsp_studio.ray_rivals import solve


MISSES = [False] * 3


def intervals():
    return np.tile([-np.inf, np.inf], (8, 1))


def independent_2d(x, b):
    """Nearest origin, line projection or two-line vertex by explicit determinants."""
    lines = [(row, value) for row, pair in zip(x, b, strict=True) for value in pair]
    points = [np.zeros(2)]
    for i, (row, value) in enumerate(lines):
        a, c = row
        points.append(row * (value / (a*a + c*c)))
        for (u, v), rhs in lines[:i]:
            det = a*v - c*u
            if det:
                points.append(np.array([value*v - c*rhs, a*rhs - value*u]) / det)
    feasible = [k for k in points if np.all(x @ k >= b[:, 0] - 1e-12)
                and np.all(x @ k <= b[:, 1] + 1e-12)]
    return min(feasible, key=lambda k: k @ k)


class RayRivals(unittest.TestCase):
    def test_free_requires_all_rows_while_scalar_can_take_a_pair(self):
        x = np.eye(8, dtype=np.float32)
        b = intervals()
        b[:3, 0] = [1, 2, 3]
        original = x.copy(), b.copy()
        r = solve(x, b, MISSES)
        np.testing.assert_array_equal(x, original[0])
        np.testing.assert_array_equal(b, original[1])
        np.testing.assert_array_equal(r["variants"]["free"], [1, 2, 3, 0, 0, 0, 0, 0])
        self.assertIsNone(r["variants"]["anchor"])
        self.assertEqual(r["info"]["anchor"]["status"], "no_feasible_scale")
        np.testing.assert_array_equal(r["variants"]["average"], [2, 2, 2, 0, 0, 0, 0, 0])
        self.assertEqual(r["info"]["average"]["violated_rows"], [2])
        self.assertEqual(r["info"]["average"]["required_violations"], [])
        self.assertEqual(r["info"]["cost"]["scalar_pairs"], 6)
        self.assertEqual(r["info"], json.loads(json.dumps(r["info"], allow_nan=False)))

    def test_closed_control_boundary_and_dependent_rows(self):
        x = np.array([[1, 1]] * 3 + [[1, 0], [0, 1]] + [[0, 0]] * 3)
        b = intervals()
        b[:3, 0] = 2
        b[3, 1] = .5
        b[4, 0] = 0
        r = solve(x, b, MISSES)
        np.testing.assert_allclose(r["variants"]["free"], [.5, 1.5])
        self.assertEqual(r["info"]["rank"], 2)
        self.assertGreater(r["info"]["cost"]["dependent_faces"], 0)
        self.assertIsNone(r["variants"]["average"])
        self.assertIsNone(r["variants"]["anchor"])

    def test_first_missed_anchor_and_negative_control_response(self):
        x = np.array([[-1], [1], [1], [-2], [0], [0], [0], [0]])
        b = intervals()
        b[:4, 0] = [-3, 1, 3, -6]
        r = solve(x, b, [True, False, False])
        for k in r["variants"].values():
            np.testing.assert_array_equal(k, [3])
        self.assertEqual(r["info"]["anchor"]["scale"], 3)
        b[0, 0] = -2
        self.assertTrue(all(k is None for k in solve(x, b, [True, False, False])["variants"].values()))

    def test_signed_exposures_and_nonnegative_ray(self):
        x = np.array([[-1], [1], [1], [0], [0], [0], [0], [0]])
        b = intervals()
        b[0, 1], b[1:3, 0] = -2, 2
        r = solve(x, b, MISSES)
        np.testing.assert_array_equal(r["variants"]["free"], [2])
        np.testing.assert_array_equal(r["variants"]["average"], [2])
        self.assertIsNone(r["variants"]["anchor"])

    def test_empty_optional_rows_and_required_controls(self):
        x = np.ones((8, 1))
        for empty in ([np.inf, -np.inf], [2, 1], [np.inf, np.inf], [-np.inf, -np.inf]):
            b = intervals()
            b[0] = empty
            b[1:3, 0] = [1, 2]
            result = solve(x, b, MISSES)
            self.assertEqual(result["info"]["empty_rows"], [0])
            self.assertEqual(result["info"]["free"]["status"], "empty_bounds")
            np.testing.assert_array_equal(result["variants"]["anchor"], [2])
            b[7] = empty
            held = solve(x, b, MISSES)
            self.assertTrue(all(k is None for k in held["variants"].values()))
            self.assertEqual(held["info"]["cost"]["qr"], 0)

    def test_duplicate_target_control_and_zero_inputs(self):
        b = intervals()
        b[:3, 0] = 1
        b[6, 1] = 0
        for x in (np.ones((8, 12)), np.zeros((8, 4))):
            r = solve(x, b, MISSES)
            self.assertTrue(all(k is None for k in r["variants"].values()))
            self.assertEqual(r["info"]["free"]["status"], "no_feasible_face")
        self.assertEqual(r["info"]["average"]["status"], "zero_direction")
        r = solve(np.eye(8), intervals(), [True, True, False])
        self.assertEqual(r["info"]["free"]["status"], "zero_key")
        self.assertEqual(r["info"]["anchor"]["status"], "insufficient_misses")

    def test_rounding_is_disclosed_not_silently_corrected(self):
        b = intervals()
        b[:3] = 1 + 2.**-25
        r = solve(np.ones((8, 1)), b, MISSES)
        for name, key in r["variants"].items():
            self.assertEqual(key.dtype, np.float32)
            np.testing.assert_array_equal(key, [1.])
            self.assertEqual(r["info"][name]["violated_rows"], [0, 1, 2])
        self.assertEqual(r["info"]["free"]["required_violations"], [0, 1, 2])
        self.assertEqual(r["info"]["anchor"]["required_violations"], [0, 1])

    def test_solve_is_reduced_and_grouped(self):
        x = np.zeros((8, 4096), np.float32)
        x[:, :8] = np.eye(8)
        b = np.tile([-1., 4.], (8, 1))
        b[:3, 0] = [1., 2., 3.]
        r = solve(x, b, MISSES)
        cost = r["info"]["cost"]
        self.assertEqual(cost["faces"], 3**8)
        self.assertEqual(cost["constraint_rows"], 8 * 3**8)
        self.assertEqual(cost["lstsq"], 2**8 - 1)
        self.assertEqual(cost["right_hand_sides"], 3**8 - 1)
        self.assertEqual(cost["lifts"], 1)
        np.testing.assert_array_equal(r["variants"]["free"][:8], [1, 2, 3, 0, 0, 0, 0, 0])
        self.assertFalse(r["variants"]["free"][8:].any())

    def test_nearly_dependent_rows(self):
        x = np.zeros((8, 2))
        x[0] = [1, 0]
        x[1:3] = [1, 1e-7]
        b = intervals()
        b[0] = 1
        b[1:3, 0] = 1 + 1e-7
        r = solve(x, b, MISSES)
        np.testing.assert_allclose(r["variants"]["free"], [1, 1], atol=1e-6)

    def test_against_independent_planar_vertices(self):
        x = np.array([[1, 2], [3, -1], [2, 3], [-2, 1], [1, 4], [1, -1], [4, 1], [0, -1.]])
        for inside in ([1.5, -.25], [-.5, 2], [-2, -3], [4, 1]):
            center = x @ inside
            b = np.column_stack((center - .3, center + .7))
            r = solve(x, b, MISSES)
            np.testing.assert_allclose(r["variants"]["free"], independent_2d(x, b), atol=1e-6)

    def test_distant_inactive_faces_do_not_hide_a_small_solution(self):
        b = intervals()
        b[:3, 0] = 1
        b[:3, 1] = 1e200
        r = solve(np.ones((8, 1)), b, MISSES)
        for key in r["variants"].values():
            np.testing.assert_array_equal(key, [1])

    def test_numerical_failure_and_validation(self):
        b = intervals()
        b[:3, 0] = 1e40
        r = solve(np.ones((8, 1)), b, MISSES)
        self.assertTrue(all(k is None for k in r["variants"].values()))
        self.assertEqual(r["info"]["cost"]["numerical_failures"], 3)
        json.dumps(r["info"], allow_nan=False)
        for x, bounds, hits in ((np.eye(7), b, MISSES), (np.eye(8), b, [0, 0, 0]),
                                (np.eye(8), b[:7], MISSES), (np.eye(8), b, [True]),
                                (np.full((8, 3), np.nan), b, MISSES),
                                (np.eye(8), np.full((8, 2), np.nan), MISSES)):
            with self.assertRaises(ValueError):
                solve(x, bounds, hits)


if __name__ == "__main__":
    unittest.main()
