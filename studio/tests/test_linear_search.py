"""Synthetic affine regions and end-to-end sparse edit checks."""

from copy import deepcopy
from fractions import Fraction
import json
import unittest
from unittest.mock import patch

import numpy as np

from wsp_studio import linear_search as ls


def task(weight, targets, protected):
    rows = [dict(id=g + str(i), group=g, x=x, y=y)
            for g, examples in (("target", targets), ("protected", protected))
            for i, (x, y) in enumerate(examples)]
    return dict(version=1, weight=weight, rows=rows)


def solve(*planes):
    exact = [(Fraction(a), Fraction(b), Fraction(rhs), strict) for a, b, rhs, strict in planes]
    return ls._solve(exact, dict(projected_constraints=0))


class LinearSearchTests(unittest.TestCase):
    def test_empty_zero_and_strict_projected_bounds(self):
        self.assertEqual(solve(), (0, 0))
        self.assertIsNone(solve((0, 0, 0, True)))
        self.assertIsNone(solve((0, 0, 1, False)))
        self.assertEqual(solve((0, 0, 0, False)), (0, 0))
        # v > u and v <= -u force u < 0, with an open projected endpoint.
        bounds = ((-1, 1, 0, True), (-1, -1, 0, False))
        self.assertIsNone(solve(*bounds, (1, 0, 0, False)))
        u, v = solve(*bounds, (7, 0, -1, False))
        self.assertEqual((u, v), (Fraction(-1, 14), 0))

    def test_single_point_requires_all_closed_bounds(self):
        # 3u = 1 and v = 2u + 1.
        planes = [(3, 0, 1), (-3, 0, -1), (-2, 1, 1), (2, -1, -1)]
        self.assertEqual(solve(*(p + (False,) for p in planes)),
                         (Fraction(1, 3), Fraction(5, 3)))
        for j in range(len(planes)):
            self.assertIsNone(solve(*(p + (i == j,) for i, p in enumerate(planes))))

    def test_protected_alias_vetoes_an_aggregate_tie(self):
        obj = task([[0, 0]], [([1], 1)], [([1], 0), ([1], 1)])
        result = ls.search(obj)
        self.assertEqual(result["status"], "abstained")
        self.assertEqual(result["edits"], [])
        self.assertEqual(result["predictions"], dict(target0=0, protected0=0, protected1=0))
        self.assertEqual((result["target"], result["protected"]), (0, 1))

    def test_weak_tie_only_solution_and_absolute_replacement(self):
        # Class zero must win both signs of the feature, requiring equal weights.
        obj = task([[4, 7]], [([1], 0)], [([-1], 0)])
        result = ls.search(obj, cells=1)
        self.assertEqual(result["edits"], [[0, 0, 7.0]])
        self.assertEqual(result["predictions"], dict(target0=0, protected0=0))
        self.assertEqual(result["status"], "proposed")

    def test_two_cells_strict_ternary_and_costs(self):
        obj = task([[0, 0, 0], [0, 0, 0]],
                   [([1, 0], 2), ([0, 1], 1), ([1, 1], 1)],
                   [([-1, 0], 0), ([0, -1], 0), ([0, 0], 0), ([-1, -1], 0), ([0, 0], 1)])
        original = deepcopy(obj)
        self.assertEqual(ls.search(obj, cells=0)["target"], 0)
        self.assertEqual(ls.search(obj, cells=1)["target"], 2)
        result = ls.search(obj)
        self.assertEqual((result["target"], result["protected"]), (3, 4))
        self.assertEqual(result["edits"], [[0, 2, 1.0], [1, 1, 1.0]])
        w = np.array(obj["weight"], dtype=np.float64)
        for i, j, value in result["edits"]:
            w[i, j] = value
        x = np.array([r["x"] for r in obj["rows"]], dtype=np.float64)
        self.assertEqual(list(result["predictions"].values()), (x @ w).argmax(axis=1).tolist())
        self.assertEqual(obj, original)
        self.assertEqual(ls.search(obj), json.loads(json.dumps(result, allow_nan=False)))
        cost = result["cost"]
        self.assertEqual((cost["supports"], cost["subsets"], cost["systems"]), (22, 8, 176))
        self.assertEqual(cost["constraint_rows"], 22 * (4 * 8 + 3 * 4))
        self.assertEqual(cost["constraints"], 2 * cost["constraint_rows"])
        self.assertGreater(cost["projected_constraints"], 0)
        self.assertGreater(cost["cache_hits"], 0)
        self.assertEqual(cost["logical_rows"], 8 * (1 + cost["feasible_systems"]))
        self.assertEqual(cost["logical_rows"], cost["verified_rows"] + 8 * cost["cache_hits"])
        self.assertEqual(cost["physical_rows"], 2 * cost["verified_rows"])
        self.assertEqual(cost["numpy_rows"], cost["fsum_rows"])

    def test_target_subset_can_trade_one_hit_for_two(self):
        obj = task([[1, 0]], [([1], 0), ([1], 1), ([1], 1)], [([0], 1)])
        result = ls.search(obj)
        self.assertEqual(result["target"], 2)
        self.assertEqual(result["predictions"]["target0"], 1)
        self.assertEqual(result["protected"], 0)

    def test_parent_already_optimal_and_zero_budget(self):
        obj = task([[1, 0]], [([1], 0)], [([0], 0)])
        self.assertEqual(ls.search(obj)["edits"], [])
        result = ls.search(obj, cells=0)
        self.assertEqual(result["cost"]["verified_rows"], 2)
        self.assertEqual(result["cost"]["cache_hits"], 2)
        for invalid in (-1, 3, True):
            with self.assertRaises(ValueError):
                ls.search(obj, cells=invalid)
        obj["rows"][1]["id"] = "target0"
        with self.assertRaises(ValueError):
            ls.search(obj)

    def test_bad_parent_grade_and_bad_trial_are_charged(self):
        # Finite logits but an overflowing gold margin.
        bad = task([[1e308, -1e308]], [([1], 1)], [([0], 0)])
        result = ls.search(bad)
        self.assertEqual(result["status"], "invalid_parent")
        self.assertEqual(result["predictions"], {})
        self.assertEqual(result["cost"]["numeric_failures"], 1)
        self.assertEqual(result["cost"]["physical_rows"], 2)
        # One feasible candidate overflows. Another is verified on both rows.
        obj = task([[1, 0]], [([1], 1)], [([1e308], 1)])
        result = ls.search(obj)
        self.assertEqual(result["target"], 1)
        self.assertGreater(result["cost"]["numeric_failures"], 0)
        self.assertGreater(result["cost"]["numpy_rows"], result["cost"]["verified_rows"])

    def test_disputed_trial_is_not_accepted(self):
        obj = task([[0, 0]], [([1], 1)], [([0], 0)])
        score = ls._score

        def disputed(parent, w):
            result = score(parent, w)
            if not np.array_equal(w, parent.weight):
                result.predictions["protected0"] = 1
            return result

        with patch.object(ls, "_score", disputed):
            result = ls.search(obj)
        self.assertEqual(result["status"], "abstained")
        self.assertEqual(result["cost"]["verified_rows"], 2)
        self.assertGreater(result["cost"]["disagreements"], 0)

    def test_rounded_witness_can_fail_without_proving_impossibility(self):
        # A unit step rounds to the parent. Larger representable steps exist.
        obj = task([[1e30, 1e30]], [([1], 1)], [([0], 0)])
        result = ls.search(obj)
        self.assertEqual(result["status"], "abstained")
        self.assertGreater(result["cost"]["rounding_failures"], 0)
        self.assertEqual(result["edits"], [])


if __name__ == "__main__":
    unittest.main()
