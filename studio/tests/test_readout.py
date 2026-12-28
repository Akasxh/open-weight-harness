"""Strict affine readout checks on synthetic, local fixtures."""

from copy import deepcopy
from fractions import Fraction
from itertools import product
import json
import math
import sys
import unittest

from wsp_studio.readout import analyze


class Readout(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(id="fix", group="target", base=[0, 1], delta=[2, 0]),
            dict(id="keep", group="control", base=[0, 1], delta=[2, 0]),
        ]
        self.expected = {"fix": dict(group="target", gold=0), "keep": dict(group="control", gold=1)}

    @staticmethod
    def one(base, delta, **kwargs):
        return analyze([dict(id="a", group="G", base=base, delta=delta)],
                       expected={"a": dict(group="G", gold=0)}, **kwargs)

    def test_touching_bounds_witnesses_and_accounting(self):
        result = analyze(self.rows, expected=self.expected)
        self.assertEqual(result["joint"], dict(feasible=False, suggestion=None, blocked=None,
                         lower=dict(id="fix", competitor=1, at="1/2"),
                         upper=dict(id="keep", competitor=0, at="1/2")))
        self.assertTrue(all(v["feasible"] for v in result["intervals"].values()))
        self.assertEqual(result["counts"]["total"], dict(n=2, before_correct=1, after_correct=1,
                         fixed=1, lost=1, kept=0, missed=0, invalid=0))
        self.assertEqual(result["counts"]["groups"]["target"]["fixed"], 1)
        self.assertEqual(result["counts"]["groups"]["control"]["lost"], 1)
        tie = analyze(self.rows, expected=self.expected, alpha=Fraction(1, 2))
        self.assertEqual(tie["counts"]["total"]["after_correct"], 0)
        for key, j in (("fix", 1), ("keep", 0)):
            self.assertEqual(tie["intervals"][key]["after"], dict(outcome="tie", competitor=j))

    def test_optional_rows_still_count_and_order_is_irrelevant(self):
        originals = deepcopy((self.rows, self.expected))
        result = analyze(self.rows, expected=self.expected, required=["fix"])
        choice = Fraction(result["joint"]["suggestion"])
        self.assertGreater(choice, Fraction(1, 2))
        rerun = analyze(self.rows[::-1], expected=self.expected, required=["fix"], alpha=choice)
        self.assertEqual(result["pairs"], rerun["pairs"])
        self.assertEqual(rerun["counts"]["total"]["lost"], 1)
        self.assertEqual(rerun["required"], ["fix"])
        self.assertEqual(json.loads(json.dumps(rerun, allow_nan=False)), rerun)
        self.assertEqual((self.rows, self.expected), originals)

    def test_joint_overlap_and_equal_witnesses(self):
        a, b = self.rows
        rows = [dict(a, id="also"), dict(b, base=[0, 3]), a]
        expected = dict(self.expected, also=self.expected["fix"])
        result = analyze(rows, expected=expected)
        self.assertEqual(result["joint"]["lower"]["id"], "also")
        self.assertEqual(result["joint"]["upper"]["id"], "keep")
        self.assertEqual(result["joint"]["suggestion"], "1")
        self.assertEqual(result["counts"]["total"]["after_correct"], 3)
        self.assertEqual(result, analyze(rows[::-1], expected=dict(reversed(expected.items()))))

    def test_competitors_can_conflict_within_a_single_row(self):
        result = self.one([0, 1, -1], [0, -1, 2])
        joint = result["joint"]
        self.assertFalse(joint["feasible"])
        self.assertEqual(joint["lower"], dict(id="a", competitor=1, at="1"))
        self.assertEqual(joint["upper"], dict(id="a", competitor=2, at="1/2"))
        self.assertEqual(result["intervals"]["a"]["after"], dict(outcome="loss", competitor=2))

    def test_parallel_logits_and_unbounded_edges(self):
        for offset, status in [(0, "tie"), (1, "loss")]:
            joint = self.one([0, offset], [2, 2])["joint"]
            self.assertFalse(joint["feasible"])
            self.assertEqual(joint["blocked"], dict(id="a", competitor=1, outcome=status))
        free = self.one([3, 2], [2, 2])["joint"]
        self.assertEqual(free, dict(feasible=True, lower=None, upper=None, blocked=None, suggestion="0"))
        self.assertLess(Fraction(self.one([0, 1], [-1, 0])["joint"]["suggestion"]), -1)
        self.assertGreater(Fraction(self.one([0, 0], [1, 0])["joint"]["suggestion"]), 0)

    def test_exact_solution_can_be_unrepresentable_as_a_float(self):
        base = [0, 1, -math.nextafter(1, math.inf)]
        delta = [0, -1, 1]
        q = Fraction(self.one(base, delta)["joint"]["suggestion"])
        self.assertEqual(q, 1 + Fraction(1, 2**53))
        self.assertTrue(self.one(base, delta, alpha=q)["pairs"][0]["after"])
        self.assertFalse(self.one(base, delta, alpha=float(q))["pairs"][0]["after"])
        f = sys.float_info.max
        joint = self.one([f, -f], [-f, f])["joint"]
        self.assertEqual(joint["upper"]["at"], "1")

    def test_direct_scores_and_interval_membership_agree(self):
        # These integer constraints have all possible crossings at -1, 0 or 1.
        scales = [Fraction(i, 2) for i in range(-4, 5)]
        for b, c, x, y in product((-1, 0, 1), repeat=4):
            base, delta = [0, b, c], [0, x, y]
            joint = self.one(base, delta)["joint"]
            direct = [0 > max(b + a*x, c + a*y) for a in scales]
            self.assertEqual(any(direct), joint["feasible"])
            if joint["feasible"]:
                a = Fraction(joint["suggestion"])
                self.assertGreater(0, max(b + a*x, c + a*y))
            for a, won in zip(scales, direct, strict=True):
                lo, hi = joint["lower"], joint["upper"]
                self.assertEqual(bool(joint["blocked"] is None and
                                      (lo is None or a > Fraction(lo["at"])) and
                                      (hi is None or a < Fraction(hi["at"]))), won)
                self.assertEqual(self.one(base, delta, alpha=a)["pairs"][0]["after"], won)

    def test_substitution_missing_rows_duplicate_ids_or_unknown_required(self):
        a, b = self.rows
        for rows in ([a], [a, a], [a, dict(b, id="other")],
                     [dict(a, group="control"), dict(b, group="target")],
                     [dict(a, gold=1), b], [dict(a, id=1), b]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                analyze(rows, expected=self.expected)
        for required in ([], ["fix", "fix"], ["other"], ["fix", []], "fix"):
            with self.subTest(required=required), self.assertRaises(ValueError):
                analyze(self.rows, expected=self.expected, required=required)

    def test_input_domain_and_class_alignment(self):
        for value in (math.nan, math.inf, -math.inf, True, "1", 2**53, None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.one([0, value], [1, 1])
            with self.subTest(alpha=value), self.assertRaises(ValueError):
                self.one([0, 1], [1, 1], alpha=value)
        for base, delta in (([0], [1]), ([1, 0], [2]), ([0]*257, [1]*257)):
            with self.assertRaises(ValueError):
                self.one(base, delta)
        with self.assertRaises(ValueError):
            analyze([self.rows[0], dict(self.rows[1], base=[0, 1, 2], delta=[0, 1, 2])],
                    expected=self.expected)
        for gold in (-1, 2, True, 0.0):
            with self.assertRaises(ValueError):
                analyze(self.rows, expected=dict(self.expected, fix=dict(group="target", gold=gold)))


if __name__ == "__main__":
    unittest.main()
