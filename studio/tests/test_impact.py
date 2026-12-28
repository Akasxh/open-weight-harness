import json
import unittest

import numpy as np
from wsp_studio.impact import compare, facts


class ImpactTest(unittest.TestCase):
    def test_flat_net_hides_loss_and_wrong_class_change(self):
        ids = ["first", "second", "third"]
        before = [[3, 2, 1], [1, 4, 0], [4, 1, 2]]
        after = [[0, 3, 2], [3, 1, 0], [0, 2, 3]]
        r = compare(before, after, [0, 0, 2], ids, after_ids=ids[::-1])
        self.assertEqual((r["before_correct"], r["after_correct"]), (1, 1))
        self.assertEqual(r["losses"], ["first"])
        self.assertEqual(r["gains"], ["second"])
        self.assertEqual(r["wrong_to_wrong"], ["third"])
        self.assertEqual(r["changed"], ids)
        self.assertIs(r["hidden"], True)
        self.assertEqual(json.loads(json.dumps(r, allow_nan=False)), r)

    def test_tie_can_cost_a_correct_decision(self):
        r = compare([[9, 0]], [[4, 4]], [0], [7], after_ids=[7])
        self.assertEqual(r["losses"], [7])
        self.assertEqual(r["changed"], [])
        self.assertEqual(r["after"]["ties"], [True])
        self.assertEqual(r["after"]["margins"], [0])
        self.assertIs(r["hidden"], False)

    def test_more_than_two_classes_and_negative_scores(self):
        r = facts([[-10, -5, -2, -7], [0, 0, -1, 0]], [2, 2])
        self.assertEqual(r, dict(winners=[2, 0], margins=[3, -1], hits=[True, False], ties=[False, True]))

    def test_no_implicit_drops(self):
        values = [[3, 2], [1, 4]]
        for ids in [[1], [1, 1], [1, 3], [1, True], [1, []], [1," "]]:
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                compare(values, values, [0, 1], [1,2], after_ids=ids)
        with self.assertRaises(ValueError):
            compare(values, [[1,2,3]]*2, [0,1], [1,2], after_ids=[1,2])

    def test_invalid_scores_or_classes(self):
        for value in [[[np.nan, 0]], [[np.inf, 1]], [[1]], [[1+0j, -1]],
                      [[1e308, -1e308]], [[2**53+1, 0]], [1, 2]]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                facts(value, [0])
        for labels in [[-1], [2], [np.uint64(2**64-1)], [], [False], [.1]]:
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                facts([[0, 1]], labels)

    def test_agreement_with_scalar_rules(self):
        rng = np.random.default_rng(10)
        a,b = rng.integers(-2, 3, size=(2, 67, 8))
        y = rng.integers(0, 8, size=67)
        p = rng.permutation(67)
        r = compare(a,b[p],y,np.arange(67),after_ids=p)
        self.assertEqual(r["ids"], list(range(67)))
        json.dumps(r, allow_nan=False)
        right = lambda row, c: all(row[c]>v for i,v in enumerate(row) if i!=c)
        for key, truth in (("before", a), ("after", b)):
            self.assertEqual(r[key]["hits"], [right(row, c) for row, c in zip(truth, y)])
        self.assertEqual(r["after_correct"] - r["before_correct"], len(r["gains"]) - len(r["losses"]))
