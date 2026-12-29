"""Portable head ranking checks. Synthetic arrays and a mock probe only."""

from copy import deepcopy
import json
import math
import unittest
from unittest.mock import Mock, patch

import numpy as np

from wsp_studio import head_rank as hr


def pairs(n):
    out = []
    for i in range(n):
        short = [i, 1, 2, 3, 4, 5, 6, 7]
        long = short + [150] + [14] * (i % 3) + [6, 7]
        out.append((dict(tokens=short, target=150, source=None),
                    dict(tokens=long, target=150, source=8)))
    return out


def observations():
    return [np.array(x, dtype=np.float64) for x in (
        [[[1, 3], [4, 0]], [[5, 1], [2, -1]]],
        [[[3, 1], [1, 0]], [[-3, -1], [-1, 0]]],
        [[[1, .5], [0, 0]], [[0, .5], [.5, .5]]],
        [[[0, 2], [2, 3]], [[10, 2], [2, 3]]],
        [[4, 1], [2, 2]],
    )]


class Ranking(unittest.TestCase):
    def test_hand_scores_and_fixed_calibration(self):
        xs = observations()
        copy = deepcopy(xs)
        nominees, maps = hr.rank(*xs)
        self.assertEqual(maps, dict(gradient=[[0, 1], [2, -.5]], attention=[[.5, .5], [.25, .25]],
                                    activation=[[5, 2], [2, 3]], weight=[[4, 1], [2, 2]],
                                    product=[[0, 1], [1, 1.5]]))
        for a, b in zip(xs, copy, strict=True):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(tuple(nominees), ("gradient", "attention", "activation", "weight", "fixed", "product"))
        self.assertEqual(nominees["fixed"], dict(layer=0, head=0, score=None, ties=1,
                         calibration=dict(first_abs=3., repeat=3., selective=0.)))
        self.assertEqual(nominees["gradient"], dict(layer=1, head=0, score=2., ties=1,
                         calibration=dict(first_abs=1., repeat=3., selective=2.)))
        self.assertEqual(nominees["product"], dict(layer=1, head=1, score=1.5, ties=1,
                         calibration=dict(first_abs=0., repeat=-.5, selective=-.5)))
        self.assertEqual((nominees["attention"]["head"], nominees["attention"]["ties"]), (0, 2))
        json.dumps([nominees, maps], allow_nan=False)

    def test_non_gradient_nominations_ignore_signed_diagnostics(self):
        xs = observations()
        altered = [-10 * xs[0], xs[1] * 20, *xs[2:]]
        before = hr.rank(*xs)[0]
        after = hr.rank(*altered)[0]
        for key in hr.POLICIES[1:]:
            for field in ("score", "layer", "head", "ties"):
                self.assertEqual(before[key][field], after[key][field])
        self.assertNotEqual(before["product"]["calibration"], after["product"]["calibration"])

    def test_generalized_size_and_ties(self):
        for n in (1, 128):
            x = np.zeros((n, 2, 3))
            picks, _ = hr.rank(x, x, x, x, x[0])
            for method in hr.POLICIES:
                self.assertEqual((picks[method]["layer"], picks[method]["head"]), (0, 0))
                self.assertEqual(picks[method]["ties"], 1 if method == "fixed" else 6)

    def test_invalid_shape_type_domain_and_nonfinite(self):
        for n in (0, 129):
            x = np.zeros((n, 2, 3))
            with self.subTest(rows=n), self.assertRaises(ValueError):
                hr.rank(x, x, x, x, np.zeros((2, 3)))
        for index, replacement in (
            (0, np.ones((2, 2))),
            (1, np.zeros((2, 1, 2))), (2, np.ones((2, 2, 2), dtype=bool)),
            (2, np.ones((2, 2, 2)) * 1.01), (3, np.full((2, 2, 2), -1.)),
            (4, np.zeros((2, 0))), (4, np.ones((2, 2), dtype=complex)), (4, np.full((2, 2), -1.)),
        ):
            xs = observations()
            xs[index] = replacement
            with self.assertRaises(ValueError):
                hr.rank(*xs)
        for i in range(5):
            xs = observations()
            xs[i].flat[0] = np.inf
            with self.assertRaises(ValueError):
                hr.rank(*xs)


class Collection(unittest.TestCase):
    def setUp(self):
        self.model = object()
        self.info = dict(vocab=256, head_dim=16, layers=2, query_heads=3, architecture="qwen2")
        self.enterContext(patch.object(hr.head_probe, "layout", return_value=self.info))
        self.probe = self.enterContext(patch.object(hr.head_probe, "probe", side_effect=self.measure))
        self.debit = Mock()

    def measure(self, model, batch, *, gradients, charge):
        self.assertIs(model, self.model)
        self.assertIs(gradients, True)
        self.assertIs(charge, self.debit)
        charge("backbone", len(batch), len(batch)*64)
        items = []
        for row in batch:
            j = row["tokens"][0] + 1
            source = row["source"]
            value = j * 2 if source is not None else -j
            items.append(dict(logp=-float(j), top1=j,
                              grad_activation=np.full((2, 3), value).tolist(),
                              activation_norm=np.full((2, 3), j * math.sqrt(16*len(row["tokens"]))).tolist(),
                              source_attention=None if source is None else [[.4, .1, .9], [.2, .3, .5]]))
        return dict(rows=items, weight_norm=[[3., 1., 2.], [1., 1., 1.]])

    def test_interleaved_order_charge_and_repeat_rms(self):
        rows = pairs(5)
        original = deepcopy(rows)
        result = hr.collect(self.model, rows, charge=self.debit)
        self.assertEqual(rows, original)
        self.assertEqual([a.args[1] for a in self.probe.call_args_list],
                         [[*rows[0], *rows[1]], [*rows[2], *rows[3]], list(rows[4])])
        self.assertEqual([c.args for c in self.debit.call_args_list],
                         [("backbone", 4, 256), ("backbone", 4, 256), ("backbone", 2, 128)])
        self.assertEqual(set(result), {"inputs", "nominees", "maps", "rows"})
        self.assertEqual(result["rows"], [dict(logp=-float(j), top1=j) for j in range(1, 6)
                                          for _ in range(2)])
        repeat, first, attention, rms, weight = result["inputs"]
        self.assertTrue(all(x.dtype == np.float64 for x in result["inputs"]))
        for j in range(1, 6):
            np.testing.assert_array_equal(repeat[j-1], 2*j)
            np.testing.assert_array_equal(first[j-1], -j)
            np.testing.assert_allclose(rms[j-1], j, rtol=1e-15)
            np.testing.assert_array_equal(attention[j-1], [[.4, .1, .9], [.2, .3, .5]])
        self.assertEqual(weight.shape, (2, 3))
        self.assertEqual(hr.rank(*result["inputs"]), (result["nominees"], result["maps"]))

    def test_pair_validation_before_dispatch(self):
        self.assertIsNone(hr.validate(pairs(128)))
        for candidate in ([], pairs(129), [list(pairs(1)[0])], pairs(1)*2):
            with self.assertRaises(ValueError):
                hr.validate(candidate)
        for field, value, index in (
            ("source", 0, 0), ("source", None, 1), ("source", 7, 1), ("source", 8., 1),
            ("target", 151, 1), ("target", True, 0), ("tokens", [0]*7, 0),
            ("tokens", [0]*65, 1), ("tokens", [True]*10, 1),
        ):
            candidate = pairs(3)
            candidate[-1][index][field] = value
            with self.assertRaises(ValueError):
                hr.collect(self.model, candidate, charge=self.debit)
        for pos, value in ((-1, 41), (0, 41), (0, 150), (8, 12), (9, 150), (9, -1)):
            candidate = pairs(3)
            candidate[-1][1]["tokens"][pos] = value
            with self.assertRaises(ValueError):
                hr.validate(candidate)
        candidate = pairs(3)
        candidate[-1][0]["tokens"][0] = candidate[-1][1]["tokens"][0] = 256
        with self.assertRaises(ValueError):
            hr.collect(self.model, candidate, charge=self.debit)
        self.probe.assert_not_called()
        self.debit.assert_not_called()

    def test_failed_probe_or_changed_norm_aborts_without_retry(self):
        rows = pairs(5)
        a = self.measure(self.model, list(rows[0]+rows[1]), gradients=True, charge=self.debit)
        b = self.measure(self.model, list(rows[2]+rows[3]), gradients=True, charge=self.debit)
        b["weight_norm"][0][0] += 1
        for failure, exception in ((RuntimeError("lost reply"), RuntimeError), (b, ValueError)):
            self.probe.reset_mock()
            self.probe.side_effect = [a, failure]
            with self.assertRaises(exception):
                hr.collect(self.model, rows, charge=self.debit)
            self.assertEqual(self.probe.call_count, 2)

    def test_reject_malformed_probe_evidence(self):
        rows = pairs(1)
        for field, value in (("source_attention", None), ("activation_norm", [[3.]]),
                             ("grad_activation", [[float("nan")]*3]*2), ("top1", 256), ("logp", 1.)):
            response = self.measure(self.model, list(rows[0]), gradients=True, charge=self.debit)
            response["rows"][1][field] = value
            self.probe.side_effect = [response]
            with self.assertRaises(ValueError):
                hr.collect(self.model, rows, charge=self.debit)


if __name__ == "__main__":
    unittest.main()
