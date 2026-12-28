"""Synthetic-only checks of the fixed replacement menu and its work accounting."""

import json
import math
import unittest
from unittest.mock import patch

import numpy as np

from wsp_studio import retain_heads as rh


def empty(d):
    return [], np.empty((0, d)), np.empty(0, dtype=np.int64)


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def reference(x, labels, penalty):
    d = x.shape[1]
    design = np.vstack((x, math.sqrt(penalty) * np.eye(d)))
    target = np.vstack((np.eye(4)[labels], np.zeros((d, 4))))
    return np.linalg.lstsq(design, target, rcond=None)[0]


class HeadTests(unittest.TestCase):
    def setUp(self):
        self.base = (["alpha", "beta", "gamma", "delta"],
                     np.array([[3, 4], [0, 2], [-1, 0], [5, -2]], dtype=np.float32),
                     np.array([1, 2, 3, 0], dtype=np.int32))
        self.keep = (["epsilon", "zeta"], np.array([[8., 4.], [7., 3.]]), np.array([2, 2]))
        self.query = np.random.default_rng(11).normal(size=(41, 2))

    def test_dense_heads_match_independent_augmented_fits_and_do_not_mutate(self):
        for batch in (self.base, self.keep):
            for array in batch[1:]:
                array.flags.writeable = False
        heads = rh.fit(self.base, self.keep)
        self.assertEqual(tuple(heads), ("rollback", "direct", "half", "regularized", "lexical", "neighbor"))
        self.assertEqual(len({h.digest for h in heads.values()}), 6)
        for h in heads.values():
            self.assertRegex(h.digest, "^[0-9a-f]{64}$")
        x = unit(np.vstack((self.base[1], self.keep[1])))
        y = np.concatenate((self.base[2], self.keep[2]))
        rollback = reference(x[:4], y[:4], 1.)
        direct = reference(x, y, 1.)
        weights = dict(rollback=rollback, direct=direct, half=(direct+rollback)/2,
                       regularized=reference(x, y, 4.))
        for name, w in weights.items():
            np.testing.assert_allclose(heads[name]._weight, w, atol=1e-13)
            actual = heads[name].predict(["x"] * len(self.query), self.query)
            self.assertEqual(actual.dtype, np.int64)
            np.testing.assert_array_equal(actual, (unit(self.query) @ w).argmax(axis=1))

    def test_exact_shared_fit_cost_and_direct_only_path(self):
        with patch.object(np.linalg, "solve", wraps=np.linalg.solve) as solve:
            heads = rh.fit(self.base, self.keep)
        self.assertEqual(sorted(c.args[0].shape[0] for c in solve.call_args_list), [4, 6, 6, 6])
        cost = rh.fit_cost(heads)
        self.assertEqual(cost, dict(solves=4, fit_rows=22, hidden_rows=6,
                                    dense_kernel_entries=52, lexical_rows=6,
                                    lexical_kernel_entries=36, half_cells=8, neighbor_rows=6))
        json.dumps(cost, allow_nan=False)
        self.assertEqual(rh.fit_cost([heads["half"], heads["direct"], heads["rollback"]]),
                         heads["half"].cost)
        self.assertEqual(rh.fit_cost([heads["neighbor"], heads["lexical"]])["lexical_rows"], 6)
        with patch.object(rh._Lexicon, "build", side_effect=AssertionError("unexpected text fit")), \
                patch.object(np.linalg, "solve", wraps=np.linalg.solve) as solve:
            single = rh.direct(self.base, self.keep)
        solve.assert_called_once()
        self.assertEqual(single.digest, heads["direct"].digest)
        self.assertEqual(single.cost, heads["direct"].cost)
        self.assertEqual(single.cost["fit_rows"], 6)
        self.assertEqual(rh.fit_cost([single, single])["solves"], 1)
        self.assertEqual(rh.fit_cost([single, heads["direct"]])["solves"], 2)

    def test_lexical_matches_word_and_trigram_tfidf_oracle(self):
        # Each one-letter word has a unique padded trigram, so its two terms
        # receive the same IDF. The shared factor cancels under L2 normalization.
        base = (["a b", "b", "c"], np.eye(3), np.array([2, 1, 3]))
        heads = rh.fit(base, empty(3))
        idf = 1 + np.log(4 / np.array([2., 3., 2.]))
        x = unit(np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]]) * idf)
        w = reference(x, base[2], 1.)
        query = unit(np.array([[2, 1, 0], [0, 2, 1], [0, 0, 1]]) * idf)
        actual = heads["lexical"].predict(["Ａ, a b", "b b c", "c"], np.zeros((3, 3)))
        np.testing.assert_array_equal(actual, (query @ w).argmax(axis=1))
        # No whole word matches. The shared ^ab and abc trigrams identify row 0.
        base = (["abcd", "xyz"], np.eye(2), np.array([1, 0]))
        heads = rh.fit(base, empty(2))
        for name in ("neighbor", "lexical"):
            self.assertEqual(heads[name].predict(["abce"], np.array([[0., 1.]])).item(), 1)

    def test_neighbor_threshold_first_tie_and_clean_fallback(self):
        words = ["aaa", "bbb", "ccc", "ddd", "eee"]
        labels = np.array([2, 1, 3, 0, 1])
        h = rh.fit((words, np.eye(5), labels), empty(5))["neighbor"]
        queries = [" ".join(words[:4]), " ".join(words), "???", "zzz"]
        # Cosine 1/2 qualifies. Cosine 1/sqrt(5), punctuation and OOV use rollback.
        x = np.eye(5)[[3, 3, 3, 3]]
        np.testing.assert_array_equal(h.predict(queries, x), [2, 0, 0, 0])
        duplicate = (["aaa"], np.eye(5)[[1]], np.array([0]))
        h = rh.fit((words, np.eye(5), labels), duplicate)["neighbor"]
        self.assertEqual(h.predict(["aaa"], x[:1]).item(), 2)

    def test_no_refit_input_alias_or_query_batch_dependence(self):
        heads = rh.fit(self.base, self.keep)
        queries, rows = ["alpha", "epsilon", "!"], self.query[:3]
        frozen = {name: (h.digest, h.predict(queries, rows)) for name, h in heads.items()}
        self.keep[0].clear()
        self.base[1].fill(0)
        self.keep[2].fill(1)
        with patch.object(np.linalg, "solve", side_effect=AssertionError("refit")), \
                patch.object(rh._Lexicon, "build", side_effect=AssertionError("vocabulary fit")):
            for name, h in heads.items():
                h.predict(["novel"] * len(self.query), self.query)
                actual = h.predict(queries[::-1], rows[::-1])
                np.testing.assert_array_equal(actual, frozen[name][1][::-1])
                self.assertEqual(h.digest, frozen[name][0])

    def test_rollback_is_independent_and_class_order_and_text_are_bound(self):
        heads = rh.fit(self.base, self.keep)
        baseline = rh.fit(self.base, empty(2))
        self.assertEqual(baseline["rollback"].digest, heads["rollback"].digest)
        self.assertNotEqual(baseline["direct"].digest, heads["direct"].digest)
        other = rh.fit(self.base, (["foo", "bar"], *self.keep[1:]))
        for name in rh.RECIPES:
            self.assertEqual(heads[name].digest == other[name].digest, name not in ("lexical", "neighbor"))
        relabel = (self.keep[0], self.keep[1], np.array([1, 1]))
        other = rh.fit(self.base, relabel)
        for name in rh.RECIPES:
            self.assertEqual(heads[name].digest == other[name].digest, name == "rollback")
        self.assertNotEqual(rh.direct(self.base, self.keep, classes=5).digest, heads["direct"].digest)

    def test_boundaries_replay_and_kernel_shapes(self):
        rng = np.random.default_rng(13)
        x = rng.normal(size=(128, 512)).astype(np.float32)
        labels = rng.integers(4, size=len(x))
        base = (["first"] * 96, x[:96], labels[:96])
        keep = (["last"] * 32, x[96:], labels[96:])
        with patch.object(np.linalg, "solve", wraps=np.linalg.solve) as calls:
            heads = rh.fit(base, keep)
        self.assertEqual(sorted(c.args[0].shape[0] for c in calls.call_args_list), [96, 128, 128, 128])
        repeated = rh.fit(base, keep)
        batch = np.vstack((x, x[:1]))
        for name, h in heads.items():
            self.assertEqual(h.digest, repeated[name].digest)
            scores = h.predict(["first"] * 129, batch)
            self.assertEqual(scores[0], scores[-1])
            np.testing.assert_array_equal(scores[127:], h.predict(["first"] * 2, batch[127:]))
        with self.assertRaises(ValueError):
            heads["direct"].predict(["q"] * 4097, np.empty((4097, 512)))

    def test_zero_and_extreme_rows_and_input_rejections(self):
        big = np.finfo(float).max
        tiny = np.finfo(float).tiny
        base = (["!", "?"], np.array([[big, 0.], [0., tiny]]), np.array([1, 2]))
        heads = rh.fit(base, empty(2))
        np.testing.assert_array_equal(heads["direct"].predict(["x", "y", "z"], np.array(
            [[tiny, 0.], [0., big], [0., 0.]])), [1, 2, 0])
        for h in heads.values():
            self.assertEqual(h.predict([], np.empty((0, 2))).shape, (0,))
            with self.assertRaises(ValueError):
                h.predict(["different width"], np.eye(1))
            with self.assertRaises(ValueError):
                h.predict(["bad"], np.array([[np.nan, 1.]]))
        with self.assertRaises(ValueError):
            rh.fit(empty(2), self.keep)
        for classes in (True, 1, 65, 2.5):
            with self.assertRaises(ValueError):
                rh.fit(base, empty(2), classes=classes)
        for bad in ((["x"], np.zeros((1, 2)), np.array([-1])),
                    (["x"], np.zeros((1, 2)), np.array([4])),
                    (["x"], np.zeros((1, 2)), np.array([1.])),
                    (["x"], np.zeros((1, 2)), np.array([True])),
                    (["x"], np.zeros((1, 2), dtype=int), np.array([1])),
                    (["x"], np.zeros((1, 3)), np.array([1])),
                    (["x"], np.zeros((2, 2)), np.array([1])),
                    (["x" * 4097], np.zeros((1, 2)), np.array([1])),
                    (["x"] * 127, np.zeros((127, 2)), np.zeros(127, dtype=int))):
            with self.assertRaises(ValueError):
                rh.fit(base, bad)


if __name__ == "__main__":
    unittest.main()
