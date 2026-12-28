"""Token arithmetic only. No checkpoint, tokenizer or forward pass."""

from dataclasses import FrozenInstanceError, replace
from itertools import combinations, product
import unittest

import numpy as np

from wsp_studio.twins import plan


def shared(ids, mask, a=2, b=3, **kwargs):
    return plan(ids, mask, a, b, scope="shared", tied=True, **kwargs)


class TwinLookup(unittest.TestCase):
    def test_duplicate_donors_and_missing_rows(self):
        ids = [[0, 2, 4], [0, 3, 4], [0, 2, 4], [0, 7, 4], [0, 2, 5], [0, 7, 4]]
        mask = [[0, 1, 1]] * len(ids)
        p = shared(ids, mask)
        self.assertEqual(p.donors, (1, 0, 1, 3, None, 5))
        self.assertEqual(p.missing, (4,))
        self.assertEqual(p.exposed, (True, True, True, False, True, False))
        self.assertEqual(p.lengths, (2,) * len(ids))
        self.assertEqual(p.positions, ((0, 0, 1),) * len(ids))
        self.assertEqual(p, shared(ids, mask, 3, 2))
        with self.assertRaises(FrozenInstanceError):
            p.donors = ()
        with self.assertRaises(ValueError):
            replace(p, donors=(1,) * len(ids)).validate(ids, mask)

    def test_independent_input_and_output_only_always_use_the_same_row(self):
        ids = [[1, 2], [1, 3], [1, 2], [2, 3]]
        mask = [[1, 1]] * 4
        digests = set()
        for scope, tied in (("output_only", False), ("output_only", True), ("shared", False)):
            p = plan(ids, mask, 2, 3, scope=scope, tied=tied)
            self.assertEqual(p.donors, (0, 1, 2, 3))
            self.assertFalse(p.missing)
            self.assertTrue(all(p.exposed))
            digests.add(p.digest)
        self.assertEqual(len(digests), 3)

    def test_padding_values_stay_fixed_even_when_selected(self):
        ids = np.array([[0, 0, 4], [0, 1, 4], [1, 0, 4], [0, 8, 5]], dtype=np.int32)
        mask = np.array([[False, True, True]] * 4)
        original = ids.copy()
        p = shared(ids, mask, 0, 1)
        self.assertEqual(p.donors, (1, 0, None, 3))
        self.assertEqual(p.exposed, (True, True, True, False))
        np.testing.assert_array_equal(ids, original)
        # Swapping just the active suffix gives [0, 1, 4], but masks still differ.
        self.assertEqual(shared(ids[:2], [[0, 1, 1], [1, 1, 1]], 0, 1).donors, (None, None))

    def test_segmentation_and_other_context_must_match(self):
        # An apparent counterpart has an extra token. Another changes the suffix.
        p = shared([[0, 0, 2, 9], [0, 7, 3, 9], [0, 0, 3, 8]],
                   [[0, 0, 1, 1], [0, 1, 1, 1], [0, 0, 1, 1]])
        self.assertEqual(p.missing, (0, 1, 2))
        self.assertEqual(p.donors, (None, None, None))

    def test_every_active_occurrence_exchanged_together(self):
        ids = [[2, 3, 2], [3, 2, 3], [3, 3, 3], [2, 2, 2]]
        p = shared(ids, [[1, 1, 1]] * len(ids))
        self.assertEqual(p.donors, (1, 0, 3, 2))
        large = 2**63 - 1
        q = shared(np.array([[2], [3]], dtype=np.uint8), [[1], [1]], 2, large)
        self.assertEqual(q.donors, (None, 1))

    def test_same_shape_does_not_validate_the_wrong_cache(self):
        x = np.array([[0, 2, 4], [0, 3, 4], [6, 7, 4]], dtype=np.int64)
        m = np.array([[0, 1, 1], [0, 1, 1], [1, 1, 1]])
        pos = np.array([[0, 0, 1], [0, 0, 1], [0, 1, 2]])
        p = shared(x, m, position_ids=pos)
        p.validate(x.copy(), m.copy(), position_ids=pos.copy())
        for changed, mask in [(x[[1, 0, 2]], m), (x, np.ones_like(m)), (x.astype(np.int32), m),
                              (np.asfortranarray(x), m), (x[:, 1:], m[:, 1:])]:
            with self.subTest(strides=changed.strides), self.assertRaises(ValueError):
                p.validate(changed, mask)
        x[2, 1] += 1  # A change even to an unexposed token invalidates the binding.
        with self.assertRaisesRegex(ValueError, "drift"):
            p.validate(x, m)
        with self.assertRaisesRegex(ValueError, "position_ids"):
            shared(x, m, position_ids=pos + 1)

    def test_invalid_inputs_fail_closed(self):
        for ids, mask in [
            ([], []), ([[0]], None), ([[0, 1]], [[1]]), ([[1]], [[0]]),
            ([[2, 3]], [[1, 0]]), ([[0, 2, 3]], [[1, 0, 1]]), ([[0]], [[2]]),
            ([[0]], [[np.nan]]), ([[True, 2]], [[1, 1]]), ([[1.]], [[1]]),
            ([[2**63]], [[1]]), ([[-1]], [[0]]), ([[1, 2], [3]], [[1, 1], [1]]),
            (np.broadcast_to(1, (4097, 1)), [[1]]), (np.broadcast_to(1, (1, 8193)), [[1]]),
            (np.broadcast_to(1, (1025, 1024)), [[1]]),
        ]:
            with self.assertRaises(ValueError):
                shared(ids, mask)
        for a, b in [(1, 1), (-1, 0), (True, 0), (1., 2), (1, 2**63)]:
            with self.assertRaises(ValueError):
                shared([[1]], [[1]], a, b)
        for scope, tied in [("auto", False), ("shared", 1), ("output_only", None)]:
            with self.assertRaises(ValueError):
                plan([[1]], [[1]], 1, 2, scope=scope, tied=tied)

    def test_against_brute_force_for_all_width_three_rows(self):
        # Independently scan candidate rows, without the lookup table or NumPy.
        rows = [(x, (0,) * pad + (1,) * (3 - pad))
                for x in product(range(3), repeat=3) for pad in range(3)]
        for batch in (rows, rows[::4] + rows[::7]):
            ids, mask = zip(*batch)
            for a, b in combinations(range(3), 2):
                swap = {a: b, b: a}
                expected = []
                for i, (tokens, active) in enumerate(batch):
                    wanted = tuple(swap.get(t, t) if keep else t for t, keep in zip(tokens, active))
                    matches = [j for j, row in enumerate(batch) if row == (wanted, active)]
                    expected.append(i if wanted == tokens else min(matches, default=None))
                self.assertEqual(shared(ids, mask, a, b).donors, tuple(expected))


if __name__ == "__main__":
    unittest.main()
