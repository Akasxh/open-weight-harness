"""Small deterministic NumPy panels only. No decoder, weights or training corpus."""

import json
import unittest

import numpy as np

from wsp_studio import tag_routes as routes


_IDS = [8, 1, 6, 7, 2, 4, 0]


def example():
    hidden = np.tile(np.eye(16, dtype=np.float32), (1, 2))
    logits = np.full((16, 10), -25, dtype=np.float32)
    logits[:, 9] = np.arange(16) - 8  # peak outside the seven assigned tag IDs
    return hidden, logits


def reference(logits):
    rows = []
    for i, scores in enumerate(logits):
        correct = [0, 1, 2, 6][i // 4]
        rows.append([float(max(scores)) + (24 if j == correct else -14 if 3 <= j <= 5 else 2)
                     for j in range(7)])
    return np.array(rows)


def observations():
    return {s: [90 + i if bit == "1" else 50 + 2 * i for i, bit in enumerate(s)] + [0]
            for s in routes.STATES}


class TagRoutesTests(unittest.TestCase):
    def test_full_vocabulary_and_minimum_norm_absolute_rows(self):
        h, logits = example()
        expected = reference(logits)
        saved_h, saved_logits = h.copy(), logits.copy()
        values, info = routes.fit(h, logits, _IDS)
        self.assertEqual(values.shape, (7, 32))
        self.assertEqual(values.dtype, np.float32)
        self.assertTrue(values.flags.c_contiguous)
        # H = [I I] leaves a null space. Minimum norm splits each answer equally.
        np.testing.assert_array_equal(values[:, :16], expected.T / 2)
        np.testing.assert_array_equal(values[:, 16:], expected.T / 2)
        np.testing.assert_array_equal(h @ values.T, expected)
        np.testing.assert_array_equal(h, saved_h)
        np.testing.assert_array_equal(logits, saved_logits)
        self.assertEqual(json.loads(json.dumps(info, allow_nan=False)), info)
        self.assertEqual(info["rank"], 16)
        self.assertAlmostEqual(info["condition"], 1.)
        self.assertAlmostEqual(info["gram_condition"], 1.)
        self.assertEqual(info["max_abs_residual"], 0.)

    def test_reference_residual_after_fp32_and_condition_numbers(self):
        h = np.diag(np.arange(1, 17, dtype=np.float32))
        _, logits = example()
        logits[5, _IDS[0]] = 25  # the original peak may itself be a tag
        values, info = routes.fit(h, logits, _IDS)
        actual = h.astype(np.float64) @ values.astype(np.float64).T
        error = float(np.abs(actual - reference(logits)).max())
        self.assertGreater(error, 0.)
        self.assertEqual(info["max_abs_residual"], error)
        self.assertAlmostEqual(info["condition"], 16.)
        self.assertAlmostEqual(info["gram_condition"], 256.)

    def test_reject_rank_deficiency_and_serialization_failure(self):
        h, logits = example()
        h[-1] = h[0]
        with self.assertRaises(ValueError):
            routes.fit(h, logits, _IDS)
        h = np.eye(16, dtype=np.float32)
        logits[:, 9] = 2**26
        # An exact FP64 solve exists, but +2 and -14 do not survive FP32 storage.
        with self.assertRaisesRegex(ValueError, "residual"):
            routes.fit(h, logits, _IDS)
        logits[:, 9] = 2**60
        with self.assertRaises(ValueError):
            routes.fit(h, logits, _IDS)

    def test_fit_rejects_invalid_data(self):
        h, logits = example()
        for bad in (_IDS[:-1], [0] * 7, [True] + _IDS[1:], [-1] + _IDS[1:], [10] + _IDS[1:]):
            with self.assertRaises(ValueError):
                routes.fit(h, logits, bad)
        for a, b in ((h[:-1], logits), (h, logits[:-1]), (h.astype(float), logits),
                     (h, logits.astype(float)), (h * np.nan, logits), (h, logits * np.nan),
                     (h, logits.ravel()), (h[:, :0], logits)):
            with self.assertRaises(ValueError):
                routes.fit(a, b, _IDS)

    def test_versions_permute_whole_rows_and_stable_slot(self):
        values = np.arange(35, dtype=np.float32).reshape(7, 5)
        values[0, 0] = -0.0
        self.assertEqual(routes.STATES, ("000", "001", "010", "011", "100", "101", "110", "111"))
        for n, state in enumerate(routes.STATES):
            order = routes.slots(state)
            self.assertEqual(sorted(order), list(range(7)))
            self.assertEqual(order[6], 6)
            copy = routes.version(values, state)
            self.assertFalse(np.shares_memory(copy, values))
            for i in range(3):
                old = bool(n & (4 >> i))
                a, b = (i, i + 3) if old else (i + 3, i)
                self.assertEqual((order[i], order[i+3]), (a, b))
                self.assertEqual(copy[i].tobytes(), values[a].tobytes())
                self.assertEqual(copy[i+3].tobytes(), values[b].tobytes())
            self.assertEqual(routes.target(state), order[:3] + [6])
            self.assertEqual(copy[6].tobytes(), values[6].tobytes())
            self.assertEqual(routes.version(copy, state).tobytes(), values.tobytes())
        for state in ("?", "0101", "00", "0?1", 0, None):
            with self.assertRaises(ValueError):
                routes.version(values, state)
        with self.assertRaises(ValueError):
            routes.version(values.astype(float), "001")

    def test_resolve_measured_outputs_instead_of_state_names(self):
        table = observations()
        for state in routes.STATES:
            self.assertEqual(routes.resolve(table, state), state)
        table["010"], table["101"] = table["101"], table["010"]
        self.assertEqual(routes.resolve(table, "101"), "010")
        self.assertEqual(routes.resolve(table, "010"), "101")
        for roles in ("?", "???", "1?0", "0?1"):
            self.assertEqual(routes.resolve(table, roles), "?")

    def test_unstable_ambiguous_and_absent_matches_abstain(self):
        table = observations()
        table["010"] = table["101"].copy()
        self.assertEqual(routes.resolve(table, "101"), "?")
        self.assertEqual(routes.resolve(table, "010"), "?")
        for i in range(4):
            table = observations()
            table["000"][i] = table["111"][i] if i < 3 else 8
            self.assertEqual(routes.resolve(table, "101"), "?")
        table = observations()
        table["101"][3] = 42
        self.assertEqual(routes.resolve(table, "101"), "?")

    def test_malformed_observations_or_roles_are_errors(self):
        table = observations()
        del table["001"]
        with self.assertRaises(ValueError):
            routes.resolve(table, "010")
        for row in ([1, 2, 3], [1, 2, 3, -1], [1, True, 3, 4], [1., 2, 3, 4], None):
            table = observations()
            table["000"] = row
            with self.assertRaises(ValueError):
                routes.resolve(table, "010")
        for roles in ("1110", "1", "11x", "102", None, 101):
            with self.assertRaises(ValueError):
                routes.resolve(observations(), roles)


if __name__ == "__main__":
    unittest.main()
