import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from wsp_studio import circuit
from wsp_studio.record import Run, tally
from wsp_studio.tensors import Patch, Weights


class Interventions(TestCase):
    def test_captures_are_aligned_read_only_copies(self):
        a = np.arange(6, dtype=np.float32).reshape(2, 3)
        snapshot = circuit.capture({"residual": a, "logits": a[:, 0]})
        a[:] = -1
        self.assertEqual(snapshot["residual"].dtype, np.float32)
        self.assertEqual(snapshot["logits"].tolist(), [0, 3])
        with self.assertRaises(TypeError):
            snapshot["residual"] = a
        with self.assertRaises(ValueError):
            snapshot["residual"][0, 0] = 12
        for bad in ([], {}, {"": a}, {"a": a, "b": a[:1]}, {"a": [np.inf]}):
            with self.assertRaises(ValueError):
                circuit.capture(bad)

    def test_signed_recovery_and_undefined_gaps(self):
        clean = np.array([[3., -2], [1, -1], [0, -2], [1e-10, 0], [1e8, 1]])
        corrupt = np.zeros_like(clean)
        corrupt[-1, 0] = 1e8
        calls = []
        output = np.empty(len(clean))

        def score(x):
            calls.append(x)
            output[:] = x.sum(axis=1)
            return output

        p = circuit.patch_scan(clean, corrupt, score)
        self.assertEqual(p.calls, len(calls))
        self.assertEqual(p.calls, 4)
        self.assertEqual(p.recovery.tolist(), [[3., -2.]] + [[None, None]] * 4)
        np.testing.assert_array_equal(p.effect, clean - corrupt)
        np.testing.assert_array_equal(p.baseline, corrupt.sum(axis=1))
        np.testing.assert_array_equal(p.reference, clean.sum(axis=1))
        # Each callback sees precisely one patch, even if it keeps the array.
        np.testing.assert_array_equal(calls[2][:, 1], corrupt[:, 1])
        np.testing.assert_array_equal(calls[3][:, 0], corrupt[:, 0])

    def test_axis_selection_nonlinear_suffix_and_ablation(self):
        x = np.arange(12).reshape(2, 3, 2)
        clean = x + np.arange(1, 4)[None, :, None]

        def score(h):
            return np.square(h.sum(axis=(1, 2)))

        p = circuit.patch_scan(clean, x, score, axis=1, indices=[2, 0])
        self.assertEqual(p.indices, (2, 0))
        total = x.sum(axis=(1, 2))
        np.testing.assert_array_equal(p.scores, np.column_stack([(total + 6)**2, (total + 2)**2]))
        drop = circuit.ablation_scan(x, score, axis=-2, indices=[1])
        self.assertEqual(drop.calls, 2)
        self.assertIsNone(drop.recovery)
        self.assertIsNone(drop.reference)
        np.testing.assert_array_equal(drop.effect[:, 0], score(x[:, [0, 2]]) - score(x))
        np.testing.assert_array_equal(x, np.arange(12).reshape(2, 3, 2))

    def test_invalid_inputs_fail_before_scoring(self):
        h = np.eye(2)
        bad = [{"axis": 0}, {"axis": -2}, {"axis": 2}, {"axis": True}, {"indices": []},
               {"indices": [1, 1]}, {"indices": [-1]}, {"indices": [2]}, {"indices": [.5]},
               {"indices": [False, 1]}, {"atol": -1}, {"rtol": np.nan}]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                circuit.patch_scan(h, h, self.fail, **kwargs)
        for x in (h[:1], h.ravel(), h + 1j, [[np.nan, 0], [0, 0]]):
            with self.assertRaises(ValueError):
                circuit.patch_scan(h, x, self.fail)
        for output in (1., [1], [1., np.nan], [1, 1j], h):
            with self.assertRaises(ValueError):
                circuit.ablation_scan(h, lambda _: output)

    def test_callback_failure_does_not_change_inputs(self):
        clean, corrupt = np.eye(2), np.zeros((2, 2))

        def failed(h):
            if h.sum() == 1:
                raise RuntimeError("suffix failed")
            return h.sum(axis=1)

        with self.assertRaisesRegex(RuntimeError, "suffix failed"):
            circuit.patch_scan(clean, corrupt, failed)
        np.testing.assert_array_equal(clean, np.eye(2))
        np.testing.assert_array_equal(corrupt, 0.)


class Measurements(TestCase):
    def test_linear_contributions_and_non_linear_slopes(self):
        a = np.array([[2., 1.], [1., 3.]])
        v = np.array([2., -1.])
        by_case = np.array([v, -v])
        np.testing.assert_array_equal(circuit.contributions(a, v).sum(-1), a @ v)
        np.testing.assert_array_equal(circuit.contributions(a, by_case).sum(-1), [3., 1.])
        slope = circuit.sensitivity(a, lambda h: (h @ v) ** 2, indices=[1, 0])
        np.testing.assert_allclose(slope, 2 * (a @ v)[:, None] * v[::-1], atol=1e-9)
        with self.assertRaises(ValueError):
            circuit.contributions(a, v[None, :])
        for step in (0, -1, np.inf, 1e-30, 1e308):
            with self.assertRaises(ValueError):
                circuit.sensitivity(a, lambda h: h @ v, step=step)

    def test_cka_uses_aligned_rows_and_handles_wide_and_tall_states(self):
        rng = np.random.default_rng(314)
        for n, p, q in ((19, 3, 4), (4, 31, 17)):
            a, b = rng.normal(size=(n, p)), rng.normal(size=(n, q))
            x, y = a - a.mean(0), b - b.mean(0)
            norm = np.linalg.norm
            expected = norm(x.T @ y)**2 / (norm(x.T @ x) * norm(y.T @ y))
            self.assertAlmostEqual(circuit.linear_cka(a, b), expected)
            self.assertAlmostEqual(circuit.linear_cka(a * 1e250, 2. - a[:, ::-1]), 1.)
        self.assertAlmostEqual(circuit.linear_cka([[1], [0], [-1]], [[0], [1], [0]]), 0.)
        self.assertIsNone(circuit.linear_cka(np.full((11, 2), .1), np.eye(11)))
        with self.assertRaises(ValueError):
            circuit.linear_cka(np.eye(2), np.eye(3))

    def test_swap_is_its_own_inverse(self):
        w = np.arange(15).reshape(3, 5)
        swapped = circuit.swap_channels(w, 3, 1)
        np.testing.assert_array_equal(swapped, w[:, [0, 3, 2, 1, 4]])
        self.assertFalse(np.shares_memory(swapped, w))
        np.testing.assert_array_equal(circuit.swap_channels(swapped, 3, 1), w)
        with self.assertRaises(ValueError):
            circuit.swap_channels(w, 1, 1)


class CircuitDemo(TestCase):
    def test_public_stream_pairs_costs_and_exact_rollback(self):
        with TemporaryDirectory() as directory:
            with Run(directory, task="circuit", title="Repair", model="ReLU", actor="script",
                     kind="Fixture", goal="Trace and undo a synthetic swap") as run:
                candidate = circuit.demo(run)
            data = run.data()
            path = Path(directory) / "swap.patch"
            candidate.save(path)
            patch = Patch.load(path)
        self.assertEqual(candidate.digest, patch.digest)
        head = np.array([[0., 2], [1, 0], [0, 1], [.5, .5]])
        base = {"input.weight": patch.before("input.weight"), "readout.weight": head}
        with self.assertRaises(ValueError):
            Weights({**base, "readout.weight": -head}).apply(patch)
        weights = Weights(base)
        with weights.branch(patch):
            self.assertEqual(weights.digest, patch.result)
        self.assertEqual(weights.digest, patch.parent)
        json.dumps(data, allow_nan=False)
        self.assertEqual(data["status"], "completed")
        events = data["events"]
        self.assertEqual([e["action"] for e in events],
                         ["inspect", "patch", "ablate", "edit", "verify", "restore", "decide"])
        self.assertAlmostEqual(events[0]["metrics"]["Hidden CKA"], 1.)
        self.assertEqual(events[1]["metrics"]["Target recovery %"], 100.)
        self.assertEqual(events[1]["tags"]["selected"], "h0")
        assignments = {f"T{i}": "target" for i in range(1, 4)}
        assignments.update({f"P{i}": "protected" for i in range(1, 5)})
        counts = tally(events[4]["pairs"], assignments)["groups"]
        self.assertEqual(counts["target"]["fixed"], 3)
        self.assertEqual(counts["protected"]["kept"], 4)
        self.assertEqual(events[4]["metrics"]["Protected margins changed"], 3)
        self.assertEqual(events[4]["metrics"]["Exact reference match"], 1)
        edit, restore = (events[i]["changes"][0] for i in (3, 5))
        self.assertEqual(events[3]["tags"]["parent"], patch.parent)
        self.assertEqual(events[5]["tags"]["parent"], patch.result)
        self.assertEqual(events[3]["tags"]["patch"], patch.digest)
        self.assertEqual(edit["changed"], 4)
        self.assertEqual(edit["before"], restore["after"])
        self.assertEqual(edit["after"], restore["before"])
        self.assertEqual(sum(e["cost"].get("forwards", 0) for e in events), 28)
        self.assertEqual(sum(e["cost"].get("suffix_forwards", 0) for e in events), 133)
