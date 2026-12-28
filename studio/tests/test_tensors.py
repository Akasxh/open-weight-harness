"""Small offline fixtures for the NumPy weight editor."""

import io
import json
import tempfile
import unittest
import zipfile
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from wsp_studio.record import Run
from wsp_studio.tensors import (
    Patch, Weights, ablate, change, delta_heatmap, heatmap, interpolate,
    protected_norm, prune, quantize, rank1, spectrum, stats, task_vector, truncate,
)


class Editing(unittest.TestCase):
    def setUp(self):
        self.a = np.array([[1, 0, -3], [-4, 5, 6]], np.float32)
        self.w = Weights({"matrix": self.a, "bias": self.a[:, 0]})
        self.p = self.w.propose({"matrix": ablate(self.a, 0)})
        self.q = self.w.propose({"bias": -self.w["bias"]})

    def test_immutable_snapshot_and_patch(self):
        w = self.w
        self.a[:] = 100
        self.assertEqual(w["matrix"][0, 0], 1)
        updated = w["bias"].copy() + 1
        p = w.propose({"bias": updated})
        updated[:] = -20
        self.assertEqual(p.after("bias")[0], 2)
        for value in (w["bias"], p.before("bias"), p.after("bias")):
            with self.assertRaises(ValueError):
                value.setflags(write=True)
        self.assertIsNot(w["matrix"], w["matrix"])
        self.assertEqual(w.digest, w.base_digest)

    def test_nested_rollback_on_failure(self):
        w, p = self.w, self.p
        with w.branch(p):
            self.assertEqual(w.digest, p.result)
            second = w.propose({"bias": -w["bias"]})
            with self.assertRaisesRegex(RuntimeError, "measurement interrupted"):
                with w.branch(second) as candidate:
                    self.assertIs(candidate, w)
                    self.assertEqual(w.digest, second.result)
                    w.reset()
                    raise RuntimeError("measurement interrupted")
            self.assertEqual(w.digest, p.result)
        self.assertEqual(w.digest, p.parent)
        np.testing.assert_array_equal(w["matrix"], self.a)

    def test_same_parent_composition_and_aligned_diff(self):
        w, p, q = self.w, self.p, self.q
        both = w.compose(p, q)
        self.assertEqual(both.digest, w.compose(q, p).digest)
        self.assertEqual(both.names, ("bias", "matrix"))
        target = Weights({"matrix": p.after("matrix"), "bias": q.after("bias")})
        self.assertEqual(w.diff(target).digest, both.digest)
        self.assertEqual(both.changes()[1], change("matrix", self.a, target["matrix"]))
        w.apply(both)
        self.assertEqual(w.digest, target.digest)
        w.revert(both)
        self.assertEqual(w.digest, w.base_digest)

    def test_conflicts_stale_parent_and_invalid_result_are_atomic(self):
        w, p, q = self.w, self.p, self.q
        with self.assertRaisesRegex(ValueError, "conflict"):
            w.compose(p, w.propose({"matrix": ablate(self.a, 1)}))
        with self.assertRaisesRegex(ValueError, "output digest"):
            w.apply(replace(p, result="0" * 64))
        self.assertEqual(w.base_digest, w.digest)
        w.apply(q)
        child = w.propose({"matrix": -self.a})
        with self.assertRaisesRegex(ValueError, "parent"):
            w.apply(p)  # The unedited bias is different from p's parent.
        self.assertEqual(w.digest, q.result)
        w.reset()
        with self.assertRaises(ValueError):
            w.compose(q, child)
        with self.assertRaises(ValueError):
            w.revert(q)
        self.assertEqual(w.base_digest, w.digest)

    def test_reject_incompatible_edits_and_invalid_weights(self):
        w = self.w
        for bad in ({"missing": self.a}, {"matrix": self.a.T},
                    {"matrix": self.a.astype(float)}, {"matrix": self.a}, {}):
            with self.subTest(keys=tuple(bad)), self.assertRaises(ValueError):
                w.propose(bad)
        oversized = np.broadcast_to(np.float32(1), (2**22 + 1,))
        for arr in (oversized, [1, 2], [], [float("nan")], [float("inf")],
                    np.array([object()]), np.array([1 + 2j]), np.array(0.)):
            with self.assertRaises(ValueError):
                Weights({"matrix": arr})
        with self.assertRaises(ValueError):
            Weights({"../path": self.a})
        with self.assertRaises(ValueError):
            w.diff(Weights({"matrix": self.a}))

    def test_signed_zero_and_zero_norm(self):
        w = Weights({"z": np.array([-0.], np.float16)})
        p = w.propose({"z": np.array([0.], np.float16)})
        report = p.changes()[0]
        self.assertEqual(report["changed"], 0)
        self.assertIsNone(report["relative"])
        self.assertNotEqual(report["before"], report["after"])
        w.apply(p)
        self.assertFalse(np.signbit(w["z"][0]))
        w.revert(p)
        self.assertTrue(np.signbit(w["z"][0]))


class Archives(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.a = np.asfortranarray(np.arange(6, dtype=np.float32).reshape(2, 3))
        self.w = Weights({"m": self.a, "f": np.ones(4, dtype=np.float16)})
        self.p = self.w.propose({"m": -self.a})

    def roundtrip(self, ext):
        path = self.root / ("working" + ext)
        with self.w.branch(self.p):
            self.w.save(path)
        with self.assertRaises(FileExistsError):
            self.w.save(path)
        fresh = Weights.load(path)
        self.assertEqual(fresh.digest, self.p.result)
        self.assertEqual(Weights.load(path, names=["m"]).names, ("m",))
        fresh.revert(self.p)
        self.assertEqual(fresh.digest, self.w.digest)
        with self.assertRaises(ValueError):
            Weights.load(path, names=["m", "m"])

    def test_npz(self):
        self.roundtrip(".npz")
        path = self.root / "fortran.npz"
        np.savez_compressed(path, m=self.a)
        self.assertEqual(Weights.load(path).digest, Weights({"m": self.a}).digest)

    @unittest.skipUnless(find_spec("safetensors"), "optional safetensors unavailable")
    def test_safetensors(self):
        self.roundtrip(".safetensors")

    def test_saved_patch_is_bound_and_exact(self):
        path = self.root / "edit.wsp"
        self.p.save(path)
        with self.assertRaises(FileExistsError):
            self.p.save(path)
        p = Patch.load(path)
        self.assertEqual(p.digest, self.p.digest)
        self.assertEqual(p.changes(), self.p.changes())
        self.w.apply(p)
        self.w.revert(p)
        self.assertEqual(self.w.base_digest, self.w.digest)

    def test_tamper_detection_and_invalid_archive(self):
        path = self.root / "edit.wsp"
        self.p.save(path)
        bad = self.root / "altered.wsp"
        with zipfile.ZipFile(path) as src, zipfile.ZipFile(bad, "x") as dst:
            for name in src.namelist():
                data = bytearray(src.read(name))
                if name == "after-0.npy":
                    data[-2] ^= 1
                dst.writestr(name, data)
        with self.assertRaisesRegex(ValueError, "digest"):
            Patch.load(bad)
        plain = self.root / "plain.npz"
        self.w.save(plain)
        with self.assertRaises(ValueError):
            Patch.load(plain)

    def test_reject_unbounded_and_object_headers_before_payload_read(self):
        for i, (shape, dtype) in enumerate([((10**12,), "<f8"), ((1,), "|O"), ((2,), "<f4")]):
            path = self.root / f"{i}.npz"
            header = io.BytesIO()
            np.lib.format.write_array_header_1_0(
                header, dict(shape=shape, descr=dtype, fortran_order=False))
            with zipfile.ZipFile(path, "x") as z:
                z.writestr("a.npy", header.getvalue())
            with self.assertRaises(ValueError):
                Weights.load(path)


class Operators(unittest.TestCase):
    def test_rank_one_interpolation_and_task_direction(self):
        a = np.arange(6, dtype=np.float32).reshape((2, 3))
        b = rank1(a, [1, -2], [1, 2, 0], scale=2)
        np.testing.assert_array_equal(b, [[2, 5, 2], [-1, -4, 5]])
        np.testing.assert_array_equal(interpolate(a, b), (a + b) / 2)
        np.testing.assert_array_equal(task_vector(a, b, a, scale=-1), b)
        np.testing.assert_array_equal(a, [[0, 1, 2], [3, 4, 5]])
        self.assertEqual(b.dtype, a.dtype)

    def test_ablate_prune_and_quantize(self):
        a = np.array([[0, -1, 1], [2, 4, -4]], np.float16)
        np.testing.assert_array_equal(ablate(a, [0, 2], axis=1), [[0, -1, 0], [0, 4, 0]])
        np.testing.assert_array_equal(prune(a, 0.4), [[0, 0, 1], [2, 4, -4]])
        np.testing.assert_array_equal(quantize(a, bits=2), [[0, 0, 0], [0, 4, -4]])
        self.assertEqual(quantize(a).dtype, a.dtype)
        np.testing.assert_array_equal(quantize(a * 0), a * 0)

    def test_svd_limits_energy_and_rank(self):
        a = np.diag([4., 3., 0.])
        summary = spectrum(a, 1)
        self.assertEqual(summary["rank"], 2)
        self.assertAlmostEqual(summary["energy"], 16 / 25)
        self.assertEqual(summary["singular_values"], [4.])
        self.assertIsNone(spectrum(a * 0)["energy"])
        np.testing.assert_allclose(truncate(a, 1), np.diag([4., 0., 0.]))
        np.testing.assert_array_equal(truncate(a, 0), a * 0)
        with self.assertRaises(ValueError):
            spectrum(np.broadcast_to(0., (513, 513)))

    def test_invalid_parameters_and_overflow(self):
        a = np.ones((2, 2), dtype=np.float16)
        for fn, args in ((ablate, (a, [0, 0])), (ablate, (a, -1)), (ablate, (a, True)),
                         (ablate, (a, 1, 2)), (prune, (a, np.nan)), (prune, (a, -1)),
                         (quantize, (a, 1)), (quantize, (a, 3.5)), (truncate, (a, 3)),
                         (rank1, (a, [1], [1, 2])), (rank1, (a, [1, 1], [1, 1], 1e6)),
                         (interpolate, (a, a, 2)), (task_vector, (a, a, a[:1])),
                         (protected_norm, (a, a, a)), (heatmap, ("a", a[0]))):
            with self.subTest(function=fn.__name__), self.assertRaises(ValueError):
                fn(*args)

    def test_reports_and_signed_tiles(self):
        a = np.array([[0., 3.], [0., -4.]])
        b = np.zeros_like(a)
        report = change("layer.1", a, b)
        self.assertEqual((report["l2"], report["relative"], report["changed"]), (5, 1, 2))
        self.assertEqual(protected_norm(a, b, a < 0), 4.)
        self.assertEqual(protected_norm(a, b, a > 10), 0.)
        s = stats(a)
        self.assertEqual((s["l2"], s["zeros"], s["rms"]), (5, 2, 2.5))
        self.assertAlmostEqual(s["std"], np.std(a))
        json.dumps([s, spectrum(a), report], allow_nan=False)
        self.assertEqual(delta_heatmap("delta", a, b, rows=1, cols=1)["z"], [[4.]])
        plot = heatmap("mean", a, x=["one", "two"], rows=1, cols=1)
        self.assertEqual(plot["z"], [[-0.25]])
        self.assertEqual(plot["x"], ["one–two"])
        self.assertEqual(heatmap("raw", a)["z"], a.tolist())

    def test_event_schema(self):
        w = Weights({"layer": np.zeros((3, 4))})
        p = w.propose({"layer": np.eye(3, 4)})
        with tempfile.TemporaryDirectory() as tmp:
            with Run(tmp, task="tensor", title="Tensor fixture", model="array", actor="test",
                     kind="Fixture", goal="Validate display fields") as run:
                run.emit("edit", "Identity", changes=p.changes(),
                         plots=[delta_heatmap("Delta", w["layer"], p.after("layer"))],
                         tags={"patch": p.digest, "parent": p.parent})
            event = run.data()["events"][0]
            self.assertEqual(event["changes"], p.changes())
            self.assertEqual(event["plots"][0]["z"], np.eye(3, 4).tolist())


if __name__ == "__main__":
    unittest.main()
