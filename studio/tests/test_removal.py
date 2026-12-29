"""Synthetic-only verification of the saved ridge head and terminal evidence."""

from hashlib import sha256
import json
from pathlib import Path
from subprocess import run as invoke
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from studio.tests.test_entry import call
from wsp_studio import deletion, removal, unlearn
from wsp_studio.record import canonical, inspect_run, payload
from wsp_studio.tensors import Weights


class RemovalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        self.file = self.tmp / "local-feature-set.npz"
        self.out = self.tmp / "operator"
        self.display = self.tmp / "display"
        self.head = self.out / "head.npz"
        self.receipt = self.out / "receipt.json"

    def cli(self, *args, code=0):
        process = invoke([sys.executable, "-B", "-m", "wsp_studio.removal", *args],
                         text=True, capture_output=True, timeout=20)
        self.assertEqual(process.returncode, code, process.stderr)
        return json.loads(process.stderr if code == 2 else process.stdout)

    def test_end_to_end_tour_and_cli_readback(self):
        directory = self.tmp / "tour"
        code, raw, error = call("removal", "tour", directory)
        self.assertEqual(code, 0, error)
        result = json.loads(raw)
        self.assertEqual(result["status"], "exported")
        self.assertEqual(result["format"], "wsp.removal.v1")
        self.assertEqual(result["groups"], dict(retain=4, forget=4, fresh=4))
        self.assertEqual(result["comparison"]["scores"], 36)
        self.assertEqual(result["comparison"]["weights"], 9)
        self.assertEqual(result["comparison"]["class_disagreements"], 0)
        report = (directory / "report.html").read_bytes()
        self.assertEqual(sha256(report).hexdigest(), result["report"]["sha256"])
        again = self.cli("check", directory / "source.npz", "--out", directory / "operator",
                         "--root", directory / "display", "--receipt-sha256",
                         result["receipt_sha256"])
        self.assertEqual(result["run"], again["run"])
        self.assertEqual(again["comparison"], result["comparison"])
        self.assertEqual(again["cost"]["verification"], result["extra_check_cost"])
        self.cli("tour", directory, code=2)

    def test_independent_pass_reopens_export_and_does_not_call_fit_helpers(self):
        deletion.sample(self.file)
        original = self.file.read_bytes()
        result = removal.run(self.file, out=self.out, root=self.display)
        self.assertEqual(self.file.read_bytes(), original)
        self.assertEqual(result["source_sha256"], sha256(original).hexdigest())
        self.assertEqual(result["sha256"], sha256(self.head.read_bytes()).hexdigest())
        self.assertEqual(result["digest"], Weights.load(self.head).digest)
        self.assertEqual(result["receipt_sha256"], sha256(self.receipt.read_bytes()).hexdigest())
        self.assertEqual(result["cost"]["verification"]["probe_rows"], 24)
        self.assertFalse(self.receipt.stat().st_mode & 0o077)
        self.assertFalse(self.head.stat().st_mode & 0o077)
        for module, name in [(deletion, "evaluate"), (deletion, "_prepare"),
                             (unlearn, "compare"), (unlearn, "ridge_fit"),
                             (unlearn, "subtract_rows")]:
            self.enterContext(patch.object(module, name, side_effect=AssertionError(name)))
        with patch.object(np.linalg, "lstsq", wraps=np.linalg.lstsq) as refit:
            self.assertEqual(result, removal.check(self.file, out=self.out, root=self.display))
        refit.assert_called_once()
        matrix, labels = refit.call_args.args[:2]
        self.assertEqual(matrix.shape, (7, 3))
        np.testing.assert_array_equal(matrix[-3:], np.eye(3))
        np.testing.assert_array_equal(labels[-3:], np.zeros((3, 3)))

    def test_ordered_ids_duplicate_multiplicity_and_custom_penalty(self):
        # Positions 0 and 2 are identical. Removing just 2 leaves 0 in the reference.
        x = np.asfortranarray([[1., 0], [1, 1], [1, 0], [0, 1], [1, 2]])
        np.savez_compressed(self.file, features=x, targets=np.eye(2)[[0, 1, 0, 1, 1]],
                            forget_indices=np.array([4, 2], dtype=np.int16))
        result = removal.run(self.file, out=self.out, penalty=2)
        self.assertIsNone(result["run"])
        self.assertEqual(result["penalty"], 2.0)
        self.assertNotIn("forget_indices", result)
        self.assertEqual(result["groups"], dict(retain=3, forget=2))
        rec = json.loads(self.receipt.read_bytes())
        self.assertEqual(rec["forget_indices"], [4, 2])
        self.assertEqual(rec["assignments"], [
            dict(group="retain", table="training", indices=[0, 1, 3]),
            dict(group="forget", table="training", indices=[2, 4]),
        ])
        np.testing.assert_allclose(Weights.load(self.head)["ridge.weight"],
                                   np.array([[4, 2], [-1, 7]]) / 15)
        self.assertEqual(removal.check(self.file, out=self.out), result)

    def test_held_cancellation_has_no_head_even_with_same_classes(self):
        np.savez(self.file, features=[[1], [2**30]], targets=np.eye(2), forget_indices=[1])
        result = self.cli("run", self.file, "--out", self.out, "--root", self.display, code=1)
        self.assertEqual(result["status"], "held")
        self.assertFalse(result["comparison"]["weights_close"])
        self.assertAlmostEqual(result["comparison"]["max_weight_gap"], .5)
        self.assertEqual(result["comparison"]["class_disagreements"], 0)
        self.assertFalse(self.head.exists())
        self.assertIsNone(result["digest"])
        self.assertIsNone(result["sha256"])
        again = self.cli("check", self.file, "--out", self.out, "--root", self.display, code=1)
        self.assertEqual(again, result)
        self.head.write_bytes(b"unapproved fallback")
        with self.assertRaises(ValueError):
            removal.check(self.file, out=self.out, root=self.display)

    def test_same_arrays_with_different_file_bytes_are_rejected(self):
        deletion.sample(self.file)
        removal.run(self.file, out=self.out)
        other = self.tmp / "repacked.npz"
        with np.load(self.file, allow_pickle=False) as archive:
            np.savez_compressed(other, **dict(archive))
        self.assertNotEqual(self.file.read_bytes(), other.read_bytes())
        with self.assertRaisesRegex(ValueError, "different source"):
            removal.check(other, out=self.out)

    def test_display_has_no_assignments_and_must_match_terminal_receipt(self):
        deletion.sample(self.file)
        result = removal.run(self.file, out=self.out, root=self.display)
        stream = result["run"]
        record = inspect_run(self.display, stream["id"])
        self.assertEqual(record["head"], stream["head"])
        self.assertEqual(record["status"], "completed")
        self.assertTrue(all(not e["pairs"] for e in record["events"]))
        plot = record["events"][1]["plots"][0]
        self.assertEqual(plot["y"], ["retain", "forget", "fresh"])
        self.assertEqual(np.sum(plot["z"], axis=0).tolist(), [3, 3, 1])
        for field in (str(self.tmp), self.file.name, "forget_indices", "assignments", "forget-0001"):
            self.assertNotIn(field, json.dumps(record))
        with self.assertRaises(ValueError):
            removal.check(self.file, out=self.out)
        path = self.display / (record["id"] + ".studio.jsonl")
        path.write_bytes(b"".join(path.read_bytes().splitlines(keepends=True)[:-1]))
        with self.assertRaisesRegex(ValueError, "stale display"):
            removal.check(self.file, out=self.out, root=self.display)

    def test_receipt_replacement_and_export_corruption(self):
        deletion.sample(self.file)
        result = removal.run(self.file, out=self.out)
        raw = self.receipt.read_bytes()
        with self.assertRaisesRegex(ValueError, "trusted digest"):
            removal.check(self.file, out=self.out, expected="0" * 64)
        for mutate in (lambda d: d.update(penalty=2.0), lambda d: d.update(sha256="0"*64),
                       lambda d: d["objective"].update(intercept=True),
                       lambda d: d["assignments"][0]["indices"].reverse(),
                       lambda d: d["comparison"].update(rows=1)):
            record = json.loads(raw)
            mutate(record)
            self.receipt.write_bytes(canonical(record) + b"\n")
            with self.assertRaises(ValueError):
                removal.check(self.file, out=self.out)
        self.receipt.write_bytes(raw)
        self.assertEqual(result, removal.check(self.file, out=self.out))
        self.head.write_bytes(self.head.read_bytes() + b"changed archive bytes")
        with self.assertRaises(ValueError):
            removal.check(self.file, out=self.out)
        self.head.write_bytes(b"broken archive")
        with self.assertRaises(ValueError):
            removal.check(self.file, out=self.out)

    def test_a_fresh_row_tie_break_can_fail_despite_close_weights_and_scores(self):
        np.savez(self.file, features=[[1., 0.], [2., 0.]], targets=np.eye(2), forget_indices=[1],
                 fresh_features=[[0, 1]], fresh_targets=[[0, 1]])
        removal.run(self.file, out=self.out)
        head = Weights.load(self.head)["ridge.weight"].copy()
        head[1, 1] += 5e-13
        np.savez(self.head, **{"ridge.weight": head})
        with self.assertRaisesRegex(ValueError, "independent comparison"):
            removal.check(self.file, out=self.out)

    def test_source_changed_while_engine_was_running(self):
        deletion.sample(self.file)
        engine = deletion.evaluate
        def changed(*args, **kwargs):
            result = engine(*args, **kwargs)
            self.file.write_bytes(self.file.read_bytes() + b" ")
            return result
        with patch.object(deletion, "evaluate", side_effect=changed), self.assertRaises(ValueError):
            removal.run(self.file, out=self.out, root=self.display)
        self.assertEqual(payload(self.display)["runs"][0]["status"], "failed")
        self.assertFalse(self.receipt.exists())
        with self.assertRaises(ValueError):
            removal.check(self.file, out=self.out, root=self.display)

    def test_export_failure_cannot_be_presented_as_done(self):
        deletion.sample(self.file)
        with patch.object(Weights, "save", side_effect=OSError("private detail")), self.assertRaises(OSError):
            removal.run(self.file, out=self.out, root=self.display)
        run = payload(self.display)["runs"][0]
        self.assertEqual(run["status"], "failed")
        self.assertNotIn("private detail", json.dumps(run))
        self.assertFalse(self.receipt.exists())
        self.assertTrue((self.out / "failure.json").exists())
        with self.assertRaises(ValueError):
            removal.check(self.file, out=self.out, root=self.display)
        with self.assertRaises(FileExistsError):
            removal.run(self.file, out=self.out)

    def test_receipt_write_failure_leaves_no_completed_display(self):
        deletion.sample(self.file)
        with patch.object(removal, "_write", side_effect=OSError("full")), self.assertRaises(OSError):
            removal.run(self.file, out=self.out, root=self.display)
        self.assertEqual(payload(self.display)["runs"][0]["status"], "failed")
        self.assertFalse(self.receipt.exists())
        with self.assertRaises(OSError):
            removal.check(self.file, out=self.out, root=self.display)

    def test_interrupt_and_existing_outputs_are_preserved(self):
        deletion.sample(self.file)
        with patch.object(deletion, "evaluate", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            removal.run(self.file, out=self.out, root=self.display)
        self.assertEqual(payload(self.display)["runs"][0]["status"], "failed")
        self.assertFalse(self.receipt.exists())
        self.head.write_bytes(b"preserve this")
        with self.assertRaises(FileExistsError):
            removal.run(self.file, out=self.out, root=self.display)
        self.assertEqual(self.head.read_bytes(), b"preserve this")

    def test_invalid_inputs(self):
        deletion.sample(self.file)
        for value in (True, 0, -1, float("inf"), float("nan"), 10**400):
            with self.assertRaises(ValueError):
                removal.run(self.file, out=self.out, penalty=value)
        self.assertFalse(self.out.exists())
        bad = self.tmp / "bad.npz"
        np.savez(bad, features=np.eye(4), targets=np.eye(4), forget_indices=[1, 1])
        self.cli("run", bad, "--out", self.out, code=2)
        self.assertFalse(self.head.exists())
        self.assertFalse(self.receipt.exists())


if __name__ == "__main__":
    unittest.main()
