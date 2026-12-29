"""Synthetic solver integration and read-only replay checks."""

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from studio.tests.test_entry import call
from wsp_studio import host, linear_lab
from wsp_studio.record import canonical, parse, payload
from wsp_studio.tensors import Patch, Weights


def snapshot(folder):
    return {p.relative_to(folder): (p.stat().st_mtime_ns, sha256(p.read_bytes()).hexdigest())
            for p in folder.rglob("*") if p.is_file()}


class SolverTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "result"
        self.file = self.root / "private-source-marker.json"

    def task(self, weight, rows):
        obj = dict(version=1, weight=weight,
                   rows=[dict(id=f"private-row-marker-{i}", x=x, y=y, group=g)
                         for i, (g, x, y) in enumerate(rows)])
        self.file.write_bytes(canonical(obj) + b"\n")

    def test_sample_exports_exact_patch_and_charges_all_work(self):
        host.sample(self.file)
        before = self.file.read_bytes()
        result = linear_lab.run(self.file, self.out, cells=1)
        self.assertEqual(self.file.read_bytes(), before)
        self.assertTrue(result["verified"])
        self.assertEqual(result["decision"], "saved")
        self.assertEqual(result["edits"], [[0, 0, -0.25]])
        self.assertEqual(result["counts"]["groups"]["protected"]["lost"], 0)
        operator = self.out / "operator"
        log = parse((operator / "receipt.json").read_bytes())
        self.assertIs(log["scripted"], True)
        self.assertEqual([row["op"] for row in log["actions"]], ["try", "retain", "finish"])
        head = Weights.load(operator / "head.npz")
        edit = Patch.load(operator / "patch.npz")
        head.revert(edit)
        self.assertEqual(head.digest, result["base"])
        np.testing.assert_array_equal(head["readout.weight"], np.eye(2))
        head.apply(edit)
        self.assertEqual(head.digest, result["current"])
        cost = result["cost"]
        self.assertEqual(cost["search"]["systems"], 10)
        self.assertGreater(cost["search"]["cache_hits"], 0)
        self.assertEqual(cost["search"]["logical_rows"], 4 * (1 + cost["search"]["feasible_systems"]))
        self.assertEqual(cost["host"]["tries"], 1)
        self.assertEqual(cost["host"]["started_rows"], 12)
        self.assertEqual(cost["verification"], dict(host_replay_rows=12, recount_rows=8))
        for key in ("logical_rows", "physical_rows"):
            self.assertEqual(cost[key], cost["search"][key] + 12 + 12 + 8)
        digest = sha256((self.out / "receipt.json").read_bytes()).hexdigest()
        self.assertEqual(result["receipt_sha256"], digest)
        previous = snapshot(self.root)
        with patch.object(linear_lab, "EditorSession", side_effect=AssertionError("fresh host")):
            checked = linear_lab.check(self.file, self.out, expected=digest)
        extra = checked.pop("check_cost")
        self.assertEqual(checked, result)
        self.assertEqual(extra["physical_rows"], cost["physical_rows"] - 12)
        self.assertEqual(previous, snapshot(self.root))
        with self.assertRaises(FileExistsError):
            linear_lab.run(self.file, self.out)
        self.assertEqual(previous, snapshot(self.root))

    def test_two_cell_repair_and_ordinal_display_only(self):
        self.task([[0, 0, 0], [0, 0, 0]],
                  [("target", [1, 0], 2), ("target", [0, 1], 1),
                   ("protected", [-1, -1], 0), ("protected", [0, 0], 0)])
        result = linear_lab.run(self.file, self.out)
        self.assertEqual(len(result["edits"]), 2)
        self.assertEqual(result["counts"]["groups"]["target"]["after_correct"], 2)
        self.assertEqual((self.out / "task.json").read_bytes(), self.file.read_bytes())
        runs = payload(self.out / "display")["runs"]
        self.assertEqual({r["task"] for r in runs}, {"solve", "host"})
        stream = next(r for r in runs if r["task"] == "solve")
        self.assertEqual(stream["events"][1]["cost"], result["cost"]["search"])
        final = stream["events"][-1]
        self.assertEqual(final["pairs"][0]["id"], "row-001")
        self.assertEqual(final["plots"][0]["z"], [[0, 1], [0, 1], [1, 1], [1, 1]])
        visible = canonical([runs, result]) + (self.out / "report.html").read_bytes()
        self.assertNotIn(b"private-row-marker", visible)
        self.assertNotIn(b"private-source-marker", visible)
        self.assertNotIn(str(self.root).encode(), visible)

    def test_conflicting_rows_abstain_and_cannot_gain_a_late_export(self):
        self.task([[0, 0]], [("target", [1], 1), ("protected", [1], 0), ("protected", [1], 1)])
        result = linear_lab.run(self.file, self.out)
        self.assertEqual(result["decision"], "abstained")
        self.assertEqual(result["edits"], [])
        self.assertEqual(result["files"], {})
        self.assertEqual(result["cost"]["host"]["tries"], 0)
        self.assertEqual(result["cost"]["verification"], dict(host_replay_rows=3, recount_rows=3))
        self.assertEqual(linear_lab.check(self.file, self.out)["decision"], "abstained")
        (self.out / "operator" / "head.npz").touch()
        with self.assertRaises(ValueError):
            linear_lab.check(self.file, self.out)

    def test_input_validation_and_unverified_parent(self):
        self.task([[1, 0]], [("target", [1], 1)] + [("protected", [1], 0)] * 8)
        with self.assertRaises(ValueError):
            linear_lab.run(self.file, self.out)
        self.assertFalse(self.out.exists())
        self.task([[1e308, -1e308]], [("target", [1], 1), ("protected", [0], 0)])
        for cells in (0, True, 3):
            with self.assertRaises(ValueError):
                linear_lab.run(self.file, self.out, cells=cells)
        self.assertFalse(self.out.exists())
        with self.assertRaisesRegex(ValueError, "unverified parent"):
            linear_lab.run(self.file, self.out)
        failed = parse((self.out / "failure.json").read_bytes())
        self.assertEqual(failed["phase"], "search")
        self.assertEqual(failed["search"]["numeric_failures"], 1)
        self.assertFalse((self.out / "operator").exists())
        self.assertEqual(payload(self.out / "display")["runs"][0]["status"], "failed")
        with self.assertRaises(ValueError):
            linear_lab.check(self.file, self.out)

    def test_tamper_checks_without_a_pinned_receipt(self):
        host.sample(self.file)
        result = linear_lab.run(self.file, self.out)
        for n, relative in enumerate(("operator/head.npz", "operator/patch.npz", "task.json",
                                      "report.html", "operator/receipt.json",
                                      f"display/{result['solver']['id']}.studio.jsonl",
                                      f"display/{result['host']['id']}.studio.jsonl")):
            with self.subTest(path=relative):
                copy = copytree(self.out, self.root / f"damaged-{n}")
                path = copy / relative
                path.write_bytes(path.read_bytes() + b"\n")
                with self.assertRaises(ValueError):
                    linear_lab.check(self.file, copy)
        receipt = self.out / "receipt.json"
        data = parse(receipt.read_bytes())
        data["cost"]["search"]["logical_rows"] -= 1
        receipt.write_bytes(canonical(data) + b"\n")
        with self.assertRaises(ValueError):
            linear_lab.check(self.file, self.out)

    def test_pinned_digest_and_source_checked_before_search(self):
        host.sample(self.file)
        linear_lab.run(self.file, self.out)
        with patch.object(linear_lab.linear_search, "search", side_effect=AssertionError("too late")):
            with self.assertRaisesRegex(ValueError, "supplied digest"):
                linear_lab.check(self.file, self.out, expected="0" * 64)
            other = self.root / "different.json"
            other.write_bytes(self.file.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "source differs"):
                linear_lab.check(other, self.out)

    def test_failed_recount_withholds_receipt_even_if_host_saved(self):
        host.sample(self.file)
        with patch.object(linear_lab, "_predictions", return_value={}):
            with self.assertRaises(ValueError):
                linear_lab.run(self.file, self.out)
        self.assertTrue((self.out / "operator" / "head.npz").exists())
        self.assertFalse((self.out / "receipt.json").exists())
        self.assertEqual(parse((self.out / "failure.json").read_bytes())["phase"], "verification")
        with self.assertRaises(ValueError):
            linear_lab.check(self.file, self.out)

    def test_cli_watch_and_replay(self):
        self.assertEqual(call("host-sample", self.file)[0], 0)
        thread = Mock()

        @contextmanager
        def watch(root, enabled):
            self.assertEqual(root, self.out / "display")
            self.assertTrue(enabled)
            yield thread

        args = ("solve", self.file, self.out)
        with patch.object(linear_lab, "_watch", watch):
            code, raw, error = call(*args, "--watch", "--cells", "1")
        self.assertEqual(code, 0, error)
        thread.join.assert_called_once_with()
        result = parse(raw)
        self.assertEqual(result["decision"], "saved")
        for flags in ((), ("--receipt-sha256", result["receipt_sha256"])):
            code, raw, error = call(*args, "--check", *flags)
            self.assertEqual(code, 0, error)
            self.assertIn("check_cost", parse(raw))
        self.assertEqual(call(*args)[0], 2)
        for pin in ("bad", "b" * 64):
            code, _, error = call(*args, "--check", "--receipt-sha256", pin)
            self.assertEqual(code, 2)
            self.assertNotIn(self.file.name, error)


if __name__ == "__main__":
    unittest.main()
