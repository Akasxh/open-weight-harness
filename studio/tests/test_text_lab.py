"""Offline synthetic CSV fixtures. No models, network access or user data."""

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
from wsp_studio import removal, text_lab
from wsp_studio.record import canonical, inspect_run
from wsp_studio.tensors import Weights


class TextTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        self.csv = self.tmp / "local.csv"
        self.out = self.tmp / "result"
        self.head = self.out / "removal" / "head.npz"
        self.classes = text_lab.sample(self.csv)["classes"]

    def cli(self, *args, code=0, stdin=None):
        p = invoke([sys.executable, "-B", "-m", "wsp_studio.text_lab", *args],
                   text=True, input=stdin, capture_output=True, timeout=20)
        self.assertEqual(p.returncode, code, p.stderr)
        return json.loads(p.stderr if code == 2 else p.stdout)

    def test_cli_tour_check_and_query_without_logging(self):
        root = self.tmp / "tour"
        code, raw, error = call("text", "tour", root)
        self.assertEqual(code, 0, error)
        result = json.loads(raw)
        self.assertEqual(result["status"], "exported")
        self.assertEqual(result["groups"], dict(retain=4, forget=2, fresh=2))
        self.assertEqual(result["format"], "wsp.text.v2")
        self.assertEqual(result["probe_vector_audit"], dict(
            probe_rows=2, matching_forget_rows=0, matching_retain_rows=0, matching_both_rows=0,
            matching_training_rows=0, duplicate_probe_rows=0, distinct_unseen_vectors=2,
            has_training_overlap=False, has_duplicate_probes=False, all_probes_overlap=False))
        self.assertEqual(result["comparison"]["weights"], 256)
        self.assertEqual(result["comparison"]["scores"], 16)
        self.assertEqual(result["comparison"]["class_disagreements"], 0)
        self.assertEqual(sha256((root / "report.html").read_bytes()).hexdigest(),
                         result["report"]["sha256"])
        pin = result["receipt_sha256"]
        args = ["--out", root / "operator", "--receipt-sha256", pin]
        check = self.cli("check", *args, "--root", root / "display")
        self.assertEqual(result["comparison"], check["comparison"])
        self.assertEqual(result["probe_vector_audit"], check["probe_vector_audit"])
        self.assertEqual(result["probe_vector_summary"], check["probe_vector_summary"])
        self.assertEqual(result["extra_check_cost"], check["cost"]["verification"])
        self.cli("check", *args, code=2)
        before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
        query = "reset login private_query"
        answer = self.cli("predict", *args, "--stdin", stdin=query)
        self.assertEqual(answer["verification"], "pinned_head")
        self.assertEqual(answer["probe_vector_audit"], result["probe_vector_audit"])
        self.assertIn("Pinned receipt counts only", answer["probe_vector_summary"])
        self.assertEqual(answer["label"], "access")
        self.assertNotIn(query, json.dumps(answer))
        self.assertEqual(answer, self.cli("predict", *args, "--text", query))
        self.assertEqual(before, {p: p.read_bytes() for p in root.rglob("*") if p.is_file()})
        # The public report reader must exclude the text held under operator/.
        report = self.tmp / "display.html"
        code, _, error = call("report", "--root", root / "display", report)
        self.assertEqual(code, 0, error)
        self.assertTrue((root / "operator/source.csv").is_file())
        self.assertNotIn("reset login", report.read_text())
        self.cli("tour", root, code=2)

    def test_public_output_and_display_exclude_csv_values(self):
        raw = self.csv.read_bytes().replace(b"t1,", b"private_123,").replace(
            b"invoice payment", b'"invoice payment, confidential_token"')
        raw = raw.replace(b"billing", b"secret_label")
        self.csv.write_bytes(raw)
        root = self.tmp / "display"
        result = self.cli("run", self.csv, "--out", self.out, "--classes",
                          "secret_label", "access", "--root", root)
        self.assertIn("source.csv", result["retention"])
        self.assertEqual(self.csv.read_bytes(), raw)
        self.assertEqual((self.out / "source.csv").read_bytes(), raw)
        for name in ("source.csv", "source.npz", "receipt.json", "removal/head.npz"):
            self.assertFalse((self.out / name).stat().st_mode & 0o077)
        display = inspect_run(root, result["run"]["id"])
        for value in ("private_123", "confidential_token", "secret_label", str(self.tmp)):
            self.assertNotIn(value, json.dumps([display, result]))
        with self.assertRaises(FileExistsError):
            text_lab.run(self.csv, classes=["secret_label", "access"], out=self.out)

    def test_feature_rule_and_inventory_order(self):
        # NFKC collapses full-width and ASCII letters. Duplicate tokens count twice.
        actual = text_lab.features("ＬＯＧＩＮ, LOGIN! refund")
        expected = np.zeros(128)
        expected[[73, 106]] = [2, 1]
        np.testing.assert_array_equal(actual, expected / np.sqrt(5))
        np.testing.assert_array_equal(text_lab.features("straße"), text_lab.features("STRASSE"))
        np.testing.assert_array_equal(text_lab.features("a b", width=1), [1.])
        result = text_lab.run(self.csv, classes=["access", "billing"], out=self.out,
                              width=32, penalty=2)
        answer = text_lab.predict("password", out=self.out)
        self.assertEqual((answer["label"], answer["index"]), ("access", 0))
        self.assertEqual(answer["verification"], "full_check")
        self.assertEqual(result["cost"]["verification"], answer["extra_check_cost"])
        self.assertEqual(result["width"], 32)
        self.assertEqual(result["penalty"], 2)

    def test_interleaved_probe_exclusion_and_duplicate_text(self):
        result = text_lab.run(self.csv, classes=self.classes, out=self.out)
        with np.load(self.out / "source.npz", allow_pickle=False) as f:
            self.assertEqual(f["forget_indices"].tolist(), [2, 5])
            self.assertEqual(f["features"].shape, (6, 128))
            self.assertEqual(f["fresh_features"].shape, (2, 128))
            np.testing.assert_array_equal(f["features"][1], f["features"][5])
            self.assertFalse(np.array_equal(f["targets"][1], f["targets"][5]))
        x = np.stack([text_lab.features(s) for s in
                      ("invoice payment", "password login", "refund invoice", "reset password")])
        y = np.eye(2)[[0, 1, 0, 1]]
        direct = np.linalg.solve(x.T @ x + np.eye(128), x.T @ y)
        np.testing.assert_allclose(Weights.load(self.head)["ridge.weight"], direct,
                                   atol=1e-12, rtol=1e-10)
        other = self.tmp / "changed.csv"
        other.write_bytes(self.csv.read_bytes().replace(
            b"probe,billing,refund payment", b"probe,access,invoice invoice"))
        changed = text_lab.run(other, classes=self.classes, out=self.tmp / "other")
        self.assertEqual(result["digest"], changed["digest"])
        self.assertNotEqual(result["source_sha256"], changed["source_sha256"])

    def test_exact_vectors_count_rows_across_groups_and_duplicate_probes(self):
        # Reordering, repeated counts, both roles, different labels, unseen duplicates.
        self.csv.write_bytes(b"""id,role,label,text
d,forget,billing,blue sky
p1,probe,access,sky blue
r,train,access,rain cloud
p2,probe,billing,cloud rain
b,train,billing,green field
c,forget,access,green field
p3,probe,access,field green
p4,probe,billing,field field green green
p5,probe,billing,lake shore
p6,probe,access,shore lake
""")
        result = self.cli("run", self.csv, "--classes", *self.classes, "--out", self.out)
        audit = dict(probe_rows=6, matching_forget_rows=3, matching_retain_rows=3,
                     matching_both_rows=2, matching_training_rows=4, duplicate_probe_rows=2,
                     distinct_unseen_vectors=1, has_training_overlap=True, has_duplicate_probes=True,
                     all_probes_overlap=False)
        self.assertEqual(result["probe_vector_audit"], audit)
        self.assertIn("4/6", result["probe_vector_summary"])
        self.assertNotIn("blue", json.dumps(result))
        self.assertEqual(result, text_lab.check(out=self.out, expected=result["receipt_sha256"]))
        self.assertEqual(text_lab.predict("sky", out=self.out)["probe_vector_audit"], audit)
        # Token sequence repeats remain invalid even when the class is different.
        self.csv.write_bytes(self.csv.read_bytes().replace(b"sky blue", b"BLUE! sky"))
        with self.assertRaisesRegex(ValueError, "training token sequence"):
            text_lab.run(self.csv, classes=self.classes, out=self.tmp / "reject")

    def test_hash_collisions_can_cover_every_probe_without_invalidating_refit(self):
        result = text_lab.run(self.csv, classes=self.classes, out=self.out, width=1)
        self.assertEqual(result["status"], "exported")
        self.assertTrue(result["verified"])
        self.assertTrue(result["comparison"]["matches_reference"])
        self.assertEqual(result["probe_vector_audit"], dict(
            probe_rows=2, matching_forget_rows=2, matching_retain_rows=2, matching_both_rows=2,
            matching_training_rows=2, duplicate_probe_rows=1, distinct_unseen_vectors=0,
            has_training_overlap=True, has_duplicate_probes=True, all_probes_overlap=True))
        self.assertEqual(result, text_lab.check(out=self.out))
        # The trusted pin relays the original audit without opening the source copies.
        for name in ("source.csv", "source.npz"):
            (self.out / name).rename(self.tmp / name)
        answer = text_lab.predict("login", out=self.out, expected=result["receipt_sha256"])
        self.assertEqual(answer["probe_vector_audit"], result["probe_vector_audit"])

    def _replace_receipt(self, record):
        record = dict(record)
        record.pop("checksum")
        raw = canonical(dict(record, checksum=sha256(canonical(record)).hexdigest())) + b"\n"
        (self.out / "receipt.json").write_bytes(raw)
        return sha256(raw).hexdigest()

    def test_replay_recounts_vectors_and_pinned_prediction_checks_integrity(self):
        result = text_lab.run(self.csv, classes=self.classes, out=self.out)
        record = json.loads((self.out / "receipt.json").read_bytes())
        audit = record["probe_vector_audit"]
        # A plausible but false count must fail replay even with a new checksum.
        false_count = dict(audit, duplicate_probe_rows=1, has_duplicate_probes=True, distinct_unseen_vectors=1)
        self._replace_receipt(dict(record, probe_vector_audit=false_count))
        with self.assertRaisesRegex(ValueError, "probe vector audit"):
            text_lab.check(out=self.out)
        with self.assertRaisesRegex(ValueError, "trusted digest"):
            text_lab.predict("login", out=self.out, expected=result["receipt_sha256"])
        for change in (dict(duplicate_probe_rows=True), dict(probe_rows=3),
                       dict(matching_both_rows=1), dict(has_training_overlap=0),
                       dict(all_probes_overlap=True), dict(extra="private")):
            changed = dict(record, probe_vector_audit=dict(audit, **change))
            pin = self._replace_receipt(changed)
            with self.assertRaisesRegex(ValueError, "probe vector audit"):
                text_lab.predict("login", out=self.out, expected=pin)
            with self.assertRaisesRegex(ValueError, "probe vector audit"):
                text_lab.check(out=self.out)

    def test_legacy_receipt_remains_unaudited_and_preserves_original_pin(self):
        text_lab.run(self.csv, classes=self.classes, out=self.out)
        record = json.loads((self.out / "receipt.json").read_bytes())
        audit = record.pop("probe_vector_audit")
        for invalid in (record, dict(record, format="wsp.text.v1", probe_vector_audit=audit)):
            pin = self._replace_receipt(invalid)
            with self.assertRaisesRegex(ValueError, "receipt version"):
                text_lab.check(out=self.out)
            with self.assertRaisesRegex(ValueError, "receipt version"):
                text_lab.predict("login", out=self.out, expected=pin)
        pin = self._replace_receipt(dict(record, format="wsp.text.v1"))
        replay = text_lab.check(out=self.out, expected=pin)
        self.assertEqual(replay["format"], "wsp.text.v1")
        answer = text_lab.predict("login", out=self.out, expected=pin)
        for result in (replay, answer):
            self.assertEqual(result["receipt_sha256"], pin)
            self.assertIsNone(result["probe_vector_audit"])
            self.assertIn("no probe vector audit", result["probe_vector_summary"])
        self.assertEqual(sha256((self.out / "receipt.json").read_bytes()).hexdigest(), pin)

    def test_pinned_readback_skips_refit_and_checks_both_receipts_and_head(self):
        result = text_lab.run(self.csv, classes=self.classes, out=self.out)
        pin = result["receipt_sha256"]
        receipt = self.out / "receipt.json"
        self.assertEqual(sha256(receipt.read_bytes()).hexdigest(), pin)
        with patch.object(removal, "check", side_effect=AssertionError("unexpected refit")):
            answer = text_lab.predict("refund", out=self.out, expected=pin)
        self.assertEqual(answer["label"], "billing")
        for path in (receipt, self.out / "removal" / "receipt.json", self.head):
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.assertRaises(ValueError):
                text_lab.predict("refund", out=self.out, expected=pin)
            with self.assertRaises(ValueError):
                text_lab.check(out=self.out, expected=pin)
            path.write_bytes(original)
        with self.assertRaises(ValueError):
            text_lab.predict("login", out=self.out, expected="0" * 64)
        with self.assertRaises(ValueError):
            text_lab.check(out=self.out, expected=result["removal_receipt_sha256"])

    def test_rebuild_from_snapshot_detects_changed_ids_and_role_mismatch(self):
        result = text_lab.run(self.csv, classes=self.classes, out=self.out)
        self.csv.write_bytes(b"external source is no longer needed")
        self.assertEqual(result, text_lab.check(out=self.out))
        copy = self.out / "source.csv"
        raw = copy.read_bytes()
        copy.write_bytes(raw.replace(b"d1,", b"other,"))
        with self.assertRaises(ValueError):
            text_lab.check(out=self.out)
        copy.write_bytes(raw.replace(b"d1,forget", b"d1,train"))
        receipt = self.out / "receipt.json"
        record = json.loads(receipt.read_bytes())
        record.pop("checksum")
        record["csv_sha256"] = sha256(copy.read_bytes()).hexdigest()
        receipt.write_bytes(canonical(dict(record, checksum=sha256(canonical(record)).hexdigest())) + b"\n")
        with self.assertRaisesRegex(ValueError, "feature bundle"):
            text_lab.check(out=self.out)

    def test_small_penalty_can_withhold_head(self):
        result = text_lab.run(self.csv, classes=self.classes, out=self.out, width=16, penalty=1e-10)
        self.assertEqual(result["status"], "held")
        self.assertEqual(result["probe_vector_audit"]["probe_rows"], 2)
        self.assertFalse(self.head.exists())
        self.assertEqual(text_lab.check(out=self.out), result)
        for pin in (None, result["receipt_sha256"]):
            with self.assertRaisesRegex(ValueError, "approved"):
                text_lab.predict("login", out=self.out, expected=pin)

    def test_interrupt_and_forged_transform_are_rejected(self):
        with patch.object(removal, "run", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            text_lab.run(self.csv, classes=self.classes, out=self.out)
        self.assertTrue((self.out / "failure.json").is_file())
        self.assertFalse((self.out / "receipt.json").exists())
        with self.assertRaisesRegex(ValueError, "failed"):
            text_lab.check(out=self.out)
        other = self.tmp / "complete"
        text_lab.run(self.csv, classes=self.classes, out=other)
        receipt = other / "receipt.json"
        record = json.loads(receipt.read_bytes())
        record.pop("checksum")
        record["transform"]["bucket"] = "different rule"
        receipt.write_bytes(canonical(dict(record, checksum=sha256(canonical(record)).hexdigest())) + b"\n")
        with self.assertRaisesRegex(ValueError, "unsupported feature"):
            text_lab.check(out=other)

    def test_invalid_inputs_are_rejected_before_writing(self):
        original = self.csv.read_bytes()
        for bad in (original.replace(b"id,role", b"role,id"),
                    original.replace(b"p1,", b"t1,"),
                    original.replace(b",probe,", b",train,"),
                    original.replace(b",forget,", b",train,"),
                    original.replace(b",train,", b",forget,"),
                    original.replace(b"t1,train", b"t1,test"),
                    original.replace(b"refund payment", b"INVOICE, payment"),
                    original.replace(b"refund payment", b"INVOICE! payment"),
                    original.replace(b"refund payment", b"!!!"),
                    original.replace(b"reset login", b"x" * 4097),
                    original + b"\xff"):
            self.csv.write_bytes(bad)
            with self.assertRaises(ValueError):
                text_lab.run(self.csv, classes=self.classes, out=self.out)
        self.csv.write_bytes(original)
        for classes in (None, "billing", ["billing"], ["billing", "billing"], ["access", "other"]):
            with self.assertRaises(ValueError):
                text_lab.run(self.csv, classes=classes, out=self.out)
        for width in (True, -1, 0, 257, 1.2):
            with self.assertRaises(ValueError):
                text_lab.run(self.csv, classes=self.classes, out=self.out, width=width)
        with self.assertRaises(ValueError):
            text_lab.run(self.csv, classes=self.classes, out=self.out, root=self.out / "display")
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
