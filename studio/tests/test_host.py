"""Offline classifier fixtures and the actual line-oriented agent boundary."""

import json
from pathlib import Path
from subprocess import PIPE, Popen
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from wsp_studio import inspect_run
from wsp_studio.host import check, sample, serve
from wsp_studio.record import canonical
from wsp_studio.tensors import Patch, Weights

GOOD = [[0, 1, 1.25]]
BAD = [[0, 1, 2]]


class HostTests(unittest.TestCase):
    def setUp(self):
        d = Path(self.enterContext(TemporaryDirectory()))
        self.task, self.root, self.out = d / "subject.json", d / "display", d / "private"
        sample(self.task)

    def open_host(self, *flags):
        self.process = self.enterContext(Popen(
            [sys.executable, "-B", "-m", "wsp_studio", "host", str(self.task),
             "--root", str(self.root), "--out", str(self.out), *flags],
            stdin=PIPE, stdout=PIPE, stderr=PIPE,
        ))
        greeting = self.receive()
        self.assertEqual(greeting["op"], "open")
        self.assertEqual(greeting["current"], greeting["base"])
        self.assertFalse(greeting["done"])
        return greeting

    def receive(self):
        raw = self.process.stdout.readline()
        if not raw:
            self.fail(self.process.stderr.read().decode())
        self.state = json.loads(raw)
        if self.state["done"]:
            self.assertEqual(self.process.wait(timeout=8), 0)
            self.assertEqual(self.process.stdout.read(), b"")
        return self.state

    def send(self, op, **fields):
        fields.setdefault("head", self.state["head"])
        if op == "try":
            fields.setdefault("parent", self.state["current"])
        if op == "retain":
            fields.setdefault("patch", self.state["pending"])
        return self.line(canonical(dict(op=op, **fields)) + b"\n")

    def line(self, raw):
        old = self.state["head"]
        self.process.stdin.write(raw)
        self.process.stdin.flush()
        reply = self.receive()
        self.assertNotEqual(reply["head"], old)
        return reply

    def verify(self, decision, rows):
        summary = check(self.task, self.out, self.root)
        self.assertEqual(summary["status"], "verified")
        self.assertEqual(summary["decision"], decision)
        self.assertEqual(summary["head"], self.state["head"])
        self.assertEqual(summary["replay_rows"], rows)
        for key in ("started_rows", "logical_rows", "completed_rows"):
            self.assertEqual(summary["cost"][key], rows)
        return summary

    def test_equal_protected_accuracy_hides_a_regression(self):
        start = self.open_host("--tries", "2", "--cells", "2")
        self.assertEqual(inspect_run(self.root, start["id"])["actor"], "Local JSON client")
        self.assertEqual(self.send("inspect", what="weights")["items"], [[1, 0], [0, 1]])
        p1 = self.send("inspect", what="rows", start=1, limit=1)["items"]
        self.assertEqual(p1, [dict(id="p1", group="protected", x=[2, -1], y=0,
                                   prediction=0, margin=3)])
        bad = self.send("try", edits=BAD)
        self.assertFalse(bad["eligible"])
        self.assertEqual(bad["current"], start["base"])
        group = bad["counts"]["groups"]["protected"]
        self.assertEqual([group[k] for k in ("before_correct", "after_correct", "lost", "fixed")],
                         [2, 2, 1, 1])
        self.assertEqual([r["id"] for r in bad["pairs"] if r["before"] and not r["after"]], ["p1"])
        self.assertFalse(self.send("finish")["ok"])
        self.assertIsNone(self.send("rollback")["pending"])
        winner = self.send("try", edits=GOOD)
        self.assertTrue(winner["eligible"])
        self.assertEqual(self.send("retain")["current"], winner["candidate"])
        saved = self.send("finish")
        self.assertEqual(saved["decision"], "saved")
        self.assertEqual(saved["base"], start["base"])
        verified = self.verify("saved", 16)
        self.assertEqual(verified["cost"]["invalid_turns"], 1)
        self.assertEqual(verified["cost"]["tries"], 2)
        model = Weights.load(self.out / "head.npz")
        patch = Patch.load(self.out / "patch.npz")
        np.testing.assert_array_equal(model["readout.weight"], [[1, 1.25], [0, 1]])
        model.revert(patch)
        self.assertEqual(model.digest, start["base"])
        model.apply(patch)
        self.assertEqual(model.digest, verified["current"])
        self.assertEqual(verified["current"], winner["candidate"])

    def test_explicit_tutorial_label_is_bound_to_private_receipt(self):
        start = self.open_host("--scripted")
        self.assertEqual(inspect_run(self.root, start["id"])["actor"],
                         "Scripted tutorial · No model calls")
        self.send("try", edits=GOOD)
        self.send("retain")
        self.send("finish")
        self.verify("saved", 12)
        receipt = self.out / "receipt.json"
        info = json.loads(receipt.read_bytes())
        self.assertIs(info["scripted"], True)
        for forged in (False, 1, "true"):
            receipt.write_bytes(canonical(dict(info, scripted=forged)) + b"\n")
            with self.assertRaises(ValueError):
                check(self.task, self.out, self.root)

    def test_unsafe_branch_can_be_retained_but_never_exported(self):
        self.open_host()
        self.send("try", edits=BAD)
        unsafe = self.send("retain")
        self.assertFalse(unsafe["eligible"])
        self.assertEqual(self.send("finish")["decision"], "held")
        self.verify("held", 8)
        self.assertEqual([p.name for p in self.out.iterdir()], ["receipt.json"])

    def test_abstention_with_pending_does_not_publish(self):
        self.open_host()
        self.send("try", edits=GOOD)
        last = self.send("abstain")
        self.assertEqual(last["decision"], "abstained")
        self.assertIsNotNone(last["pending"])
        self.assertEqual(self.verify("abstained", 8)["files"], {})
        (self.out / "head.npz").write_bytes(b"unexpected")
        with self.assertRaises(ValueError):
            check(self.task, self.out, self.root)

    def test_stale_invalid_and_attempt_exhaustion(self):
        first = self.open_host("--tries", "3")
        self.assertFalse(self.send("try", edits=GOOD, parent="wrong")["ok"])
        self.assertFalse(self.send("try", edits=GOOD, head=first["head"])["ok"])
        self.assertFalse(self.send("try", edits=GOOD, metrics={"wins": 5})["ok"])
        full = self.send("try", edits=GOOD)
        self.assertFalse(full["ok"])
        self.assertEqual(full["left"]["tries"], 0)
        self.assertIsNone(full["pending"])
        self.send("finish")
        cost = self.verify("held", 4)["cost"]
        self.assertEqual((cost["tries"], cost["turns"], cost["invalid_turns"]), (3, 5, 4))

    def test_bad_values_duplicate_keys_signed_zero_and_rejected_fields(self):
        self.open_host("--tries", "12")
        for edits in ([], [[0, 1, 0]], [[0, 1, -0.0]], [[0, 1, True]], [[True, 1, 1]],
                      [[-1, 1, 2]], [[0, 2, 1]], GOOD + GOOD, [[0, 1, 2**60]]):
            with self.subTest(edits=edits):
                self.assertFalse(self.send("try", edits=edits)["ok"])
        self.assertFalse(self.line(b'{"op":"finish","op":"abstain"}\n')["ok"])
        self.assertFalse(self.line(b'{"op":NaN}\n')["ok"])
        self.assertFalse(self.send("inspect", what="rows", limit=33)["ok"])
        self.assertFalse(self.send("abstain", path="secret_marker")["ok"])
        self.send("abstain")
        self.assertEqual(self.verify("abstained", 4)["cost"]["invalid_turns"], 13)
        self.assertNotIn("secret_marker", (self.out / "receipt.json").read_text())

    def test_named_edits_reject_ambiguous_or_invalid_coordinates_and_bill_attempts(self):
        self.open_host("--tries", "16")
        cell = {"feature": 0, "class": 1, "value": 1.25}
        invalid = [[{"feature": 0, "value": 1}], [dict(cell, extra=1)], [cell, cell],
                   [cell, [1, 0, 2]], [[1, 0, 2], cell], [dict(cell, feature=True)],
                   [dict(cell, feature=0.0)], [dict(cell, feature=-1)], [dict(cell, feature=2)],
                   [dict(cell, **{"class": 2})], [dict(cell, value=False)],
                   [dict(cell, value="1.25")], [dict(cell, value=2**53)], [dict(cell, value=-0.0)]]
        for edits in invalid:
            with self.subTest(edits=edits):
                self.assertFalse(self.send("try", edits=edits)["ok"])
                self.assertIsNone(self.state["pending"])
        raw = canonical(dict(op="try", edits=[cell], parent=self.state["base"], head=self.state["head"]))
        self.assertFalse(self.line(raw.replace(b'"class"', b'"class":0,"class"') + b"\n")["ok"])
        # A duplicate key makes the entire JSON request unparseable, costing a turn only.
        self.assertEqual(self.state["left"]["tries"], 16 - len(invalid))
        raw = canonical(dict(op="try", edits=[cell], parent=self.state["base"], head=self.state["head"]))
        self.assertTrue(self.line(raw.ljust(65535) + b"\n")["eligible"])
        self.send("rollback")
        self.send("finish")
        cost = self.verify("held", 8)["cost"]
        self.assertEqual((cost["tries"], cost["invalid_turns"]), (len(invalid) + 1, len(invalid) + 1))

    def test_pending_identity_and_cumulative_cap(self):
        self.open_host("--cells", "1")
        first = self.send("try", edits=GOOD)
        self.assertFalse(self.send("retain", patch="unscored")["ok"])
        self.assertFalse(self.send("try", edits=BAD)["ok"])
        self.assertEqual(self.send("retain")["current"], first["candidate"])
        self.assertFalse(self.send("try", edits=[[1, 0, .1]])["ok"])
        self.assertEqual(self.send("rollback")["current"], first["base"])
        self.assertFalse(self.send("retain", patch=first["pending"])["ok"])
        self.send("finish")
        self.verify("held", 8)

    def test_multiple_retained_changes_save_one_base_relative_patch(self):
        base = self.open_host("--cells", "2")
        self.send("try", edits=[[1, 0, .1]])
        self.send("retain")
        self.send("try", edits=GOOD)
        self.assertEqual(self.send("retain")["depth"], 2)
        self.send("finish")
        self.verify("saved", 16)
        patch = Patch.load(self.out / "patch.npz")
        self.assertEqual(patch.parent, base["base"])
        self.assertEqual(patch.changes()[0]["changed"], 2)

    def test_budget_exhaustion_is_terminal(self):
        self.open_host("--turns", "1")
        self.assertEqual(self.send("try", edits=GOOD)["decision"], "failed")
        self.assertEqual(inspect_run(self.root, self.state["id"])["status"], "failed")
        self.assertFalse(any(self.out.iterdir()))

    def test_early_eof_is_not_acceptance(self):
        self.open_host()
        self.send("try", edits=GOOD)
        self.send("retain")
        self.process.stdin.close()
        final = self.receive()
        self.assertEqual(final["decision"], "failed")
        self.assertFalse(any(self.out.iterdir()))
        with self.assertRaises(FileExistsError):
            serve(self.task, root=self.root, out=self.out)

    def test_failure_keeps_scoring_charge_and_restoration(self):
        base = self.open_host()
        result = self.send("try", edits=[[0, 1, 1e308]])
        self.assertEqual(result["decision"], "failed")
        events = inspect_run(self.root, base["id"])["events"]
        self.assertEqual(sum(e["cost"].get("failed_rows", 0) for e in events), 4)
        self.assertEqual(sum(e["cost"].get("started_rows", 0) for e in events), 8)
        self.assertEqual(events[-1]["tags"]["state"], base["base"])
        self.assertFalse(any(self.out.iterdir()))

    def test_changed_task_aborts_before_export(self):
        self.open_host()
        self.send("try", edits=GOOD)
        self.send("retain")
        self.task.write_bytes(self.task.read_bytes() + b" ")
        self.assertEqual(self.send("finish")["decision"], "failed")
        self.assertFalse(any(self.out.iterdir()))

    def test_replay_checks_private_transcript_public_chain_task_and_both_files(self):
        data = json.loads(self.task.read_text())
        data["rows"][0]["id"] = "LOCAL-ID"
        self.task.write_bytes(canonical(data))
        info = self.open_host()
        self.send("inspect", what="rows", limit=1)
        self.send("try", edits=GOOD)
        self.send("retain")
        self.send("finish")
        self.verify("saved", 12)
        stream = self.root / (info["id"] + ".studio.jsonl")
        text = stream.read_text()
        self.assertNotIn("LOCAL-ID", text)
        self.assertNotIn(str(self.task), text)
        self.assertIn("row-001", text)
        receipt = self.out / "receipt.json"
        for file in (self.task, stream, self.out / "head.npz", self.out / "patch.npz"):
            original = file.read_bytes()
            file.write_bytes(original + b" ")
            with self.subTest(file=file.name), self.assertRaises(ValueError):
                check(self.task, self.out, self.root)
            file.write_bytes(original)
        raw = receipt.read_bytes()
        for mutate in (lambda d: d["cost"].update(turns=1),
                       lambda d: d["actions"][0].update(start=1),
                       lambda d: d["actions"][1].update(edits=BAD),
                       lambda d: d.update(head="0" * 64)):
            changed = json.loads(raw)
            mutate(changed)
            receipt.write_bytes(canonical(changed) + b"\n")
            with self.assertRaises(ValueError):
                check(self.task, self.out, self.root)
        receipt.write_bytes(raw)
        self.verify("saved", 12)

    def test_strict_task_and_budget_validation_and_exclusive_creation(self):
        with self.assertRaises(FileExistsError):
            sample(self.task)
        for kw in (dict(tries=17), dict(cells=0), dict(turns=True)):
            with self.assertRaises(ValueError):
                serve(self.task, root=self.root, out=self.out, **kw)
        raw = self.task.read_bytes()
        for bad in (raw.replace(b'"p1"', b'"p2"'), raw.replace(b'"protected"', b'"target"'),
                    raw.replace(b'"version":1', b'"version":true'),
                    raw.replace(b'"y":0', b'"y":2'), raw.replace(b'"x":[1,0]', b'"x":[1]'),
                    raw.replace(b'"weight"', b'"weight":[],"weight"')):
            self.assertNotEqual(raw, bad)
            self.task.write_bytes(bad)
            with self.assertRaises(ValueError):
                serve(self.task, root=self.root, out=self.out)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
