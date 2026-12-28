"""Bounded local host subprocesses using only a temporary public toy classifier."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from wsp_studio import host, inspect_run
from wsp_studio.edit_desk import EditDesk
from wsp_studio.tensors import Patch, Weights


GOOD = [[1, 0, 1.25]]  # class, feature, absolute replacement
BAD = [[1, 0, 2]]


class EditDeskTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.task, self.out = root / "source.json", root / "operator-only"
        self.operator, self.display = self.out / "operator", self.out / "display"
        host.sample(self.task)
        # An ID that looks like a path must not be echoed to the caller.
        self.raw = b" " + self.task.read_bytes().replace(b'"t"', b'"/operator-only/id"')
        self.task.write_bytes(self.raw)

    def desk(self, **limits):
        return EditDesk(self.task, self.out, **limits)

    def test_trial_veto_then_save_and_inverse(self):
        with self.desk() as desk:
            start = desk.status()
            self.assertEqual(start["task_sha256"], sha256(self.raw).hexdigest())
            self.assertEqual((self.out / "task.json").read_bytes(), self.raw)
            self.assertFalse((self.out / "task.json").stat().st_mode & 0o077)
            self.assertEqual(start, desk.status())
            rows = desk.inspect("rows", offset=0, limit=2)
            self.assertEqual([r["id"] for r in rows["items"]], ["row-001", "row-002"])
            trial = desk.try_edit(rows["parent"], BAD)
            self.assertFalse(trial["eligible"])
            self.assertEqual(trial["target_gains"], ["row-001"])
            self.assertEqual(trial["protected_losses"], ["row-002"])
            self.assertEqual(trial["protected_gains"], ["row-003"])
            self.assertEqual(trial["current"], start["base"])
            self.assertNotEqual(trial["candidate"], start["base"])
            page = desk.inspect("weights", limit=1)
            self.assertEqual(page["items"], [[1, 0]])
            self.assertEqual(page["pending"], trial["pending"])
            discard = desk.rollback(page["parent"])
            self.assertIsNone(discard["pending"])
            self.assertEqual(discard["target_net"], 0)
            good = desk.try_edit(discard["parent"], GOOD)
            self.assertTrue(good["eligible"])
            self.assertEqual(good["history"][-1]["edits"], GOOD)
            kept = desk.retain(good["parent"])
            self.assertEqual(kept["current"], good["candidate"])
            self.assertFalse((self.operator / "head.npz").exists())
            page = desk.inspect("weights", limit=1)
            self.assertEqual(page["items"], [[1, 1.25]])
            result = desk.finish(page["parent"])
            self.assertEqual(result, desk.status())
            self.assertFalse(desk.rollback(result["parent"])["ok"])
        self.assertTrue(result["verified"] and result["saved"] and result["inverse_verified"])
        self.assertEqual(result["decision"], "saved")
        self.assertEqual(result["receipt_sha256"], sha256((self.operator / "receipt.json").read_bytes()).hexdigest())
        check = host.check(self.out / "task.json", self.operator, self.display)
        self.assertEqual(result["verification"], check)
        self.assertEqual(check["replay_rows"], 16)
        stream = inspect_run(self.display, result["id"])
        self.assertEqual((stream["status"], stream["head"]), ("completed", result["parent"]))
        self.assertNotIn("operator-only", json.dumps([stream, rows, result], allow_nan=False))
        model = Weights.load(self.operator / "head.npz")
        delta = Patch.load(self.operator / "patch.npz")
        self.assertEqual(delta.digest, result["patch"])
        model.revert(delta)
        self.assertEqual(model.digest, start["base"])
        self.assertEqual(self.task.read_bytes(), self.raw)

    def test_every_stale_mutation_is_rejected_and_paid(self):
        with self.desk() as desk:
            old = desk.status()["parent"]
            trial = desk.try_edit(old, GOOD)
            for act in (desk.retain, desk.rollback, desk.finish, lambda key: desk.try_edit(key, BAD)):
                reply = act(old)
                self.assertFalse(reply["ok"])
                self.assertIn("Stale", reply["error"])
                self.assertEqual((reply["current"], reply["pending"]), (trial["base"], trial["pending"]))
            self.assertEqual(reply["left"], {"turns": 19, "tries": 2})
            kept = desk.retain(reply["parent"])
            undone = desk.rollback(kept["parent"])
            self.assertEqual((undone["current"], undone["depth"]), (trial["base"], 0))
            self.assertFalse(desk.finish(old)["ok"])  # back to the original weight digest
            final = desk.finish(desk.status()["parent"])
        self.assertEqual(final["decision"], "held")
        self.assertFalse(final["saved"])
        self.assertEqual(final["verification"]["cost"]["invalid_turns"], 5)
        self.assertFalse((self.operator / "patch.npz").exists())

    def test_parallel_clients_share_one_head(self):
        with self.desk() as desk, ThreadPoolExecutor(2) as pool:
            head = desk.status()["parent"]
            attempts = list(pool.map(lambda edit: desk.try_edit(head, edit), (GOOD, BAD)))
            self.assertEqual(sum(a["ok"] for a in attempts), 1)
            self.assertEqual(desk.status()["left"]["tries"], 2)
            self.assertIn("Stale", next(a for a in attempts if not a["ok"])["error"])
            result = desk.rollback(desk.status()["parent"])
            self.assertTrue(desk.finish(result["parent"])["verified"])

    def test_bad_inputs_are_bounded_and_cannot_replace_a_pending_result(self):
        with self.desk() as desk:
            start = desk.status()
            start["left"].clear()
            self.assertEqual(desk.status()["left"]["tries"], 4)
            self.assertFalse(desk.inspect("rows", limit=1000)["ok"])
            for invalid in ([[True, 0, 0]], [[1, 0, float("nan")]], ["operator-only"*20000]):
                reply = desk.try_edit(desk.status()["parent"], invalid)
                self.assertFalse(reply["ok"])
                self.assertNotIn("operator-only", json.dumps(reply, allow_nan=False))
            trial = desk.try_edit(reply["parent"], BAD)
            self.assertEqual(trial["left"]["tries"], 0)
            blocked = desk.finish(trial["parent"])
            self.assertFalse(blocked["ok"])
            self.assertEqual(blocked["pending"], trial["pending"])
            kept = desk.retain(blocked["parent"])
            final = desk.finish(kept["parent"])
        self.assertEqual(final["decision"], "held")
        self.assertEqual(final["protected_losses"], ["row-002"])
        self.assertEqual(final["verification"]["cost"]["tries"], 4)

    def test_early_eof_never_saves_even_after_retain(self):
        desk = self.desk()
        with self.assertRaises(RuntimeError), desk:
            trial = desk.try_edit(desk.status()["parent"], GOOD)
            self.assertTrue(desk.retain(trial["parent"])["eligible"])
        final = desk.status()
        self.assertEqual(final["decision"], "failed")
        self.assertFalse(final["verified"] or final["saved"])
        stream = inspect_run(self.display, final["id"])
        self.assertEqual((stream["status"], stream["head"]), ("failed", final["parent"]))
        self.assertFalse(any(self.operator.iterdir()))

    def test_exhaustion_fails_without_receipt(self):
        with self.desk(turns=1) as desk:
            failed = desk.inspect("weights")
        self.assertTrue(failed["done"])
        self.assertEqual(failed["decision"], "failed")
        self.assertIsNone(failed["verification"])
        self.assertFalse(any(self.operator.iterdir()))

    def test_altered_private_task_is_detected(self):
        with self.desk() as desk:
            trial = desk.try_edit(desk.status()["parent"], GOOD)
            kept = desk.retain(trial["parent"])
            (self.out / "task.json").write_bytes(self.raw + b" ")
            final = desk.finish(kept["parent"])
        self.assertEqual(final["decision"], "failed")
        self.assertFalse(final["saved"])
        self.assertFalse((self.operator / "head.npz").exists())

    def test_checker_disagreement_withholds_the_decision_and_sanitizes_errors(self):
        with self.desk() as desk:
            with patch.object(host, "check", side_effect=ValueError(str(self.out))):
                result = desk.finish(desk.status()["parent"])
        self.assertNotIn(str(self.out), json.dumps(result))
        self.assertEqual(result["decision"], "failed")
        self.assertFalse(result["ok"] or result["verified"] or result["saved"])

    def test_fresh_output_and_validated_source(self):
        with self.assertRaises(ValueError):
            self.desk(tries=0)
        self.task.write_bytes(b"{}")
        with self.assertRaises(ValueError), self.desk():
            self.fail("accepted an invalid assignment")
        self.assertFalse(self.out.exists())
        self.task.write_bytes(self.raw)
        self.out.mkdir()
        with self.assertRaises(FileExistsError), self.desk():
            self.fail("accepted an existing directory")

    def test_unsolicited_checker_fields_cannot_reach_the_actor(self):
        verify = host.check

        def with_path(*args):
            return dict(verify(*args), file=str(self.out))

        with self.desk() as desk, patch.object(host, "check", side_effect=with_path):
            result = desk.finish(desk.status()["parent"])
        self.assertNotIn("operator-only", json.dumps(result))
        self.assertFalse(result["ok"] or result["history"][-1]["ok"])
        self.assertEqual(result["allowed"], [])

    def test_private_copy_stays_pinned_after_original_changes(self):
        with self.desk() as desk:
            start = desk.status()
            self.task.write_bytes(b"{}")
            self.assertIn("try_edit", start["allowed"])
            trial = desk.try_edit(start["parent"], GOOD)
            self.assertNotIn("finish", trial["allowed"])
            retained = desk.retain(trial["parent"])
            final = desk.finish(retained["parent"])
        self.assertTrue(final["saved"])
        self.assertEqual((self.out / "task.json").read_bytes(), self.raw)
        self.assertEqual(final["task_sha256"], sha256(self.raw).hexdigest())
        self.assertEqual(final["allowed"], [])
