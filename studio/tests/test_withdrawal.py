"""Pinned, synthetic receipts only. No decoder, tokenizer or prompt dataset."""

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from wsp_studio import memory, residual_scores, withdrawal
from wsp_studio.record import Run, parse


class Withdrawal(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.root, self.out = self.folder / "show", self.folder / "private"
        self.out.mkdir()
        self.model = self.folder / "unused"
        self.enterContext(patch.object(memory.swap_lab, "load_local", side_effect=AssertionError))

    def receipt(self, *, verified=True, drift=True, truncate=False):
        with Run(self.root, task="fixture", title="Synthetic", actor="Test", kind="Development",
                 model="Table", goal="Exercise status", run_id="demo") as view:
            pass
        context = {"identity": {"vocab_size": 3}}
        branch = "b" * 64
        head = dict(format="owh.residual.v1", context=context, branch_sha256=branch,
                    ids=[1, 2], labels=["private-a", "private-b"], columns=list(range(128)),
                    values=[[0.0]*128]*2)
        digest = memory._save(self.out / "patch.json", head)
        roles = ["control", "early", "probe", "forget", "control", "late", "early"]
        parent = np.array([[2, 0, 0]]*7, np.float32)
        removed = parent.copy()
        removed[[1, 2, 3, 6], 1] = 3
        removed[5, 2] = 2  # Restricted winner, tied against a non-label token.
        if drift:
            removed[0, 1] = 3
        logits = {a: removed if a in ("removed", "reload", "refit") else parent
                  for a in residual_scores.ARMS}
        scores = residual_scores.summarize(logits, [1, 2], [-1, 0, 0, 0, -1, 1, 0], roles)
        if truncate:
            scores["changed"]["removed"].pop()
        data = dict(format="owh.withdrawal.v1", context=context, run_id=view.id, head=view.head,
                    scores=scores, roles=roles, verified=verified, patch_sha256=digest,
                    edits={"removed": {"branch_sha256": branch}})
        pin = memory._save(self.out / "receipt.json", data)
        self.flags = ["--out", self.out, "--receipt-sha256", pin]
        self.predict = ["predict", "--stdin", "--model-dir", self.model, *self.flags]
        return pin

    def invoke(self, *args):
        self.stdin, self.err = io.StringIO("sensitive-input\n"), io.StringIO()
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(self.err), patch.object(sys, "stdin", self.stdin):
            code = withdrawal.main(list(map(str, args)))
        self.assertNotIn("sensitive-input", out.getvalue() + self.err.getvalue())
        return code, parse(out.getvalue()) if out.getvalue() else None

    def test_status_separates_numerical_pass_and_drift(self):
        pin = self.receipt()
        result = withdrawal.status(self.out, pin, root=self.root)
        self.assertEqual(self.invoke("check", *self.flags, "--root", self.root), (0, result))
        self.assertTrue(result["numerical_replay_verified"])
        self.assertNotIn("verified", result)
        self.assertFalse(result["control_predictions_unchanged"])
        self.assertEqual((result["rows_inspected"], result["controls_inspected"],
                          result["controls_changed_vs_parent"]), (7, 2, 1))
        self.assertEqual((result["retained_correct"], result["retained_inspected"]), (2, 3))
        self.assertNotIn("private-a", repr(result))
        self.assertTrue(memory.check(self.out, pin)["verified"])

    def test_predict_warns_before_call_without_blocking(self):
        self.receipt()

        def predict(prompt, **kwargs):
            self.assertIn("1/2 unrelated controls", self.err.getvalue())
            self.assertEqual(prompt, "sensitive-input")
            self.assertEqual(kwargs["receipt_sha256"], self.flags[-1])
            return {"calls": 2}

        with patch.object(memory, "predict", side_effect=predict):
            code, result = self.invoke(*self.predict)
        self.assertEqual((code, result["calls"], result["controls_changed_vs_parent"]), (0, 2, 1))

    def test_held_even_if_controls_unchanged(self):
        self.receipt(verified=False, drift=False)
        with patch.object(memory, "predict", side_effect=AssertionError):
            code, result = self.invoke(*self.predict)
        self.assertEqual(self.stdin.tell(), 0)
        self.assertEqual(code, 1)
        self.assertFalse(result["numerical_replay_verified"])
        self.assertTrue(result["control_predictions_unchanged"])
        self.assertEqual(self.invoke("check", *self.flags), (1, result))

    def test_pins_required_before_prompt_or_call(self):
        self.receipt()
        with patch.object(memory, "predict", side_effect=AssertionError):
            self.assertEqual(self.invoke(*self.predict[:-1], "0"*64), (2, None))
            self.assertEqual(self.stdin.tell(), 0)
            self.assertEqual(self.invoke("check", *self.flags, "--root", self.model), (2, None))
            with (self.out / "patch.json").open("ab") as fp:
                fp.write(b" ")
            self.assertEqual(self.invoke(*self.predict), (2, None))
            self.assertEqual(self.stdin.tell(), 0)

    def test_bad_lengths_do_not_imply_preservation(self):
        self.receipt(truncate=True)
        self.assertEqual(self.invoke("check", *self.flags), (2, None))

    def test_sample_and_run_retain_flags_and_report(self):
        pin = self.receipt()
        path, report = self.folder / "example.json", self.folder / "report.html"
        with patch.object(memory, "sample", return_value={"synthetic": True}):
            code, sample = self.invoke("sample", path)
        self.assertEqual(code, 0)
        task = memory._read(path, sample["sha256"])
        checked = dict(memory.check(self.out, pin), report="summary")
        with patch.object(memory, "run", return_value=checked) as run:
            code, result = self.invoke("run", path, "--run-id", "demo", "--report", report,
                                       "--root", self.root, "--model-dir", self.model, "--out", self.out)
        run.assert_called_once_with(task, model_dir=self.model, out=self.out, root=self.root,
                                    report=report, run_id="demo")
        self.assertEqual(code, 0)
        self.assertEqual(result, dict(withdrawal.status(self.out, pin), report="summary"))

    def test_failed_prediction_does_not_echo_prompt(self):
        self.receipt(drift=False)
        with patch.object(memory, "predict", side_effect=RuntimeError("sensitive-input")):
            self.assertEqual(self.invoke(*self.predict), (2, None))
        self.assertIn("0/2 unrelated controls", self.err.getvalue())
        with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as exc:
            withdrawal.main([*map(str, self.predict), "sensitive-input"])
        self.assertEqual(exc.exception.code, 2)
        self.assertNotIn("sensitive-input", err.getvalue())
