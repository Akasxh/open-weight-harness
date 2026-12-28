"""Synthetic weights and forwards only. No checkpoint or provider access."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

import lightweight
from wsp import Column, Session
from wsp.__main__ import main


class SessionTest(TestCase):
    def setUp(self):
        self.db = Path(self.enterContext(TemporaryDirectory())) / "study.db"
        model = self.model = lightweight.Lightweight.__new__(lightweight.Lightweight)
        model.down = [np.arange(2048, dtype=np.float32)[None, :] for _ in range(6)]
        model.tokenizer = SimpleNamespace(encode=lambda t: SimpleNamespace(ids=list(t)),
                                         decode=lambda ids: str(ids[0]))
        model.trace = Mock(side_effect=self.forward)
        self.enterContext(patch.object(lightweight, "Lightweight", return_value=model))
        self.c = Column(0, 17)
        self.base = model.digest()

    def forward(self, prompt):
        logits = [17, 1] if self.model.down[0][0, 17] == 17 else [12, 19]
        active = np.arange(6 * len(prompt) * 2048, dtype=np.float32)
        return np.array(logits), active.reshape(6, len(prompt), 2048)

    def test_bounds_before_mutation_or_reservation(self):
        for args in ((-1, 0), (6, 0), (True, 0), (0, -1), (0, 2048), (0, False),
                     (0, 1.0), (0, 256)):
            with self.assertRaises(ValueError):
                Column(*args)
        for limit in (0, True, 100_001):
            with self.assertRaises(ValueError):
                Session(self.db, limit)
        for path in ("", ":memory:", "file::memory:?cache=shared"):
            with self.assertRaisesRegex(ValueError, "persistent"):
                Session(path, 2)
        with Session(self.db, 2) as s:
            for prompt in ("", None, [], "x" * 129):
                with self.assertRaises(ValueError):
                    s.compare(self.c, prompt)
            for c in (Column(0, 255), (0, 1), None):
                with self.assertRaises(ValueError):
                    s.compare(c, "ok")
                with self.assertRaises(ValueError), s.branch(c):
                    self.fail()
            with s.branch(Column(0, 254)):
                self.assertEqual(s.weights(Column(0, 255)).tolist(), [254])
            self.assertEqual(s.state()["ledger_used"], 0)
            self.assertEqual(s.state()["editable_digest"], self.base)
            self.model.trace.assert_not_called()

    def test_detached_weights_and_overlapping_nested_rollback(self):
        with Session(self.db, 2) as s:
            s.weights(self.c)[:] = -1
            self.assertEqual(s.weights(self.c).tolist(), [17])
            with s.branch(self.c):
                parent = s.state()["editable_digest"]
                self.assertEqual(s.weights(self.c).tolist(), [18])
                with self.assertRaisesRegex(RuntimeError, "abort"):
                    with s.branch(Column(0, 18)):
                        self.assertEqual(s.weights(Column(0, 19)).tolist(), [17])
                        raise RuntimeError("abort")
                self.assertEqual(s.state()["editable_digest"], parent)
            self.assertEqual(s.state()["editable_digest"], self.base)

    def test_same_token_delta_and_cache_binds_current_state(self):
        with Session(self.db, 4) as s:
            before = s.trace(self.c, "abc")
            with s.branch(self.c):
                after = s.trace(self.c, "abc")
            pair = s.compare(self.c, "abc")
            self.assertEqual(before["activations"], [17, 2065, 4113])
            self.assertEqual(pair["before"]["token_id"], 0)
            self.assertEqual(pair["after"]["token_id"], 1)
            self.assertEqual(pair["after"]["editable_digest"], after["editable_digest"])
            self.assertNotEqual(before["request_sha256"], after["request_sha256"])
            self.assertTrue(pair["greedy_changed"])
            self.assertEqual(pair["logit_delta"], -5)
            self.assertEqual(s.state()["editable_digest"], self.base)
            self.assertEqual(s.state()["forwards_started"], 4)
        with Session(self.db, 4) as s:
            self.assertEqual(s.compare(self.c, "abc"), pair)
            self.assertEqual(s.state()["logical_examples"], 2)
            self.assertEqual(s.state()["executed_examples"], 0)
            self.assertEqual(s.state()["ledger_used"], 4)
            self.assertEqual(s.state()["max_tokens"], 128)
            self.assertEqual(self.model.trace.call_count, 4)
            with self.assertRaisesRegex(RuntimeError, "budget"):
                s.trace(self.c, "different")

    def test_pair_precharged_even_if_first_forward_fails(self):
        self.model.trace.side_effect = RuntimeError("first")
        with Session(self.db, 2) as s:
            for message in ("first", "unresolved"):
                with self.assertRaisesRegex(RuntimeError, message):
                    s.compare(self.c, "abc")
            self.assertEqual(s.state()["logical_examples"], 4)
            self.assertEqual(s.state()["executed_examples"], 2)
            self.assertEqual(s.state()["forwards_started"], 1)
            self.assertEqual(s.state()["failed_calls"], 2)
            self.assertEqual(s.state()["editable_digest"], self.base)

    def test_failed_second_forward_restores_parent_and_blocks_retry(self):
        self.model.trace.side_effect = [self.forward("abc"), RuntimeError("second")]
        with Session(self.db, 2) as s:
            with s.branch(Column(0, 18)):
                parent = s.state()["editable_digest"]
                for message in ("second", "unresolved"):
                    with self.assertRaisesRegex(RuntimeError, message):
                        s.compare(self.c, "abc")
                    self.assertEqual(s.state()["editable_digest"], parent)
                self.assertEqual(s.state()["ledger_used"], 2)
                self.assertEqual(self.model.trace.call_count, 2)
            self.assertEqual(s.state()["editable_digest"], self.base)

    def test_budget_and_nonfinite_observation(self):
        with Session(self.db, 1) as s:
            with self.assertRaisesRegex(RuntimeError, "budget"):
                s.compare(self.c, "abc")
            self.assertEqual(s.state()["ledger_used"], 0)
            self.model.trace.assert_not_called()
            logits, active = self.forward("abc")
            active[0, 0, 17] = np.nan
            self.model.trace.side_effect = [(logits, active)]
            with self.assertRaises(ValueError):
                s.trace(self.c, "abc")
            self.assertEqual(s.state()["ledger_used"], 1)

    def test_cli(self):
        flags = ["--ledger", str(self.db), "--limit", "3"]
        for action in ("weights", "trace", "compare"):
            prompt = [] if action == "weights" else ["abc"]
            with redirect_stdout(StringIO()) as out:
                self.assertEqual(main([action, "0", "17", *prompt, *flags]), 0)
            report = json.loads(out.getvalue())
            self.assertEqual(report["column"], {"layer": 0, "column": 17})
            self.assertEqual(report["state"]["editable_digest"], self.base)
        with redirect_stderr(StringIO()) as err:
            self.assertEqual(main(["compare", "0", "17", "different", *flags]), 1)
        self.assertNotIn("different", err.getvalue())
        self.assertEqual(json.loads(err.getvalue())["state"]["ledger_used"], 3)
