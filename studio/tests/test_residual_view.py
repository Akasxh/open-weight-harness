"""Opaque display checks on synthetic scores. No models, prompts or tokenizers."""
from tempfile import TemporaryDirectory
import json
import unittest

import numpy as np

from wsp_studio import Run, tally
from wsp_studio.residual_scores import ARMS, summarize
from wsp_studio.residual_view import emit


def panel():
    roles = ["early", "late", "control", "forget", "forget", "probe",
             "late", "late", "forget", "forget", "control"]
    # Interleave ungraded controls to catch accidental renumbering. The probe
    # always beats the restricted rival but loses to a third, unchanged score.
    values = {"parent": "00001010000", "early": "10000010001",
              "full": "11111011101", "removed": "1110000t110"}
    values.update(refit=values["removed"], restored=values["parent"],
                  reload=values["removed"], cold=values["parent"])
    logits = {}
    for arm in ARMS:
        a = np.zeros((len(roles), 3), dtype=np.float32)
        a[:, 0] = [{"0": -43.125, "1": 4, "t": 0}[code] for code in values[arm]]
        a[5, :] = [1, 0, 2]
        logits[arm] = a
    labels = [-1 if r == "control" else 0 for r in roles]
    scores = summarize(logits, [0, 1], labels, roles)
    scores["private"] = "do-not-export"
    report = dict(numeric_ok=True, native_mismatches=0, path="/private/never-export")
    return scores, report, roles


class ResidualView(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.view = Run(tmp.name, task="fit", title="Synthetic", model="Fixture",
                        actor="Test", kind="fixture", goal="Check the public summary")
        self.view.emit("score", "Existing measurement", cost={"Rows": 11})

    def display(self, scores, report, roles, *, verified=True, tied=True):
        emit(self.view, scores, report, roles, verified=verified, tied=tied)
        data = self.view.data()
        self.assertEqual(data["status"], "running")
        self.assertEqual(len(data["events"]), 7)
        self.assertEqual(data["events"][0]["cost"], {"Rows": 11})
        events = data["events"][1:]
        self.assertTrue(all(not e["cost"] and not e["changes"] for e in events))
        return events

    def test_linked_rows_and_separate_comparisons(self):
        scores, report, roles = panel()
        first, removal, rollback, restricted, controls, final = self.display(scores, report, roles)
        manifest = {f"r{i:03d}": r for i, r in enumerate(roles, 1) if r != "control"}
        for event in (first, removal, rollback, restricted, final):
            self.assertEqual(tally(event["pairs"], manifest)["total"]["invalid"], 0)
        self.assertEqual(first["metrics"]["New forget hits"], 2)
        self.assertEqual(removal["metrics"]["Newly taught hits lost"], 1)
        self.assertEqual(removal["metrics"]["Other forget hits lost"], 1)
        self.assertEqual(tally(removal["pairs"])["groups"]["forget"]["fixed"], 1)
        self.assertEqual(removal["plots"][0]["x"], ["r004", "r005", "r009", "r010"])
        self.assertEqual(rollback["metrics"]["Late gains over rollback"], 1)
        self.assertEqual(rollback["metrics"]["Late losses vs rollback"], 1)
        self.assertEqual(rollback["metrics"]["Full edit’s late gains kept"], 1)
        self.assertEqual(rollback["plots"][0]["z"][2], [1, -1, 0])
        self.assertEqual([p["id"] for p in restricted["pairs"] if p["before"] and not p["after"]], ["r006"])
        self.assertFalse(controls["pairs"])
        self.assertEqual(controls["plots"][0]["x"], ["r003", "r011"])
        self.assertEqual(controls["plots"][0]["z"][3], [1, 0])
        self.assertEqual(controls["metrics"]["New top after full edit"], 2)
        self.assertEqual(final["action"], "verify")
        self.assertIn("cannot establish privacy", final["note"])
        for private in ("do-not-export", "/private/", "-43.125", *scores["hashes"].values()):
            self.assertNotIn(private, json.dumps(self.view.data()))
        self.view.emit("decide", "Caller still owns the run")
        self.view.finish()

    def test_explicit_hold_despite_matching_grades(self):
        events = self.display(*panel(), verified=False, tied=False)
        self.assertEqual(events[0]["tags"]["Original tables"], "Separate")
        self.assertEqual(events[-1]["action"], "hold")
        self.assertEqual(events[-1]["metrics"]["Verified on this panel"], 0)

    def test_conflicting_evidence_never_publishes_a_pass(self):
        scores, report, roles = panel()
        report.update(numeric_ok=False, native_mismatches=1)
        self.assertEqual(self.display(scores, report, roles)[-1]["action"], "hold")

    def test_score_check_can_fail_despite_equal_grades(self):
        scores, report, roles = panel()
        scores["verified"] = False
        self.assertEqual(self.display(scores, report, roles)[-1]["action"], "hold")

    def test_visible_check_contradicts_stale_pass(self):
        scores, report, roles = panel()
        scores["checks"]["cold"].update(differing_rows=[2], equal=False)
        final = self.display(scores, report, roles)[-1]
        self.assertEqual(final["action"], "hold")
        self.assertEqual(final["metrics"]["Rows differing · cold vs parent"], 1)

    def test_large_group_is_neither_sampled_nor_pooled(self):
        roles = ["early", "late", "forget", "probe"] + ["control"] * 124
        logits = {a: np.zeros((128, 2), dtype=np.float32) for a in ARMS}
        scores = summarize(logits, [0, 1], [0] * 4 + [-1] * 124, roles)
        events = self.display(scores, dict(numeric_ok=True, native_mismatches=0), roles)
        self.assertIn("No new", events[1]["title"])
        self.assertEqual([i for p in events[4]["plots"] for i in p["x"]],
                         [f"r{i:03d}" for i in range(5, 129)])

    def test_malformed_inputs_rejected_before_any_append(self):
        for fault in ("role", "length", "control", "margin", "flag"):
            scores, report, roles = panel()
            if fault == "role":
                roles[0] = "secret-string"
            elif fault == "length":
                scores["changed"]["cold"].pop()
            elif fault == "control":
                scores["exact"]["full"][2] = False
            elif fault == "margin":
                scores["margin"]["refit"][1] = float("nan")
            else:
                report["numeric_ok"] = "secret-string"
            with self.subTest(fault=fault), self.assertRaises(ValueError) as caught:
                emit(self.view, scores, report, roles, verified=True, tied=False)
            self.assertNotIn("secret-string", str(caught.exception))
            self.assertEqual(self.view.step, 1)
