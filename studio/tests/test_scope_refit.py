"""Synthetic population and tamper checks for the scope-bound classifier."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from wsp_studio import scope_refit, text_lab
from wsp_studio.record import canonical, inspect_run


def ledger():
    labels = ["firstclass", "secondclass"]
    records = []
    for code in "ABCDEFGH":
        content = {"B": "ALPHA!", "C": "alpha", "D": "alpha", "E": "alpha alpha",
                   "F": "beta", "G": "gamma", "H": "beta gamma"}.get(code, "alpha")
        records.append(dict(id=code, text=content, label=labels[int(code not in "ADE")],
                            source="internal-source", date="2030-01-01", batch="initial", replaces=None))
    retained = [dict(id=f"K{i}", text="beta", label=labels[1]) for i in range(1, 5)]
    probes = [dict(id=f"P{i}", text=("alpha " if i <= 4 else "gamma ") * (i+2),
                   label=labels[int(i > 4)]) for i in range(1, 9)]
    return dict(id="private-ledger", classes=labels, records=records, retained=retained, probes=probes)


class ScopeRefitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        self.data = ledger()
        self.out = self.tmp / "private"
        self.display = self.tmp / "display"

    def test_per_id_regrade_and_display_exclude_inputs(self):
        original = deepcopy(self.data)
        result = scope_refit.run(self.data, "AD", self.out, root=self.display)
        self.assertEqual(self.data, original)
        self.assertEqual(result["status"], "exported")
        self.assertEqual(result["ledger_sha256"], sha256(canonical(original)).hexdigest())
        self.assertEqual(result["receipt_sha256"], sha256((self.out / "receipt.json").read_bytes()).hexdigest())
        self.assertEqual(result["ids"], list("ABCDEFGH") + [f"K{i}" for i in range(1, 5)]
                         + [f"P{i}" for i in range(1, 9)])
        self.assertEqual([row["id"] for row in result["rows"]], result["ids"])
        kept, deleted, fresh = (result["groups"][key] for key in ("retain", "forget", "fresh"))
        self.assertEqual((kept["n"], deleted["n"], fresh["n"]), (10, 2, 8))
        self.assertEqual(kept["lost_ids"], ["E"])
        self.assertEqual(kept["fixed_ids"], ["B", "C"])
        self.assertEqual(deleted["lost_ids"], ["A", "D"])
        self.assertEqual(fresh["lost_ids"], ["P1", "P2", "P3", "P4"])
        self.assertEqual(result["flipped_ids"], list("ABCDE") + [f"P{i}" for i in range(1, 5)])
        self.assertAlmostEqual(result["max_score_drift"], .25)
        for row in result["rows"]:
            self.assertIs(row["after"], row["reference_correct"])
            self.assertEqual(row["changed"], row["before"] != row["after"])
        public = inspect_run(self.display, result["run"]["id"])
        for value in ("firstclass", "secondclass", "internal-source", "private-ledger", "alpha"):
            self.assertNotIn(value, json.dumps([public, result]))
        self.assertEqual(scope_refit.check(self.data, "AD", self.out, root=self.display,
                                          expected=result["receipt_sha256"]), result)
        with self.assertRaises(ValueError):
            scope_refit.check(self.data, "AD", self.out)
        for name in ("source.csv", "operator/source.csv", "operator/source.npz",
                     "operator/removal/head.npz", "receipt.json"):
            self.assertFalse((self.out / name).stat().st_mode & 0o077)

    def test_full_fit_tie_matches_producer_and_scatter_preserves_probe_ids(self):
        # These words hash to columns 4, 3, 1, then 5 through 13. The full
        # Gram solve ties on (e4 + e3)/sqrt(2). An augmented fit can round
        # toward class 1, concealing the loss after removing row A.
        words = "w23 w18 w12 w167 w105 w11 w139 w101 w19 w10 w4 w33".split()
        train = self.data["records"] + self.data["retained"]
        for i, (row, word) in enumerate(zip(train, words, strict=True)):
            row.update(text=word, label=self.data["classes"][i % 2])
        for row in self.data["probes"]:
            row.update(text="w23 w18", label=self.data["classes"][0])
        result = scope_refit.run(self.data, "A", self.out, root=self.display)
        self.assertEqual(result["status"], "exported")
        self.assertEqual(result["groups"]["fresh"]["lost_ids"], [f"P{i}" for i in range(1, 9)])
        for row in result["rows"][12:]:
            self.assertTrue(row["before"] and row["changed"])
            self.assertFalse(row["after"] or row["reference_correct"])
        self.assertEqual(scope_refit.check(self.data, "A", self.out, root=self.display), result)

    def test_copy_multiplicity_and_fields_are_distinct(self):
        result = scope_refit.run(self.data, "AD", self.out)
        copies = result["copies"]
        for key, retained in (("pairs", "C"), ("token_only_pairs", "B"), ("feature_only_pairs", "E")):
            self.assertEqual(copies[key], [
                dict(withdrawn=i, retained=retained, same_label=retained == "E") for i in "AD"])
        self.assertEqual(copies["retained_copies"]["ids"], ["C"])
        self.assertEqual(copies["withdrawn_with_copy"]["n"], 2)
        self.assertEqual(copies["withdrawn_without_copy"]["n"], 0)
        all_rows = scope_refit.run(self.data, "ABCDEFGH", self.tmp / "all")
        self.assertEqual(all_rows["groups"]["retain"]["ids"], ["K1", "K2", "K3", "K4"])
        self.assertEqual(all_rows["copies"]["withdrawn_with_copy"]["ids"], ["F"])
        self.assertEqual(all_rows["copies"]["retained_copies"]["n"], 4)

    def test_held_head_never_substitutes_reference_predictions(self):
        # Removing A leaves equally many first- and second-class alpha rows.
        # Induce a tiny reference preference for class 1 at that exact tie.
        original = np.linalg.lstsq
        col = int(text_lab.features("alpha", width=64).argmax())

        def tilt(design, target, **kwargs):
            w, *rest = original(design, target, **kwargs)
            if len(design) == 64 + 11:
                w[col, 1] = w[col, 0] + 5e-13
            return (w, *rest)

        with patch.object(np.linalg, "lstsq", side_effect=tilt):
            result = scope_refit.run(self.data, "A", self.out, root=self.display)
            self.assertEqual(result["status"], "held")
            self.assertTrue(result["verified"])
            self.assertIsNone(result["head_sha256"])
            self.assertIsNone(result["lost_ids"])
            self.assertIsNone(result["changed"])
            self.assertFalse((self.out / "operator" / "removal" / "head.npz").exists())
            self.assertTrue(all(r["after"] is None and r["changed"] is None for r in result["rows"]))
            self.assertEqual(scope_refit.check(self.data, "A", self.out, root=self.display), result)
        self.assertEqual(result["cost"]["run_total"]["solves"], 7)
        self.assertEqual(result["cost"]["check_only"]["solves"], 4)

    def test_cost_of_fresh_run_and_read_only_check(self):
        with patch.object(np.linalg, "lstsq", wraps=np.linalg.lstsq) as fit, \
                patch.object(np.linalg, "solve", wraps=np.linalg.solve) as solve:
            result = scope_refit.run(self.data, "AD", self.out)
            costs = result["cost"]
            self.assertEqual(costs["run_total"], dict(fit_rows=54, deletion_rows=4,
                                                     solves=6, probe_rows=180))
            self.assertEqual((fit.call_count, solve.call_count), (3, 3))
            self.assertEqual(fit.call_count + solve.call_count, costs["run_total"]["solves"])
            fit.reset_mock()
            solve.reset_mock()
            files = {p: p.read_bytes() for p in self.out.rglob("*") if p.is_file()}
            self.assertEqual(scope_refit.check(self.data, "AD", self.out), result)
            self.assertEqual(costs["check_only"], dict(fit_rows=32, deletion_rows=0,
                                                      solves=3, probe_rows=100))
            self.assertEqual((fit.call_count, solve.call_count), (2, 1))
            self.assertEqual(fit.call_count + solve.call_count, costs["check_only"]["solves"])
            self.assertEqual(files, {p: p.read_bytes() for p in self.out.rglob("*") if p.is_file()})

    def test_canonical_order_does_not_leak_probes_into_training(self):
        result = scope_refit.run(self.data, "AD", self.out)
        self.data["records"].reverse()
        self.data["retained"].reverse()
        self.data["probes"][0].update(text="beta beta gamma gamma", label="secondclass")
        other = scope_refit.run(self.data, "AD", self.tmp / "other")
        self.assertEqual(result["head_sha256"], other["head_sha256"])
        self.assertEqual(result["groups"]["forget"], other["groups"]["forget"])
        self.assertNotEqual(result["groups"]["fresh"], other["groups"]["fresh"])
        self.assertNotEqual(result["ledger_sha256"], other["ledger_sha256"])

    def test_external_pin_ledger_and_file_corruption(self):
        result = scope_refit.run(self.data, "AD", self.out)
        pin = result["receipt_sha256"]
        with self.assertRaises(ValueError):
            scope_refit.check(self.data, "A", self.out)
        with self.assertRaises(ValueError):
            scope_refit.check(self.data, "AD", self.out, expected=result["text_receipt_sha256"])
        for change in (lambda d: d["records"][0].update(date="2099-01-01"),
                       lambda d: d["classes"].reverse(), lambda d: d["records"].reverse()):
            other = deepcopy(self.data)
            change(other)
            with self.assertRaises(ValueError):
                scope_refit.check(other, "AD", self.out, expected=pin)
        for name in ("receipt.json", "source.csv", "operator/source.npz",
                     "operator/receipt.json", "operator/removal/head.npz"):
            path = self.out / name
            raw = path.read_bytes()
            path.write_bytes(raw + b"x")
            with self.assertRaises(ValueError):
                scope_refit.check(self.data, "AD", self.out, expected=pin)
            path.write_bytes(raw)
        with self.assertRaises(FileExistsError):
            scope_refit.run(self.data, "AD", self.out)

    def test_display_and_recomputed_fake_receipt_are_not_accepted(self):
        result = scope_refit.run(self.data, "AD", self.out, root=self.display)
        path = self.out / "receipt.json"
        original = path.read_bytes()
        forged = json.loads(original)
        forged.pop("checksum")
        forged["groups"]["retain"]["lost_ids"] = []
        path.write_bytes(canonical(dict(forged, checksum=sha256(canonical(forged)).hexdigest())) + b"\n")
        with self.assertRaisesRegex(ValueError, "independent replay"):
            scope_refit.check(self.data, "AD", self.out, root=self.display)
        path.write_bytes(original)
        stream = self.display / (result["run"]["id"] + ".studio.jsonl")
        stream.write_bytes(b"".join(stream.read_bytes().splitlines(keepends=True)[:-1]))
        with self.assertRaises(ValueError):
            scope_refit.check(self.data, "AD", self.out, root=self.display)

    def test_independent_transform_catches_wrong_bucket_rule(self):
        original = text_lab._vector
        with patch.object(text_lab, "_vector", side_effect=lambda *a: np.roll(original(*a), 1)), \
                self.assertRaisesRegex(ValueError, "per-ID reconstruction"):
            scope_refit.run(self.data, "AD", self.out)
        self.assertTrue((self.out / "failure.json").exists())
        self.assertFalse((self.out / "receipt.json").exists())
        with self.assertRaises(ValueError):
            scope_refit.check(self.data, "AD", self.out)

    def test_exact_inventory_and_selection(self):
        for bad in ("", "A A", "DA", "AAD", "abc", "I", "K1", "P1", None, ["A"]):
            with self.assertRaises(ValueError):
                scope_refit.run(self.data, bad, self.out)
        for change in (lambda d: d["records"].pop(), lambda d: d["retained"][0].update(id="K2"),
                       lambda d: d["records"][0].update(id="a"), lambda d: d["probes"][0].update(id="A"),
                       lambda d: d["classes"].pop(),
                       lambda d: d["records"][0].update(label="missing"),
                       lambda d: d["records"][0].pop("source")):
            other = deepcopy(self.data)
            change(other)
            with self.assertRaises(ValueError):
                scope_refit.run(other, "AD", self.out)
        with self.assertRaises(ValueError):
            scope_refit.run(self.data, "AD", self.out, root=self.out / "display")
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
