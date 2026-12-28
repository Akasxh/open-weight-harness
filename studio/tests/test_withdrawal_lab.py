"""Only independently created numeric fixtures and the fictional museum sample."""
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from wsp_studio import Run, inspect_run
from wsp_studio import retain_heads as heads
from wsp_studio import withdrawal_lab as lab
from wsp_studio.record import canonical


class WithdrawalLab(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.tmp / "input.json"
        self.out = self.tmp / "fresh"
        lab.sample(self.source)
        self.raw = self.source.read_bytes()
        self.task = json.loads(self.raw)

    def variant(self, name, data):
        path = self.tmp / name
        with path.open("xb") as f:
            f.write(data if type(data) is bytes else canonical(data))
        return path

    def test_flat_protection_hides_loss_and_duplicate_support(self):
        result = lab.run(self.source, self.out)
        self.assertEqual(result["status"], "verified")
        self.assertIsNone(result["selected"])
        self.assertEqual(tuple(result["outcomes"]), heads.RECIPES)
        self.assertNotIn("full", result["outcomes"])
        self.assertEqual(result["groups"], dict(base=3, keep=3, revoked=2, target=1, nearby=1, ordinary=2))
        direct = result["outcomes"]["direct"]
        self.assertEqual(direct["hits"]["target"], 1)
        rb = direct["comparisons"]["rollback"]
        self.assertEqual(rb["protected_hits"], 2)
        self.assertEqual(rb["protected_gain_ids"], ["r011"])
        self.assertEqual(rb["protected_loss_ids"], ["r010"])
        self.assertEqual(direct["comparisons"]["full"]["protected_losses"], 0)
        self.assertEqual(direct["comparisons"]["full"]["changed"], 1)
        self.assertEqual(result["duplicate_support"]["r005"]["copies"], ["r008"])
        self.assertEqual(result["duplicate_support"]["r007"]["copies"], [])
        self.assertEqual(result["full_hits"]["revoked"], 2)
        self.assertEqual(direct["hits"]["revoked"], 1)
        stream = inspect_run(self.out / "display", result["run_id"])
        self.assertEqual(stream["status"], "completed")
        self.assertEqual(stream["events"][0]["plots"][0]["x"], ["r005", "r007"])
        self.assertEqual(stream["events"][0]["plots"][0]["z"][0], [1, 0])
        ids = [f"r{i:03d}" for i in range(1, 13)]
        for event in stream["events"][2:8]:
            self.assertEqual([r["id"] for r in event["pairs"]], ids)
        self.assertIn("No class decisions changed", stream["events"][4]["note"])
        charged = Counter()
        for event in stream["events"]:
            charged.update(event["cost"])
        self.assertEqual(dict(charged), result["cost"])
        self.assertEqual(charged["solves"], 10)
        self.assertEqual(charged["fit_rows"], 58)
        self.assertEqual(charged["prediction_rows"], 168)
        verified = lab.check(self.source, self.out, expected=result["receipt_sha256"])
        self.assertEqual(verified.pop("check_cost")["prediction_rows"], 84)
        self.assertEqual(verified, result)
        self.assertEqual(self.source.read_bytes(), self.raw)
        with self.assertRaises(FileExistsError):
            lab.run(self.source, self.out)
        with self.assertRaises(FileExistsError):
            lab.sample(self.source)

    def test_fit_receives_only_allowed_ids_and_no_panel(self):
        with patch.object(heads, "fit", wraps=heads.fit) as fit:
            original = lab.run(self.source, self.out)
        self.assertEqual(fit.call_count, 2)
        for call in fit.call_args_list:
            self.assertEqual(call.args[1][0], ["Moon print on loan", "Moon print for delivery", "Brass festival pass"])
        # Change the revoked row only. All retained heads must be identical.
        task = deepcopy(self.task)
        task["additions"][3].update(text="Separate fictional request", x=[1, 0, 0, 1], y=0)
        other = lab.run(self.variant("changed", task), self.tmp / "other")
        for name in heads.RECIPES:
            self.assertEqual(original["heads"][name], other["heads"][name])
        self.assertNotEqual(original["heads"]["full"], other["heads"]["full"])

    def test_exact_duplicate_with_different_label_and_empty_keep(self):
        row = self.task["additions"][1]
        row.update(text="Moon print", x=[1, 0, 0, 0], y=1)
        self.task["withdraw"] = [r["id"] for r in self.task["additions"]]
        result = lab.run(self.variant("all", self.task), self.out)
        self.assertEqual(result["groups"]["keep"], 0)
        event = inspect_run(self.out / "display", result["run_id"])["events"][0]
        self.assertGreater(event["metrics"]["With a conflicting label"], 0)
        self.assertEqual(result["outcomes"]["direct"]["comparisons"]["rollback"]["changed"], 0)

    def test_private_inputs_and_features_stay_out_of_every_artifact(self):
        self.task["ordinary"][0].update(id="operator-only-ID", text="operator-only phrase </script>",
                                        x=[3.141592653589793, 1, 0, 0])
        lab.run(self.variant("private", self.task), self.out)
        files = [f for f in self.out.rglob("*") if f.is_file()]
        self.assertEqual(len(files), 3)
        for path in files:
            raw = path.read_bytes()
            for secret in (b"operator-only", b"Brass festival pass", b"3.141592653589793", b"pass-old"):
                self.assertNotIn(secret, raw)

    def test_reject_bad_ids_shapes_and_numbers(self):
        variants = []
        for ids in [[], ["missing"], ["print"], ["ticket", "ticket"], ["pickup"]]:
            variants.append(dict(self.task, withdraw=ids))
        for fields in [dict(id="ticket"), dict(id=" "), dict(x=[1]), dict(x=[True, 1, 2, 3]),
                       dict(x=[2**53, 1, 2, 3]), dict(y=2), dict(y=False), dict(text="\0"), dict(text="x"*4097)]:
            task = deepcopy(self.task)
            task["base"][0].update(**fields)
            variants.append(task)
        variants.extend([dict(self.task, classes=True), dict(self.task, target=[]),
                         self.raw.replace(b'"classes":2', b'"classes":2,"classes":2'),
                         self.raw.replace(b'"x":[1,', b'"x":[1e999,', 1), b"x" * ((4 << 20) + 1)])
        for i, data in enumerate(variants):
            with self.subTest(i=i), self.assertRaises(ValueError):
                lab.run(self.variant(str(i), data), self.out)
            self.assertFalse(self.out.exists())

    def test_source_identity_and_receipt_pin(self):
        lab.run(self.source, self.out)
        with self.assertRaises(ValueError):
            lab.check(self.source, self.out, expected="0" * 64)
        for i in range(3):
            task = deepcopy(self.task)
            rows = task["base"]
            if i == 0:
                rows[0]["id"], rows[1]["id"] = rows[1]["id"], rows[0]["id"]
            elif i == 1:
                rows.pop()
            else:
                rows[0]["x"][0] = .99
            with self.subTest(i=i), self.assertRaises(ValueError):
                lab.check(self.variant(f"source{i}", task), self.out)

    def test_bad_receipt_or_report(self):
        result = lab.run(self.source, self.out)
        for i, replaced in enumerate(("report.html", "receipt.json")):
            wrong = self.tmp / str(i)
            (wrong / "display").mkdir(parents=True)
            for f in self.out.rglob("*"):
                if f.is_file():
                    self.variant(wrong / f.relative_to(self.out), f.read_bytes() + (b" " if f.name == replaced else b""))
            with self.assertRaises(ValueError):
                lab.check(self.source, wrong, expected=result["receipt_sha256"])

    def test_valid_hash_chain_with_wrong_display_is_rejected(self):
        data = lab._load(self.source)
        fresh = lab._evaluate(data, rebuild=True)
        events, _ = lab._events(data, fresh)
        events[3]["metrics"]["Protected losses vs rollback"] = 0
        with Run(self.out / "display", **lab._META) as view:
            for event in events:
                view.emit(**event)
        with self.assertRaisesRegex(ValueError, "displayed evidence"):
            lab.check(self.source, self.out)

    def test_disagreement_charges_both_passes_and_fails_closed(self):
        evaluate = lab._evaluate

        def faulty(data, *, rebuild):
            result = evaluate(data, rebuild=rebuild)
            if rebuild:
                result["heads"]["direct"] = "altered"
            return result

        with patch.object(lab, "_evaluate", side_effect=faulty), self.assertRaises(ValueError):
            lab.run(self.source, self.out)
        run_id = next((self.out / "display").iterdir()).name.removesuffix(".studio.jsonl")
        record = inspect_run(self.out / "display", run_id)
        self.assertEqual(record["status"], "failed")
        self.assertEqual(sum(e["cost"].get("solves", 0) for e in record["events"]), 10)
        self.assertEqual(record["events"][-1]["cost"]["failed_passes"], 1)
        self.assertFalse((self.out / "receipt.json").exists())

    def test_cli(self):
        for op, paths in (("sample", [self.tmp / "sample"]), ("run", [self.source, self.out]),
                          ("check", [self.source, self.out])):
            with redirect_stdout(StringIO()) as output:
                self.assertEqual(lab.main([op, *map(str, paths)]), 0)
            self.assertIn("source_sha256", json.loads(output.getvalue()))
