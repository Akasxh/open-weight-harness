"""End-to-end decision, reservation, replay and comparison checks. No model downloads."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from shutil import copytree
from subprocess import run
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from open_weight_harness import Study
from wsp_studio import study, study_pythia, study_repair
from wsp_studio.record import canonical, inspect_run
from studio.tests.test_study_pythia import Tiny


def _read(path):
    return json.loads(path.read_bytes())


def _hash(raw):
    return sha256(raw).hexdigest()


def _act(value):
    def choose(packet):
        if not packet["history"]:
            return {"op": "try", "edit": {"feature": 0, "class": 1, "value": value}}
        return {"op": "commit", "trial": 1}
    return choose


def _cli(*args, data=b"", code=0):
    p = run([sys.executable, "-B", "-m", "owh", "study", *map(str, args)],
            input=data, capture_output=True, timeout=15)
    if p.returncode != code:
        raise AssertionError((p.returncode, p.stderr[:500]))
    return p


class Studies(TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        self.root = self.tmp / "run"

    def test_the_same_loop_for_four_offline_studies(self):
        expected = dict(repair="supported", unlearn="refuted", heads="supported", patch="supported")
        self.assertEqual({x["template"] for x in Study.templates()}, set(expected) | {"pythia"})
        for name in expected:
            with self.subTest(template=name):
                out = self.tmp / name
                spec = Study.sample(name)
                job = Study.create(spec, out)
                spec["inputs"].clear()
                plan = job.plan()
                self.assertEqual(plan["spec"], Study.sample(name))
                self.assertEqual(Study.status(out)["status"], "planned")
                self.assertEqual(job.plan_sha256, _hash((out / "plan.json").read_bytes()))
                record = job.run()
                self.assertEqual(record["verdict"], expected[name])
                self.assertEqual(Study.status(out)["status"], "recorded")
                pin = record["receipt_sha256"]
                self.assertEqual(_hash((out / "receipt.json").read_bytes()), pin)
                checked = Study.check(out, expected=pin)
                self.assertTrue(checked["verified"])
                self.assertEqual(checked["verdict"], expected[name])
                self.assertEqual(checked["replay_actor_calls"], 0)
                self.assertEqual(checked["replay_spent"], record["spent"])
                self.assertTrue(all(v <= plan["limits"][k] for k, v in record["spent"].items()))
                view = inspect_run(out / "display", "study")
                final = view["events"][-1]
                self.assertEqual(final["title"], expected[name].capitalize())
                self.assertTrue(final["plots"])
                if name == "repair":
                    result = _read(out / "result.json")["result"]
                    self.assertEqual(final["pairs"], result["pairs"])
                    self.assertNotEqual(final["pairs"], result["baseline"]["pairs"])
                    self.assertTrue(result["one_shot"]["success"])
                if name == "unlearn":
                    self.assertNotIn(b"tray07", (out / "report.html").read_bytes())
                    self.assertIn("Refit to stale", final["tags"]["comparison"])
                with self.assertRaises(ValueError):
                    job.run()

    def test_checkpoint_path_with_in_memory_double(self):
        real = study.version
        with (patch.object(study, "version", side_effect=lambda k:
                           ("test" if k in ("tokenizers", "huggingface-hub") else real(k))),
              patch.object(study_pythia, "_SHAPE", (4, 3)),
              patch.object(study_pythia, "_load", side_effect=lambda _: Tiny()) as load):
            job = Study.create("pythia", self.root)
            with self.assertRaisesRegex(ValueError, "model-dir"):
                job.run()
            self.assertFalse(load.called)
            record = job.run(model_dir=self.tmp)
            self.assertEqual(record["verdict"], "supported")
            self.assertEqual(record["spent"]["forwards"], 27)
            with self.assertRaisesRegex(ValueError, "receipt"):
                Study.check(self.root, expected="0" * 64, model_dir=self.tmp)
            self.assertEqual(load.call_count, 2)
            self.assertTrue(Study.check(self.root, expected=record["receipt_sha256"],
                                        model_dir=self.tmp)["verified"])
            self.assertEqual(load.call_count, 4)
            self.assertIn("pythia-readout.json", record["artifacts"])

    def test_external_actor_cannot_mutate_the_packet_or_see_outer_cases(self):
        calls = []

        def actor(packet):
            raw = canonical(packet)
            self.assertNotIn(b"contrast", raw)
            self.assertNotIn(b"unrelated", {r["id"].encode() for r in packet["rows"]})
            self.assertEqual({r["group"] for r in packet["rows"]}, {"target", "protected"})
            reply = _act(2)(packet)
            packet.clear()
            calls.append(raw)
            return reply

        job = Study.create("repair", self.root, actor_id="client-21")
        with self.assertRaises(ValueError):
            job.run()
        r = job.run(actor=actor)
        self.assertEqual(r["verdict"], "refuted")
        self.assertFalse(r["artifacts"])
        self.assertEqual(_read(self.root / "result.json")["result"]["protected_losses"], 1)
        self.assertEqual(sum(map(len, calls)), r["packet_bytes"])
        (self.root / "check.json").touch()  # an operator's separate output is outside the receipt
        self.assertTrue(Study.check(self.root, expected=r["receipt_sha256"])["verified"])
        self.assertEqual(len(calls), 2)

    def test_abstention_is_an_outcome(self):
        for name in ("repair", "patch", "unlearn", "heads"):
            path = self.tmp / name
            record = Study.create(name, path, actor_id="test").run(actor=lambda _: dict(op="abstain"))
            self.assertEqual((record["verdict"], record["spent"]["turns"]), ("abstained", 1))
            self.assertFalse(record["artifacts"])
            self.assertTrue(Study.check(path, expected=record["receipt_sha256"])["verified"])

    def test_malformed_reply_and_interruption_preserve_turn_and_block_reuse(self):
        def interrupt(_):
            raise KeyboardInterrupt

        def late(_):
            raise TimeoutError

        for reason, actor in (
            ("invalid_action", lambda _: {"op": "try", "rationale": "DO NOT LOG"}),
            ("timeout", late), ("interrupted", interrupt),
        ):
            path = self.tmp / reason
            job = Study.create("repair", path, actor_id="local")
            with self.assertRaises((ValueError, TimeoutError, KeyboardInterrupt)):
                job.run(actor=actor)
            state = Study.status(path)
            self.assertEqual(state["status"], "failed")
            self.assertEqual(state["reason"], reason)
            self.assertEqual(state["reserved"]["turns"], 1)
            self.assertEqual(state["reserved"]["parent_rows"], 2)
            self.assertNotIn(b"DO NOT LOG", (path / "journal.jsonl").read_bytes())
            self.assertFalse((path / "receipt.json").exists())
            self.assertEqual(inspect_run(path / "display", "study")["status"], "failed")
            with self.assertRaises(ValueError):
                job.run(actor=_act(1.25))

    def test_invalid_edit_spends_a_trial_but_no_scoring_rows(self):
        edits = [("feature", 99), ("value", 0), ("value", 10**10),
                 ("value", 10**1700), ("feature", 10**1700)]
        for i, (field, value) in enumerate(edits):
            job = Study.create("repair", self.tmp / str(i), actor_id="test")
            def invalid(_):
                return dict(op="try", edit={"feature": 0, "class": 1, "value": 2, field: value})
            with self.assertRaises(study.InvalidAction):
                job.run(actor=invalid)
            state = Study.status(job.root)
            self.assertEqual(state["reason"], "invalid_action")
            self.assertEqual(state["reserved"], dict(turns=1, trials=1, parent_rows=2))

    def test_head_counts_use_the_sign_even_inside_the_mean_tolerance(self):
        from wsp_studio.study_view import _heads
        arms = {key: dict(drop=0.) for key in ("original", "source", "control")}
        report = dict(cases=[dict(id="a", did=5e-7, arms=arms)],
                      summary=dict(positive=1, negative=0, zero=0))
        _, data = _heads(dict(report=report, tolerance=1e-6))
        self.assertEqual(data["metrics"], {"Positive": 1, "Negative": 0, "Zero": 0})

    def test_check_accepts_only_an_independently_saved_run_summary(self):
        saved = self.tmp / "saved.json"
        raw = _cli("run", "repair", self.root).stdout
        saved.write_bytes(raw)
        args = ("check", self.root, "--receipt", saved)
        self.assertTrue(json.loads(_cli(*args).stdout)["verified"])
        saved.write_bytes(canonical(dict(json.loads(raw), verdict="refuted")))
        _cli(*args, code=2)
        self.assertFalse(Study.status(self.root)["verified"])

    def test_incomplete_receipt_is_never_recorded(self):
        job = Study.create("repair", self.root)
        (self.root / "journal.jsonl").write_bytes(b'{"reserve":{"turns":1}}\n{"packet":')
        s = Study.status(self.root)
        self.assertEqual(s["status"], "unfinished")
        self.assertTrue(s["partial_entry"])
        (self.root / "receipt.json").touch()
        self.assertEqual(Study.status(self.root)["status"], "incomplete_receipt")
        with self.assertRaises(ValueError):
            job.run()

    def test_plan_needs_its_pin_and_exact_runtime(self):
        job = Study.create("repair", self.root)
        with self.assertRaises(ValueError):
            Study.open(self.root, expected_plan="0" * 64)
        plan = job.plan()
        plan["limits"]["turns"] = 99
        bad = canonical(plan)
        (self.root / "plan.json").write_bytes(bad)
        with self.assertRaisesRegex(ValueError, "plan digest"):
            job.run()
        with self.assertRaisesRegex(ValueError, "limits"):
            Study.open(self.root, expected_plan=_hash(bad))
        self.assertFalse((self.root / "journal.jsonl").exists())

    def test_all_outputs_and_display_are_bound(self):
        pin = Study.create("repair", self.root).run()["receipt_sha256"]
        clean = copytree(self.root, self.tmp / "clean")
        self.assertTrue(Study.check(clean, expected=pin)["verified"])
        for i, item in enumerate(("report.html", "plan.json", "result.json", "journal.jsonl",
                                  "artifacts/repair.safetensors", "display/study.studio.jsonl",
                                  "receipt.json")):
            with self.subTest(item=item):
                path = copytree(self.root, self.tmp / str(i))
                with (path / item).open("ab") as f:
                    f.write(b" ")
                with self.assertRaises(ValueError):
                    Study.check(path, expected=pin)
                if item not in ("journal.jsonl", "plan.json"):
                    self.assertEqual(Study.status(path)["status"], "incomplete_receipt")

    def test_replay_recomputes_instead_of_just_rehashing(self):
        r = Study.create("repair", self.root).run()
        self.assertEqual(r["verdict"], "supported")
        data = _read(self.root / "result.json")
        data["result"]["verdict"] = "refuted"
        raw = canonical(data)
        (self.root / "result.json").write_bytes(raw)
        rec = _read(self.root / "receipt.json")
        rec["result_sha256"] = _hash(raw)
        new = canonical(rec)
        (self.root / "receipt.json").write_bytes(new)
        with self.assertRaisesRegex(ValueError, "did not reproduce"):
            Study.check(self.root, expected=_hash(new))

    def test_attempt_to_overspend_stops_before_acting(self):
        def exceed(_, ctx):
            ctx.charge(turns=4)
            self.fail("over budget")

        job = Study.create("repair", self.root)
        with patch.object(study_repair, "execute", side_effect=exceed):
            with self.assertRaisesRegex(ValueError, "budget"):
                job.run()
        self.assertEqual(Study.status(self.root)["reserved"], {})

    def test_compare_uses_identical_inputs_and_distinguishes_abstentions(self):
        def perform(name, feedback, fn, label="same"):
            path = self.tmp / name
            spec = Study.sample("repair")
            spec["inputs"]["feedback"] = feedback
            receipt = Study.create(spec, path, actor_id=label).run(actor=fn)
            return path, receipt["receipt_sha256"]

        def compare(a, b):
            return Study.compare(a[0], b[0], left_pin=a[1], right_pin=b[1])

        miss = perform("a", "totals", _act(2))
        win = perform("b", "pairs", _act(1.25))
        comparison = compare(win, miss)
        self.assertEqual(comparison["arms"]["totals"]["lost_ids"], ["contrast"])
        self.assertTrue(comparison["arms"]["pairs"]["safe_repair"])
        self.assertFalse(comparison["same_candidate"])
        self.assertFalse(comparison["both_abstained"])
        with self.assertRaises(ValueError):
            compare(miss, perform("c", "pairs", _act(2), "different"))
        with self.assertRaises(ValueError):
            compare(win, perform("d", "pairs", _act(2)))
        a = perform("e", "totals", lambda _: {"op": "abstain"})
        b = perform("f", "pairs", lambda _: {"op": "abstain"})
        comparison = compare(a, b)
        self.assertTrue(comparison["both_abstained"])
        self.assertIsNone(comparison["same_candidate"])

    def test_cli_stdin_terminal_receipt_and_replay(self):
        catalog = json.loads(_cli("list", "--json").stdout)
        self.assertEqual(catalog, Study.templates())
        self.assertEqual(json.loads(_cli("sample", "repair").stdout), Study.sample("repair"))
        plan = json.loads(_cli("plan", "repair", self.root, "--actor", "case-1", "--timeout", 29).stdout)
        argv = ("run", self.root, "--expected-plan", plan["plan_sha256"], "--stdio")
        _cli(*argv, "--timeout", 28, code=2)
        self.assertEqual(Study.status(self.root)["status"], "planned")
        reply = canonical(_act(1.25)({"history": []})) + b'\n{"op":"commit","trial":1}\n'
        p = _cli(*argv, data=reply)
        self.assertEqual([json.loads(row)["stage"] for row in p.stdout.splitlines()], ["try", "compare"])
        r = json.loads(p.stderr)
        self.assertEqual(r["actor"]["transport"], "stdio")
        self.assertEqual(r["actor"]["timeout_seconds"], 29)
        v = json.loads(_cli("check", self.root, "--expected", r["receipt_sha256"]).stdout)
        self.assertTrue(v["verified"])
        self.assertEqual(v["spent"]["turns"], 2)
        self.assertFalse(v["replay_actor_calls"])
        other = self.tmp / "other"
        spec = Study.sample("repair")
        spec["inputs"]["feedback"] = "totals"
        source = self.tmp / "task.json"
        source.write_bytes(canonical(spec))
        second = _cli("run", source, other, "--actor", "case-1", "--stdio", "--timeout", 25, data=reply)
        with self.assertRaisesRegex(ValueError, "timeout"):
            Study.compare(self.root, other, left_pin=r["receipt_sha256"],
                          right_pin=json.loads(second.stderr)["receipt_sha256"])

    def test_cli_malformed_actions_have_no_retry_and_no_raw_text(self):
        for i, raw in enumerate([b'not JSON SECRET', b'{"op":"abstain","op":"SECRET"}',
                                 b'{"op":"abstain","junk":"SECRET"}', b'{"op":"try","edit":1e999}']):
            path = self.tmp / str(i)
            result = _cli("run", "repair", path, "--actor", "a", "--stdio",
                          data=raw+b"\n", code=2)
            self.assertNotIn(b"SECRET", result.stderr + (path / "journal.jsonl").read_bytes())
            status = Study.status(path)
            self.assertEqual(status["reserved"]["turns"], 1)
            self.assertEqual(status["reason"], "invalid_action")

    def test_catalog_and_preflight_do_not_load_subjects(self):
        with patch.object(study_pythia, "_load") as load:
            self.assertTrue(Study.sample("pythia"))
            with self.assertRaises(ValueError):
                Study.create(dict(template="repair", inputs={}, spare=True), self.root)
            with self.assertRaises(ValueError):
                Study.create("heads", self.root, actor_id="/path/to/secret")
            self.assertFalse(self.root.exists())
            self.assertFalse(load.called)
