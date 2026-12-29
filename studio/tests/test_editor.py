"""Actual finite host sessions with synthetic, non-model actors only."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.request import urlopen

from wsp_studio.agent import EditorSession
from wsp_studio.edit_desk import EditDesk
from wsp_studio import editor, host, inspect_run


BAD = '{"op":"try","edits":[[0,1,2]]}'
GOOD = '{"op":"try","edits":[[0,1,1.25]]}'
SAVE = '{"op":"save"}'
STOP = '{"op":"abstain"}'


class Script:
    def __init__(self, *replies):
        self.answers = iter(replies)
        self.identity = {"path": "/operator-only/actor"}
        self.usage, self.inputs = [], []

    def __call__(self, prompt):
        self.inputs.append(prompt)
        answer = next(self.answers)
        self.usage.append(dict(prompt_tokens=37, generated_tokens=None if isinstance(answer, Exception) else 12,
                               note="operator-only metadata"))
        if isinstance(answer, Exception):
            raise answer
        self.last_reply = "  " + answer
        return answer


class Editor(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        self.task, self.out = self.tmp / "sample.json", self.tmp / "fresh"
        host.sample(self.task)
        self.task.write_bytes(self.task.read_bytes().replace(b'"t"', b'"operator-only id"'))

    def summary(self, directory=None):
        return json.loads(((directory or self.out) / "summary.json").read_bytes())

    def records(self):
        return [json.loads(line) for line in (self.out / "ledger.jsonl").read_bytes().splitlines()]

    def test_trial_note_distinguishes_losses_from_net_change(self):
        from wsp_studio.record import tally
        # One target gain and two protected flips. Total protected hits are unchanged.
        pairs = [
            dict(id="t", group="target", before=False, after=True),
            dict(id="p1", group="protected", before=True, after=False),
            dict(id="p2", group="protected", before=False, after=True),
        ]
        self.assertIn("One protected answer became incorrect", editor._trial_note(tally(pairs)))
        pairs[1]["after"] = None
        note = editor._trial_note(tally(pairs))
        self.assertIn("could not be scored", note)
        self.assertNotIn("stayed correct", note)
        pairs[1]["after"] = True
        self.assertIn("stayed correct", editor._trial_note(tally(pairs)))
        pairs[1]["before"] = False
        self.assertIn("No original protected hits", editor._trial_note(tally(pairs)))

    def test_trial_note_tracks_net_hits_and_each_protected_loss(self):
        from wsp_studio.record import tally
        pairs = [
            dict(id="t1", group="target", before=True, after=False),
            dict(id="t2", group="target", before=False, after=True),
            dict(id="p1", group="protected", before=True, after=False),
            dict(id="p2", group="protected", before=True, after=False),
        ]
        self.assertEqual(editor._trial_note(tally(pairs)),
                         "Target hits 1 → 1. 2 protected answers became incorrect.")

    def test_two_trials_restore_parent_and_verify_saved_branch(self):
        original = self.task.read_bytes()
        actor = Script(BAD, GOOD, SAVE)
        result = editor.run(self.task, self.out, actor, source="scripted")
        self.assertEqual(result, self.summary())
        self.assertEqual(result["decision"], "saved")
        self.assertEqual(result["calls"], 3)
        self.assertEqual(result["trials"], 2)
        self.assertEqual(result["host_cost"]["completed_rows"], 16)
        self.assertEqual(result["verified"]["replay_rows"], 16)
        self.assertEqual(result["verified"], host.check(self.out / "task.json", self.out / "operator",
                                                       self.out / "display"))
        receipt = json.loads((self.out / "operator/receipt.json").read_bytes())
        self.assertEqual([r["op"] for r in receipt["actions"]],
                         ["inspect", "inspect", "try", "rollback", "try", "retain", "finish"])
        self.assertEqual([r["parent"] for r in receipt["actions"] if r["op"] == "try"], [receipt["base"]] * 2)
        self.assertEqual(self.task.read_bytes(), original)
        self.assertEqual((self.out / "task.json").read_bytes(), original)
        self.assertEqual((self.out / "ledger.jsonl").stat().st_mode & 0o077, 0)
        self.assertEqual(result["ledger_sha256"], sha256((self.out / "ledger.jsonl").read_bytes()).hexdigest())
        records = self.records()
        self.assertEqual([r["text"] for r in records if r["event"] == "ask"], actor.inputs)
        self.assertEqual([r["text"] for r in records if r["event"] == "return"], [BAD, GOOD, SAVE])
        self.assertEqual([r["raw_text"] for r in records if r["event"] == "return"][0], "  " + BAD)
        prompts = list(map(json.loads, actor.inputs))
        self.assertEqual([p["allowed"] for p in prompts],
                         [["try", "abstain"], ["try", "save", "abstain"], ["save", "abstain"]])
        self.assertEqual([p["pending"] for p in prompts], [None, 1, 2])
        self.assertEqual([p["calls_left"] for p in prompts], [3, 2, 1])
        self.assertEqual(prompts[1]["trials"][0]["pairs"][1:3], [[2, True, False], [3, False, True]])
        self.assertEqual([t["eligible"] for t in prompts[2]["trials"]], [False, True])
        self.assertTrue(all("operator-only" not in s and "\n" not in s for s in actor.inputs))
        self.assertNotIn(b"operator-only", (self.out / "report.html").read_bytes())
        self.assertEqual(result["report"]["runs"], 2)
        with self.assertRaises(FileExistsError):
            editor.run(self.task, self.out, actor)
        self.assertEqual(len(actor.inputs), 3)

    def test_save_honors_veto_and_abstain_is_explicit(self):
        for decision, replies in (("held", [BAD, SAVE]), ("abstained", [STOP]), ("abstained", [GOOD, STOP])):
            directory = self.tmp / (decision + str(len(replies)))
            result = editor.run(self.task, directory, Script(*replies))
            self.assertEqual(result["decision"], decision)
            self.assertEqual(result["verified"]["status"], "verified")
            self.assertEqual(result["host_status"], "completed")
            self.assertFalse((directory / "operator/head.npz").exists())

    def test_permuted_signed_zero_duplicate_stops_without_a_second_score(self):
        actor = Script('{"op":"try","edits":[[1,1,-0.0],[0,1,2]]}',
                       '{"op":"try","edits":[[0,1,2.0],[1,1,0]]}', SAVE)
        result = editor.run(self.task, self.out, actor)
        self.assertEqual(result["failure"], "duplicate_trial")
        self.assertEqual(result["host_status"], "failed")
        self.assertEqual(result["trials"], 1)
        self.assertEqual(result["host_cost"]["tries"], 1)
        self.assertEqual(result["calls"], 2)
        self.assertIsNone(result["verified"])
        self.assertFalse((self.out / "operator/head.npz").exists())

    def test_invalid_or_failed_call_never_retried_or_published(self):
        for i, reply in enumerate(("operator-only refusal", "{}", '{"op":"abstain","note":"operator-only"}',
                                   '{"op":"try","op":"abstain"}', STOP + "\n" + STOP, SAVE,
                                   EOFError("operator-only"), TimeoutError("operator-only"),
                                   RuntimeError("operator-only"))):
            with self.subTest(i=i):
                directory = self.tmp / str(i)
                result = editor.run(self.task, directory, Script(reply, STOP))
                self.assertEqual(result["decision"], "failed")
                self.assertEqual(result["calls"], 1)
                self.assertEqual(result["trials"], 0)
                self.assertEqual(result["host_status"], "failed")
                self.assertNotIn(b"operator-only", (directory / "report.html").read_bytes())
                record = inspect_run(directory / "display", result["actor_id"])
                self.assertEqual(record["status"], "failed")
                self.assertEqual(sum(e["cost"].get("Actor calls", 0) for e in record["events"]), 1)
                self.assertFalse(any("Prompt tokens" in e["cost"] for e in record["events"]))

    def test_local_usage_includes_unsuccessful_attempt(self):
        result = editor.run(self.task, self.out, Script(BAD, TimeoutError()), source="local")
        self.assertEqual(result["failure"], "timeout")
        last = [r for r in self.records() if r["event"] == "return"][-1]
        self.assertIsNone(last["text"])
        self.assertIsNone(last["raw_text"])
        costs = [e["cost"] for e in inspect_run(self.out / "display", result["actor_id"])["events"]]
        self.assertEqual(sum(c.get("Prompt tokens", 0) for c in costs), 74)
        self.assertEqual(sum(c.get("Generated tokens", 0) for c in costs), 12)
        self.assertEqual(sum(c.get("Generated tokens unknown (calls)", 0) for c in costs), 1)

    def test_strict_actions(self):
        for edits in ("[]", "[[0,0,2],[0,0,3]]", "[[0,0,2],[0,1,3],[1,1,4]]", "[[-1,0,0]]", "[[0,2,0]]",
                      "[[0,0,1]]", "[[true,1,2]]", "[[0,0,false]]", "[[0,1,NaN]]", "[[0,1,1e999]]"):
            with self.subTest(edits=edits), self.assertRaises(editor._Stop):
                editor._action('{"op":"try","edits":' + edits + '}', ["try"], [[1, 0], [0, 1]], set())

    def test_failed_checker_never_authorizes_files(self):
        with patch.object(host, "check", side_effect=ValueError("operator-only")):
            result = editor.run(self.task, self.out, Script(GOOD, SAVE))
        self.assertEqual(result["decision"], "failed")
        self.assertEqual(result["failure"], "verification_failed")
        self.assertIsNone(result["verified"])
        self.assertNotIn(b"operator-only", (self.out / "report.html").read_bytes())

    def command(self):
        return [sys.executable, "-B", "-m", "wsp_studio.editor", str(self.task), str(self.out), "--stdio"]

    def test_same_named_edit_across_stdio_host_and_mcp_desk(self):
        edits = [{"value": 1.25, "class": 1, "feature": 0}]
        cmd = json.dumps({"op": "try", "edits": edits})
        proc = subprocess.run(self.command(), input=cmd + "\n" + SAVE + "\n",
                              capture_output=True, text=True, timeout=8)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        first, last = map(json.loads, proc.stdout.splitlines())
        self.assertIn("feature first", " ".join(first["rules"]))
        trial, = last["trials"]
        legacy = [[0, 1, 1.25]]
        self.assertEqual(trial["edits"], legacy)
        self.assertEqual(trial["pairs"], [[1, False, True], [2, True, True],
                                         [3, False, False], [4, True, True]])

        direct, remote = self.tmp / "host", self.tmp / "desk"
        with EditorSession(self.task, root=direct / "display", out=direct / "operator") as client:
            scored = client.send("try", edits=edits)
            self.assertEqual(trial["pairs"], [[i, p["before"], p["after"]]
                                              for i, p in enumerate(scored["pairs"], 1)])
            client.send("retain")
            self.assertEqual(client.send("inspect", what="weights")["items"], [[1, 1.25], [0, 1]])
            self.assertEqual(client.send("finish")["decision"], "saved")

        with EditDesk(self.task, remote) as desk:
            # Copying a feature-first legacy triple to MCP changes another cell and loses p3.
            wrong = desk.try_edit(desk.status()["parent"], legacy)
            self.assertFalse(wrong["eligible"])
            self.assertEqual(wrong["protected_losses"], ["row-004"])
            self.assertEqual(wrong["target_gains"], [])
            back = desk.rollback(wrong["parent"])
            right = desk.try_edit(back["parent"], edits)
            self.assertEqual(right["history"][-1]["edits"], [[1, 0, 1.25]])
            self.assertEqual(right["target_gains"], ["row-001"])
            self.assertEqual(right["protected_losses"], [])
            self.assertEqual(right["current"], right["base"])
            self.assertEqual(right["candidate"], scored["candidate"])
            kept = desk.retain(right["parent"])
            self.assertTrue(desk.finish(kept["parent"])["inverse_verified"])

        for run in (direct, remote, self.out):
            checked = host.check(self.task, run / "operator", run / "display")
            self.assertEqual(checked["current"], scored["candidate"])
            self.assertEqual(checked["counts"], scored["counts"])
            receipt = run / "operator/receipt.json"
            self.assertFalse(receipt.stat().st_mode & 0o077)
            actions = json.loads(receipt.read_bytes())["actions"]
            self.assertEqual([a["edits"] for a in actions if a["op"] == "try"][-1], legacy)
            events = inspect_run(run / "display", checked["id"])["events"]
            final = [e["pairs"] for e in events if e["pairs"]][-1]
            self.assertEqual([[p["id"], p["before"], p["after"]] for p in final],
                             [[f"row-{i:03d}", b, a] for i, b, a in trial["pairs"]])

    def test_named_action_framing_and_duplicate_detection(self):
        raw = '{"op":"try","edits":[{"feature":0,"class":1,"value":1.25}]}'
        weight, seen = [[1, 0], [0, 1]], set()
        line = raw.ljust(65535) + "\n"
        self.assertEqual(editor._action(line, ["try"], weight, seen), json.loads(GOOD))
        with self.assertRaisesRegex(editor._Stop, "invalid_frame"):
            editor._action(" " + line, ["try"], weight, set())
        with self.assertRaisesRegex(editor._Stop, "duplicate_trial"):
            editor._action(GOOD, ["try"], weight, seen)
        for bad in (raw.replace('"class"', '"class":0,"class"'),
                    raw.replace("}]", "},[1,0,1.25]]"), raw.replace("1.25", "1e999")):
            with self.assertRaises(editor._Stop):
                editor._action(bad, ["try"], weight, set())

    def test_stdio_is_only_compact_observations(self):
        result = subprocess.run(self.command(), input=GOOD + "\n" + SAVE + "\n", capture_output=True,
                                text=True, timeout=8)
        self.assertEqual(result.returncode, 0, result.stderr)
        observations = list(map(json.loads, result.stdout.splitlines()))
        self.assertEqual([o["turn"] for o in observations], [1, 2])
        self.assertEqual(json.loads(result.stderr)["decision"], "saved")
        self.assertNotIn("operator-only", result.stdout + result.stderr)
        self.assertEqual(self.summary()["source"], "external")

    def test_partial_stdio_line_times_out(self):
        with subprocess.Popen(self.command() + ["--timeout", "1"], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as proc:
            json.loads(proc.stdout.readline())
            proc.stdin.write('{"op":')
            proc.stdin.flush()
            self.assertEqual(proc.wait(timeout=8), 1)
            self.assertEqual(json.loads(proc.stderr.read())["failure"], "timeout")
        self.assertEqual(self.summary()["calls"], 1)

    def test_watch_stays_on_loopback(self):
        with patch("webbrowser.open") as opened, patch.object(editor.sys, "stderr"):
            with editor._watch(self.tmp, True):
                url = opened.call_args.args[0]
                self.assertTrue(url.startswith("http://127.0.0.1:"))
                with urlopen(url, timeout=3) as response:
                    self.assertIn(b"watch-board", response.read())
