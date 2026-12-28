"""Public, deterministic fixtures only. No browser, socket, model or provider."""

from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch

from wsp_studio import editor, host, inspect_run, watch_example as example


class WatchExampleTest(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(TemporaryDirectory())) / "example"

    def read(self, name):
        return json.loads((self.out / name).read_bytes())

    def test_live_path_keeps_both_runs_and_replays_rollback(self):
        stdout = StringIO()
        with patch.object(editor, "_watch", return_value=nullcontext(None)) as observer, \
                patch.object(example, "sleep") as delay, redirect_stdout(stdout):
            self.assertEqual(example.main([str(self.out), "--watch"]), 0)
        display = self.out / "display"
        observer.assert_called_once_with(display, True)
        self.assertEqual(delay.call_args_list, [call(2)] * 3)

        command = json.loads(stdout.getvalue())
        result = self.read("summary.json")
        self.assertEqual(command["decision"], "saved")
        self.assertEqual((command["calls"], command["trials"], command["model_calls"]), (3, 2, 0))
        self.assertEqual(result["source"], "scripted")
        self.assertEqual(result["report"]["runs"], 2)
        report = Path(command["report"]).read_bytes()
        for source in ("actor", "host"):
            stream = inspect_run(display, command[source + "_id"])
            self.assertEqual(stream["head"], command[source + "_head"])
            self.assertEqual(stream["status"], "completed")
            self.assertIn(stream["id"].encode(), report)

        # The first proposal is legal and scored. A fixed and lost protected row cancel.
        actor = inspect_run(display, result["actor_id"])
        scored = [e for e in actor["events"] if e["action"] == "score"]
        protected = {p["id"]: (p["before"], p["after"])
                     for p in scored[0]["pairs"] if p["group"] == "protected"}
        self.assertEqual(protected, {"row-002": (True, False), "row-003": (False, True),
                                     "row-004": (True, True)})
        self.assertEqual([e["metrics"]["Protected losses"] for e in scored], [1, 0])
        self.assertEqual([e["metrics"]["Target gains"] for e in scored], [1, 1])

        receipt = self.read("operator/receipt.json")
        self.assertEqual([a["op"] for a in receipt["actions"]],
                         ["inspect", "inspect", "try", "rollback", "try", "retain", "finish"])
        edits = [a for a in receipt["actions"] if a["op"] == "try"]
        self.assertEqual([a["edits"] for a in edits], [[[0, 1, 2]], [[0, 1, 1.25]]])
        self.assertEqual([a["parent"] for a in edits], [receipt["base"]] * 2)
        checked = host.check(self.out / "task.json", self.out / "operator", display)
        self.assertEqual(checked, result["verified"])
        self.assertEqual((checked["replay_rows"], checked["cost"]["completed_rows"]), (16, 16))

    def test_uses_feedback_and_signed_feature_instead_of_replaying_constants(self):
        # The strongest feature is now negative, and the original cell is nonzero.
        packet = dict(weight=[[1, 0], [0, 1]], allowed=["try", "abstain"], trials=[], rows=[
            dict(id=1, group="target", x=[0, -1], y=1, margin=-1),
            dict(id=2, group="protected", x=[3, -4], y=0, margin=7),
            dict(id=3, group="protected", x=[1, -2], y=0, margin=3),
        ])

        def ask():
            return json.loads(example.choose(json.dumps(packet)))

        self.assertEqual(ask()["edits"], [[1, 1, -1]])
        packet["trials"].append(dict(eligible=False, pairs=[
            [1, False, True], [2, True, False], [3, True, False],
        ]))
        self.assertEqual(ask()["edits"], [[1, 1, -.25]])
        packet["rows"].pop()
        packet["trials"][0]["pairs"].pop()
        self.assertEqual(ask()["edits"], [[1, 1, -.375]])
        packet["rows"][1].update(x=[0, -4], margin=4)
        self.assertEqual(ask(), {"op": "abstain"})
        packet["trials"][0]["pairs"] = [[1, False, False], [2, True, True]]
        self.assertEqual(ask(), {"op": "abstain"})

    def test_duplicate_keeps_failure_without_export_or_retry(self):
        with patch.object(example, "choose", return_value='{"op":"try","edits":[[0,1,2]]}') as callback, \
                patch.object(example, "sleep") as delay, redirect_stdout(StringIO()):
            self.assertEqual(example.main([str(self.out)]), 1)
        delay.assert_not_called()
        self.assertEqual(callback.call_count, 2)
        result = self.read("summary.json")
        self.assertEqual((result["decision"], result["failure"]), ("failed", "duplicate_trial"))
        self.assertEqual((result["trials"], result["host_cost"]["tries"]), (1, 1))
        self.assertIsNone(result["verified"])
        self.assertTrue((self.out / "ledger.jsonl").is_file())
        self.assertTrue((self.out / "report.html").is_file())
        for source in ("actor", "host"):
            stream = inspect_run(self.out / "display", result[source + "_id"])
            self.assertEqual(stream["status"], "failed")
        for name in ("head.npz", "patch.npz"):
            self.assertFalse((self.out / "operator" / name).exists())

    def test_existing_folder_is_untouched(self):
        self.out.mkdir()
        with redirect_stderr(StringIO()):
            self.assertEqual(example.main([str(self.out)]), 2)
        self.assertEqual(list(self.out.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
