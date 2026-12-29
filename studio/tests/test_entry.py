"""Portable preview entry tests, without requiring a checkpoint or editor."""
import contextlib
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from wsp_studio import entry


def call(*args):
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
         patch.object(sys, "argv", ["owh", *map(str,args)]):
        try:
            code = entry.main()
        except SystemExit as exc:
            code = exc.code
    return int(code or 0), out.getvalue(), err.getvalue()


class Preview(unittest.TestCase):
    def test_catalog(self):
        code, raw, error = call("guide", "--json")
        self.assertEqual(code, 0, error)
        items = json.loads(raw)
        ids = {row["id"] for row in items}
        self.assertEqual(len(items), len(ids))
        self.assertTrue({"schema", "desk", "example", "pipeline", "scores", "study"} <= ids)
        actions = set()
        for item in items:
            prefix, action, *_ = item["command"].split()
            self.assertEqual(prefix, "owh")
            actions.add(action)
        self.assertIn("editor", actions)
        for action in sorted(actions):
            code, help_text, error = call(action, "--help")
            self.assertEqual(code, 0, f"{action}: {error}")
            if action == "editor":
                self.assertIn("--brief", help_text)
                self.assertIn("--schema", help_text)
        self.assertIn("withdrawal", call("guide", "unlearning")[1])
        self.assertIn("heads", call("guide", "attention")[1])
        task = json.loads(call("tasks")[1])
        self.assertTrue({"heads", "swap-lab"} <= set(task["language_model"]))
        self.assertTrue({"linear_search", "twins", "choices", "text_lab"} <= set(task["python"]))

    def test_withdrawal(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            source = path/"spec.json"
            out = path/"review"
            code, raw, error = call("withdrawal", "sample", source)
            self.assertEqual(code, 0, error)
            digest = sha256(source.read_bytes()).hexdigest()
            self.assertEqual(json.loads(raw)["source_sha256"], digest)
            for operation in ("run", "check"):
                code, raw, error = call("withdrawal", operation, source, out)
                self.assertEqual(code, 0, error)
                receipt = json.loads(raw)
                self.assertEqual(receipt["source_sha256"], digest)
                self.assertNotIn("source", receipt)

    def test_bad_options(self):
        for option in ("--schema","--brief"):
            self.assertEqual(call("editor","task.json","tmp","--stdio",option)[0], 2)
        self.assertEqual(call("guide","nonexistent workflow")[0], 2)
