"""Portable preview entry tests, without requiring a checkpoint or editor."""
import contextlib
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
         patch.object(sys, "argv", ["weightloom", *map(str,args)]):
        try:
            code = entry.main()
        except SystemExit as exc:
            code = exc.code
    return int(code or 0), out.getvalue(), err.getvalue()


class Preview(unittest.TestCase):
    def test_catalog(self):
        items = json.loads(call("guide", "--json")[1])
        self.assertEqual(len(items), len({i["id"] for i in items}))
        self.assertIn("schema", {i["id"] for i in items})
        for item in items:
            prefix, action, *_ = item["command"].split()
            self.assertEqual(prefix, "weightloom")
            self.assertEqual(call(action, "--help")[0], 0, action)
        self.assertIn("withdrawal",call("guide","unlearning")[1])
        self.assertIn("heads",call("guide","attention")[1])
        self.assertIn("--brief",call("editor","--help")[1])
        self.assertIn("--schema",call("editor","--help")[1])
        self.assertEqual(call("--version")[1].strip(), entry.VERSION)
        task = json.loads(call("tasks")[1])
        self.assertIn("heads", task["language_model"])
        self.assertIn("linear_search", task["python"])

    def test_replay_solver(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            source = path / "input.json"
            out = path / "experiment"
            self.assertEqual(call("host-sample", source)[0], 0)
            code, value, why = call("solve", source, out)
            self.assertEqual(code, 0, why)
            self.assertEqual(json.loads(value)["decision"], "saved")
            self.assertEqual(call("solve",source,out,"--check")[0], 0)
            self.assertEqual(call("solve",source,out)[0], 2)
            self.assertEqual(call("solve",source,out,"--check","--receipt-sha256","b"*64)[0], 2)

    def test_withdrawal(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            source = path/"spec.json"
            out = path/"review"
            self.assertEqual(call("withdrawal","sample",source)[0], 0)
            code, value, why = call("withdrawal","run",source,out)
            self.assertEqual(code, 0, why)
            self.assertEqual(call("withdrawal","check",source,out)[0], 0)
            self.assertNotIn("source",json.loads(value))

    def test_bad_options(self):
        for option in ("--schema","--brief"):
            self.assertEqual(call("editor","task.json","tmp","--stdio",option)[0], 2)
        self.assertEqual(call("guide","nonexistent workflow")[0], 2)
