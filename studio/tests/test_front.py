"""Compatibility checks for the original Studio dispatcher."""
import contextlib
import io
import json
import sys
import unittest
from unittest.mock import patch

from wsp_studio import cli


def capture(*args, data=""):
    buf=io.StringIO()
    errors=io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(errors), \
         patch.object(sys,"argv",["owh",*map(str,args)]), \
         patch.object(sys,"stdin",io.TextIOWrapper(io.BytesIO(data.encode()))):
        try:
            rc=cli.main()
        except SystemExit as e:
            rc=e.code
    return int(rc or 0),buf.getvalue(),errors.getvalue()


class Front(unittest.TestCase):
    def test_legacy_reader(self):
        body=dict(groups={"x":"group"}, labels={"x":1},before={"x":0},after={"x":1})
        rc,out,err=capture("analyze","predictions",data=json.dumps(body))
        self.assertEqual(rc,0,err)
        self.assertEqual(json.loads(out)["changed_ids"],["x"])
        self.assertEqual(capture("swap-lab")[0],2)
        self.assertIn("--gguf", capture("editor", "--help")[1])

    def test_legacy_discovery(self):
        self.assertIn("unlearning", capture()[1])
        code, rows, _ = capture("guide", "learning", "--json")
        self.assertEqual(code, 0)
        self.assertIn("text", {r["id"] for r in json.loads(rows)})
        self.assertEqual(capture("guide", "nosuchmethod")[0], 2)
        tasks = json.loads(capture("tasks")[1])
        self.assertIn("swap-lab", tasks["language_model"])
        headline=capture("--help")[1]
        for cmd in ("swap-lab","text","removal","host","view"):
            self.assertIn(cmd,headline)
