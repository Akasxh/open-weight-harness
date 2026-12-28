"""Tests for the packaged Weightloom front door and offline guide."""
import contextlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from wsp_studio import cli


def capture(*args, data=""):
    buf=io.StringIO()
    errors=io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(errors), \
         patch.object(sys,"argv",["weightloom",*map(str,args)]), \
         patch.object(sys,"stdin",io.TextIOWrapper(io.BytesIO(data.encode()))):
        try:
            rc=cli.main()
        except SystemExit as e:
            rc=e.code
    return int(rc or 0),buf.getvalue(),errors.getvalue()


class Front(unittest.TestCase):
    def test_catalog(self):
        rc,t,_=capture("guide","--json")
        rows=json.loads(t)
        self.assertEqual(rc,0)
        self.assertEqual(len(rows),len(cli.GUIDE))
        self.assertEqual(len(rows),len({r["id"] for r in rows}))
        for r in rows:
            prefix,cmd,_=r["command"].split(maxsplit=2)
            self.assertEqual(prefix,"weightloom")
            self.assertEqual(capture(cmd,"--help")[0],0,cmd)
        self.assertIn("unlearning",capture()[1])
        self.assertIn("text",capture("guide","learning")[1])
        self.assertEqual(capture("guide","nosuchmethod")[0],2)
        data=json.loads(capture("tasks")[1])
        for name in ("twins","choices","text_lab"):
            self.assertIn(name,data["python"])
        self.assertIn("swap-lab",data["language_model"])

    def test_text_removal_and_old_report(self):
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            run=d/"text"
            rc,out,err=capture("text","tour",run)
            self.assertEqual(rc,0,err)
            trusted=json.loads(out)["receipt_sha256"]
            args=["--out",run/"operator","--receipt-sha256",trusted]
            self.assertEqual(capture("text","check",*args)[0],2)
            self.assertEqual(capture("text","check",*args,"--root",run/"display")[0],0)
            rc,out,err=capture("text","predict",*args,"--stdin",data="reset login")
            self.assertEqual(rc,0,err)
            self.assertEqual(json.loads(out)["label"],"access")
            self.assertEqual(capture("report","--root",run/"display",d/"old.html")[0],0)
            self.assertTrue((d/"old.html").is_file())
            self.assertTrue((run/"operator/source.csv").is_file())
            self.assertNotIn("reset login",(d/"old.html").read_text())
            self.assertEqual(capture("removal","tour",d/"ridge")[0],0)
            self.assertNotEqual(capture("removal","tour",d/"ridge")[0],0)

    def test_legacy_reader(self):
        body=dict(groups={"x":"group"}, labels={"x":1},before={"x":0},after={"x":1})
        rc,out,err=capture("analyze","predictions",data=json.dumps(body))
        self.assertEqual(rc,0,err)
        self.assertEqual(json.loads(out)["changed_ids"],["x"])
        self.assertEqual(capture("swap-lab")[0],2)
        headline=capture("--help")[1]
        for cmd in ("swap-lab","text","removal","host","view"):
            self.assertIn(cmd,headline)
