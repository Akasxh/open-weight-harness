"""Synthetic local scope sessions. No providers, external proposals or user data."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from wsp_studio import scope_case as cases, scope_desk as desk, scope_lab as lab
from wsp_studio.record import inspect_run, parse


class Desk(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.source, self.grant = self.root/"case.json", self.root/"permission.json"
        self.pin = cases.sample(self.source)
        self.digest = cases.authorize(self.source,self.grant,expected=self.pin,selection="CE")
        self.args = dict(grant=self.grant, expected=self.digest)
        self.out = self.root/"test"

    def submit(self,folder,choice,**kwargs):
        original = self.source.read_bytes()
        with desk.ScopeDesk(self.source,folder,**kwargs) as client:
            text = client.read()
            self.assertNotIn("K1",str(text))
            self.assertNotIn(self.digest,str(text))
            self.assertIn("Grove",text["packet"])
            self.assertNotIn("Sunlight for my orchid",text["packet"])
            result = client.submit(text["parent"],choice)
            with self.assertRaises(ValueError):
                client.submit(text["parent"],"C")
        self.assertEqual(original,self.source.read_bytes())
        self.assertEqual(result,desk.check(self.source,folder,receipt=result["receipt_sha256"],**kwargs))
        self.assertTrue((folder/"audit.html").is_file())
        for path in (folder/"audit.html",folder/"display"/"scope.studio.jsonl"):
            body = path.read_text()
            for sensitive in ("Grove","clay pots",self.digest,"commission.json",str(self.source)):
                self.assertNotIn(sensitive,body)
        return result

    def test_fit_and_replay(self):
        r = self.submit(self.out,"CE",**self.args)
        self.assertTrue(r["verified_refit"])
        self.assertEqual(r["decision"],"refit")
        self.assertEqual(len(r["rows"]),20)
        self.assertEqual([i["id"] for i in r["rows"] if i["group"]=="forget"],["C","E"])
        self.assertTrue((self.out/"refit"/"operator"/"removal"/"head.npz").is_file())
        self.assertEqual(r["cost"]["run_total"]["solves"],6)
        with self.assertRaises(ValueError):
            desk.check(self.source,self.out,receipt=r["receipt_sha256"])
        with self.assertRaises(ValueError):
            desk.check(self.source,self.out,receipt="f"*64,**self.args)
        with self.assertRaises(FileExistsError):
            with desk.ScopeDesk(self.source,self.out,**self.args):
                self.fail()
        with (self.out/"audit.html").open("ab") as f:
            f.write(b"!")
        with self.assertRaises(ValueError):
            desk.check(self.source,self.out,receipt=r["receipt_sha256"],**self.args)

    def test_no_grant_or_wrong_ids_never_touch_fit(self):
        with patch.object(desk.scope_refit,"run",side_effect=AssertionError("unexpected training")):
            for i,(choice,outcome,permitted) in enumerate([
                    ("CE","proposed",False), ("-","proposed",False), ("?","clarify",False),
                    ("?","clarify",True), ("BCE","blocked",True), ("C","blocked",True), ("-","blocked",True)]):
                path = self.root/f"action-{i}"
                r = self.submit(path,choice,**(self.args if permitted else {}))
                self.assertEqual(r["decision"],outcome)
                self.assertFalse(r["verified_refit"])
                self.assertFalse((path/"refit").exists())
                self.assertEqual(r["rows"],[])
                self.assertIsNone(r["protected_lost_ids"])

    def test_permit_and_case_inputs_are_immutable(self):
        with self.assertRaises(ValueError):
            cases.authorize(self.source,self.root/"invalid",expected=self.pin,selection="EC")
        with self.assertRaises(ValueError):
            cases.authorize(self.source,self.root/"invalid",expected="e"*64,selection="CE")
        for opts in (dict(grant=self.grant),dict(expected=self.digest),
                     dict(grant=self.grant,expected="c"*64)):
            with self.assertRaises(ValueError):
                with desk.ScopeDesk(self.source,self.out,**opts):
                    self.fail()
        with self.assertRaises(ValueError):
            with desk.ScopeDesk(self.source,self.out,**self.args) as d:
                state = d.read()
                with self.grant.open("ab") as f:
                    f.write(b"\n")
                d.submit(state["parent"], "CE")
        self.assertFalse((self.out/"refit").exists())
        self.assertTrue((self.out/"failure.json").is_file())
        self.assertEqual(inspect_run(self.out/"display","scope")["status"],"failed")
        fresh = self.root/"fresh"
        pin = cases.authorize(self.source,fresh,expected=self.pin,selection="CE")
        with self.source.open("ab") as f:
            f.write(b" ")
        with self.assertRaises(ValueError):
            with desk.ScopeDesk(self.source,self.root/"never",grant=fresh,expected=pin):
                self.fail()

    def test_unfinished_invalid_stale_and_receipt_failure(self):
        for i,(rev,selection) in enumerate(((False,"CE"),(True,"EC"),(True,None),(True,"E,E"))):
            path = self.root/f"failed{i}"
            with self.assertRaises(ValueError):
                with desk.ScopeDesk(self.source,path,**self.args) as d:
                    d.submit(d.read()["parent"] if rev else "0"*64,selection)
            self.assertFalse((path/"refit").exists())
            self.assertEqual(inspect_run(path/"display","scope")["status"],"failed")
        with self.assertRaises(RuntimeError):
            with desk.ScopeDesk(self.source,self.root/"unfinished") as d:
                d.read()
        raw = desk._write
        def broken(path,data):
            if path.name=="receipt.json":
                raise OSError("synthetic receipt failure")
            return raw(path,data)
        with patch.object(desk,"_write",side_effect=broken), self.assertRaises(OSError):
            with desk.ScopeDesk(self.source,self.out,**self.args) as d:
                d.submit(d.read()["parent"],"CE")
        self.assertTrue((self.out/"failure.json").is_file())
        self.assertFalse((self.out/"receipt.json").exists())
        self.assertEqual(inspect_run(self.out/"display","scope")["status"],"failed")
        with self.assertRaises(ValueError):
            desk.check(self.source,self.out,receipt="1"*64,**self.args)

    def test_cli_roundtrip(self):
        def run(*args):
            with redirect_stdout(StringIO()) as log:
                self.assertEqual(lab.main(list(map(str,args))),0)
            return log.getvalue().strip()
        raw = self.root/"demo.json"
        fingerprint = run("sample",raw)
        self.assertIn(fingerprint,run("preview",raw,"--layout","split"))
        grant = self.root/"empty.json"
        token = run("authorize",raw,grant,"--case-sha256",fingerprint,"--selection","-")
        opts = [raw,self.out,"--grant",grant,"--expected",token]
        first = parse(run("run",*opts,"--choice","-"))
        self.assertEqual(first["decision"],"empty")
        self.assertEqual(first,parse(run("check",*opts,"--receipt",first["receipt_sha256"])))
