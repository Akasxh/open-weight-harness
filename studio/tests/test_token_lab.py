"""Synthetic demonstrations and verification for the paired token reporter."""
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from studio.tests.offline import assert_offline_report, report_data
from wsp_studio import token_lab as lab


class TokenReview(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.a = self.folder / "before.json"
        self.b = self.folder / "after.json"
        self.out = self.folder / "review"
        self.assertEqual(self.cli("sample", self.folder / "records")[0], 0)
        self.a, self.b = (self.folder / "records" / name.name for name in (self.a, self.b))

    def cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = lab.main([str(s) for s in args])
        return code, out.getvalue(), err.getvalue()

    def test_explicit_gaps_and_saved_digest(self):
        code, msg, err = self.cli("compare", self.a, self.b, self.out)
        self.assertEqual((code, err), (0, ""))
        record = json.loads(msg)
        self.assertFalse(record["release_authorized"])
        self.assertEqual(record["coverage"], "asserted_by_source")
        self.assertEqual(record["counts"], dict(
            pair_gains=3, pair_losses=1, top_gains=2, top_losses=1,
            pair_gains_without_top=2, greedy_gains=3, greedy_losses=1,
            target=5, protect=3, old_supported=2, old_losses=1, winner_changes=2))
        page = (self.out / "report.html").read_text()
        assert_offline_report(self, page)
        self.assertNotIn("https://", page)
        parsed = json.loads((self.out / "report.json").read_bytes())
        self.assertEqual([r["id"] for r in report_data(page)["rows"]], [r["id"] for r in parsed["rows"]])
        self.assertEqual([x["id"] for x in parsed["rows"][:2]], ["01","1"])
        self.assertEqual(tuple(parsed["rows"][0]["after"][k] for k in
                               ("pair_gap","top_gap","winner")), (1.0,-1.0,2))
        self.assertTrue(parsed["rows"][-1]["before"]["tie"])
        self.assertFalse(parsed["rows"][-1]["after"]["tie"])
        code, checked, err = self.cli("check", self.a, self.b, self.out, "--expected",
                                      record["receipt_sha256"])
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(checked), dict(record, status="replayed"))
        self.assertEqual(self.cli("compare", self.a, self.b, self.out)[0], 2)
        self.assertEqual(self.cli("sample", self.a.parent)[0], 2)
        for path in self.out.iterdir():
            self.assertEqual(path.stat().st_mode & 0o077, 0)

    def test_pin_and_every_artifact_required(self):
        pin = lab.run(self.a, self.b, self.out)["receipt_sha256"]
        for a, b, expected in ((self.b,self.a,pin),(self.a,self.b,"0"*64)):
            self.assertEqual(self.cli("check", a,b,self.out,"--expected",expected)[0],2)
        for name in ("report.html","report.json","receipt.json"):
            path = self.out/name
            data = path.read_bytes()
            path.write_bytes(b"x"+data[1:])
            with self.assertRaises(ValueError):
                lab.check(self.a,self.b,self.out,pin)
            path.write_bytes(data)
        (self.out/"extra").write_bytes(b"")
        self.assertEqual(self.cli("check",self.a,self.b,self.out,"--expected",pin)[0],2)

    def test_untrusted_snapshot_does_not_echo_data(self):
        self.a.write_text('{"id":"SensitiveCase"}')
        code, out, err = self.cli("compare", self.a, self.b, self.out)
        self.assertEqual(code, 2)
        self.assertNotIn("SensitiveCase", out + err)
        self.assertFalse(self.out.exists())
