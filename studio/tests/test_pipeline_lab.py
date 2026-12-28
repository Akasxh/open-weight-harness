"""Local removal workflow tests, including receipts, synthetic inputs and CLI routing."""
import contextlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from wsp_studio import entry, pipeline_input as source, pipeline_lab as lab
from wsp_studio.record import parse, canonical


class Interface(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(TemporaryDirectory()))
        self.file=self.root/"input.csv"
        self.out=self.root/"result"
        source.sample(self.file)

    def cli(self,*args):
        out,err=io.StringIO(),io.StringIO()
        with patch.object(sys,"argv",["weightloom","pipeline",*map(str,args)]), \
                contextlib.redirect_stdout(out),contextlib.redirect_stderr(err):
            code=entry.main()
        return code,out.getvalue(),err.getvalue()

    def test_fruit_and_replay(self):
        code,raw,why=self.cli("run",self.file,self.out)
        self.assertEqual(code,0,why)
        result=json.loads(raw)
        self.assertFalse(result["release_authorized"])
        self.assertEqual(result["changed_predictions"],1)
        self.assertEqual(result["stale_losses"],1)
        self.assertEqual(sum(result["rows"].values()),372)
        for file in ("heads.json","audit.json","receipt.json","report.html","timeline.html"):
            self.assertGreater((self.out/file).stat().st_size,100)
        record=parse((self.out/"audit.json").read_bytes())
        self.assertEqual(record["versus_fresh"]["stale"]["losses"],["p08"])
        self.assertTrue(record["versus_fresh"]["center"]["state_changed"])
        self.assertFalse(record["versus_fresh"]["center"]["map_changed"])
        digest=result["receipt_sha256"]
        checked=lab.check(self.file,self.out,digest)
        self.assertEqual(checked,{**result,"status":"replayed"})
        self.assertEqual(self.cli("run",self.file,self.out)[0],2)
        self.assertEqual(self.cli("check",self.file,self.out,"--expected","0"*64)[0],2)
        self.assertEqual(self.cli("check",self.file,self.out,"--expected",digest)[0],0)
        stream=(self.out/"display"/"pipeline.studio.jsonl").read_text()
        for term in ("tray07","p08","snack","firmness_n","2348.7","juice"):
            self.assertNotIn(term,stream)

    def test_manifest_and_file_corruption(self):
        pin=lab.run(self.file,self.out)["receipt_sha256"]
        for filename in (*lab._FILES,"receipt.json"):
            item=self.out/filename
            old=item.read_bytes()
            item.write_bytes(old+b" ")
            with self.assertRaises(ValueError,msg=filename):
                lab.check(self.file,self.out,pin)
            item.write_bytes(old)
        (self.out/"extra.csv").write_text("private")
        with self.assertRaises(ValueError):
            lab.check(self.file,self.out,pin)

    def test_duplicate_retained_values_have_distinct_identities(self):
        # Changing which identical copy has the forget role changes the manifest.
        data=source.SAMPLE.replace(b"2348.7,61.4", b"208.6,58.3")
        switched=data.replace(b"tray07,forget",b"tray07,train").replace(b"t01,train",b"t01,forget")
        a,b=(lab._assignments(source.load(s)) for s in (data,switched))
        self.assertEqual(a["original"],b["original"])
        self.assertNotEqual(a["removed"],b["removed"])
        self.assertNotEqual(a["retained"],b["retained"])
        self.file.write_bytes(data)
        receipt=lab.run(self.file,self.out)["receipt_sha256"]
        self.file.write_bytes(switched)
        with self.assertRaises(ValueError):
            lab.check(self.file,self.out,receipt)

    def test_reject_changed_source_and_substituted_receipt(self):
        pin=lab.run(self.file,self.out)["receipt_sha256"]
        self.file.write_bytes(source.SAMPLE.replace(b"tray07",b"SensitiveRecord"))
        code,out,err=self.cli("check",self.file,self.out,"--expected",pin)
        self.assertEqual(code,2)
        self.assertNotIn("SensitiveRecord",out+err)
        self.file.write_bytes(source.SAMPLE)
        data=parse((self.out/"receipt.json").read_bytes())
        data["assignments"]["removed"]="0"*64
        altered=canonical(data)
        (self.out/"receipt.json").write_bytes(altered)
        with self.assertRaises(ValueError):
            lab.check(self.file,self.out,lab.model.digest(altered))

    def test_watch_root_and_non_disclosure(self):
        viewer=self.enterContext(patch("wsp_studio.editor._watch"))
        observer=viewer.return_value.__enter__.return_value
        code,raw,err=self.cli("run",self.file,self.out,"--watch")
        self.assertEqual(code,0,err)
        self.assertNotIn("tray07",err+raw)
        viewer.assert_called_once_with(self.out/"display",True)
        observer.join.assert_called_once()
        self.assertIn(json.loads(raw)["receipt_sha256"],err)

    def test_bad_csv_never_leaves_output(self):
        bad=self.root/"bad.csv"
        bad.write_bytes(b"secret,label,feature\n")
        code,out,err=self.cli("run",bad,self.out)
        self.assertEqual(code,2)
        self.assertFalse(self.out.exists())
        self.assertNotIn("secret",out+err)
        link=self.root/"link.csv"
        link.symlink_to(self.file)
        self.assertEqual(self.cli("run",link,self.out)[0],2)
        self.assertFalse(self.out.exists())
