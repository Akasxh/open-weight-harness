"""Installed CLI through sample, recording and recheck. No task data."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

from studio.tests.test_entry import call
from studio.tests.test_writes import make_model, AVAILABLE
from wsp_studio import writes


class WriteCli(unittest.TestCase):
    def test_discovery(self):
        with TemporaryDirectory() as t:
            path = Path(t)/"jobs"
            self.assertEqual(call("compile","sample",path)[0],0)
            self.assertNotEqual(call("compile","sample",path)[0],0)
            for s in ("fit","transfer"):
                src=json.loads((path/(s+".json")).read_text())
                writes.f.validate_jobs(src)
            self.assertIn("compile",call("guide","transfer")[1])
            self.assertIn("compile",json.loads(call("tasks")[1])["language_model"])

    @unittest.skipUnless(AVAILABLE,"optional transformer extras")
    def test_local_workflow(self):
        with TemporaryDirectory() as t:
            root=Path(t)
            src,out=root/"source",root/"trial"
            self.assertEqual(call("compile","sample",src)[0],0)
            with patch("wsp_studio.swap_lab.load_local",side_effect=lambda _:make_model()) as loads:
                code,value,err=call("compile","run",src,out,"--model-dir",root)
            self.assertEqual((code,loads.call_count),(0,2),err)
            digest=json.loads(value)["receipt_sha256"]
            cmd=("compile","check",out,"--receipt-sha256")
            self.assertEqual(call(*cmd,digest)[:2],(0,value))
            self.assertEqual(call(*cmd,"0"*64)[0],2)
            for page in ("timeline.html","writes.html"):
                self.assertNotIn("Parula",(out/page).read_text())
            with (out/"writes.html").open("ab") as f:
                f.write(b"\n")
            self.assertEqual(call(*cmd,digest)[0],2)
