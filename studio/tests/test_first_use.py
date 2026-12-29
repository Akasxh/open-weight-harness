"""A first-use regression. A correct deletion can change a prediction even when scalers agree."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from wsp_studio import entry, pipeline_lab

SMALL = b"""id,role,label,x
t1,train,a,0
t2,train,a,1
t3,train,b,6
t4,train,b,7
incorrect,forget,a,6
p1,probe,b,4
p2,probe,b,7
p3,probe,a,1
"""


class FirstUse(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.file, self.out = self.root / "example.csv", self.root / "out"

    def test_public_transition_directions_and_replay(self):
        self.file.write_bytes(SMALL)
        result = pipeline_lab.run(self.file, self.out)
        self.assertNotIn("incorrect", json.dumps(result))
        self.assertFalse(result["release_authorized"])
        self.assertEqual(result["legacy_comparison"],"fresh_to_stale")
        self.assertEqual(result["changed_predictions"], 0)
        self.assertEqual(result["original_to_refit"]["changed_predictions"], 1)
        self.assertEqual(result["original_to_refit"]["hits_before"], 2)
        self.assertEqual(result["original_to_refit"]["hits_after"], 3)
        self.assertEqual(result["cached_to_refit"]["changed_predictions"], 0)
        self.assertTrue(result["cached_to_refit"]["map_changed"])
        self.assertEqual(result["cached_to_refit"]["losses"], result["stale_gains"])
        self.assertEqual(result["cached_to_refit"]["gains"], result["stale_losses"])
        replay = pipeline_lab.check(self.file, self.out, result["receipt_sha256"])
        self.assertEqual(replay, dict(result, status="replayed"))

    def test_offsetting_losses_and_ties(self):
        def variant(scores):
            return dict(scores=[list(map(float, row)) for row in scores], count=5, mean=[0], variance=[1], scale=[1],
                        slope=[[1,0,0]], intercept=[0,0,0])
        # wrong→wrong, same winner but a new tie, and a gain.
        case = dict(probes=[dict(label=0,id=str(i)) for i in range(3)],
                    variants=dict(parent=variant([[0,2,1],[2,0,0],[0,1,0]]),
                                  fresh=variant([[0,1,2],[2,2,0],[1,0,0]])))
        result = pipeline_lab._transition(case, "parent")
        self.assertEqual((result["gains"],result["losses"],result["changed_predictions"]),(1,1,2))
        self.assertEqual((result["hits_before"],result["hits_after"]),(1,1))
        self.assertEqual((result["ties_before"],result["ties_after"]),(0,1))

    def test_role_hint_no_leak(self):
        for key in (b"probe", b"forget"):
            with self.subTest(key):
                self.file.write_bytes(SMALL.replace(key,b"train"))
                out, err = StringIO(),StringIO()
                with redirect_stderr(err), redirect_stdout(out):
                    self.assertEqual(pipeline_lab.main(["run",str(self.file),str(self.out)]),2)
                self.assertIn("role="+key.decode(),err.getvalue())
                self.assertFalse(self.out.exists())
                self.assertNotIn("incorrect",out.getvalue()+err.getvalue())

    def test_generic_error_stays_generic(self):
        with patch.object(pipeline_lab,"run",side_effect=ValueError("PRIVATE")), \
                 redirect_stderr(StringIO()) as err:
            self.assertEqual(pipeline_lab.main(["run","in","out"]),2)
        self.assertNotIn("PRIVATE",err.getvalue())

    def test_task_lookup(self):
        for term in ("reMove","delete","withdraw","forget","unlearn","unlearning"):
            with redirect_stdout(StringIO()) as out:
                self.assertEqual(entry.guide([term,"--json"]),0)
            result = json.loads(out.getvalue())
            names = [r["id"] for r in result]
            self.assertEqual(len(names),len(set(names)))
            self.assertTrue({"pipeline","removal","text","scope","memory"} <= set(names))
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(entry.guide(["remove CSV","--json"]), 0)
        self.assertEqual({r["id"] for r in json.loads(out.getvalue())},{"pipeline","text"})
        with patch.object(sys,"argv",["owh-unlearn","--version"]), redirect_stdout(StringIO()) as out:
            self.assertEqual(entry.unlearn(),0)
        self.assertEqual(out.getvalue().strip(),entry.VERSION)
