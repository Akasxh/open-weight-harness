"""Two child interpreters, synthetic arrays only. No models or networks."""
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from wsp_studio import dual, swap_lab, tag_lab
from wsp_studio.record import parse, inspect_run


def _synthetic():
    from studio.tests import test_tag_lab as fx
    from wsp_studio import tag_trials as trial, tag_patch

    side = sys.argv[2]
    inject = sys.argv[3].split("/")[-1]
    if side == "right" and inject == "fail":
        return 2
    _parent = fx._PARENT.copy()
    if side == "right" and inject != "duplicate":
        _parent["state_sha256"] = "a"*64

    def inputs(tok,labels,prompts,vocab_size):
        which = (list(range(16)) if len(prompts)==16 else
                 [0,1,4,2 if side=="right" else 5,8,9,12,13])
        return fx._IDS,[[n,0] if n%2 else [n] for n in which]

    with patch.dict(fx._PARENT,_parent), patch.object(tag_lab,"_cpu",new=lambda _:None), \
         patch.object(swap_lab,"load_local",new=lambda _:(fx._Fixture(),None)), \
         patch.object(trial.lm,"identity",new=lambda _:fx._PARENT.copy()), \
         patch.object(trial.lm,"inputs",new=inputs), \
         patch.object(trial.lm,"parent_rows",new=lambda *_:fx.np.zeros((7,16),dtype=fx.np.float32)), \
         patch.object(trial.lm,"forward",new=fx._observe),patch.object(trial,"_direct",new=fx._observe), \
         patch.object(tag_patch.TagPatch,"branch",new=fx._branch):
        return dual._worker()


@contextmanager
def _prepared():
    popen = subprocess.Popen

    def launch(args,**kwargs):
        args = list(args)
        assert args[3] == "-c" and "from wsp_studio.dual import _worker" in args[4]
        args[4] = args[4].split("from wsp_studio.dual")[0] + (
            f"sys.path.insert(0,{str(Path(__file__).resolve().parents[2])!r});"
            "from studio.tests.test_dual import _synthetic;sys.exit(_synthetic())")
        return popen(args,**kwargs)

    with patch.object(swap_lab,"_preflight",new=lambda _:None),patch.object(subprocess,"Popen",new=launch):
        yield


class Dual(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(TemporaryDirectory()))
        self.task = self.base/"case.json"
        self.out = self.base/"out"
        self.left = self.base/"one"
        self.left.mkdir()
        tag_lab.sample(self.task)

    def experiment(self,right,**opts):
        target = self.base/right
        target.mkdir()
        with _prepared():
            return dual.run(self.task,self.out,self.left,target,**opts)

    def test_pair_and_recount(self):
        result = self.experiment("second",parallel=True)
        self.assertEqual(result,dual.check(self.task,self.out,result["receipt_sha256"]))
        totals = result["totals"]
        self.assertEqual(totals["work"]["calls"],72)
        self.assertEqual(totals["work"]["installations"],32)
        self.assertEqual(len(totals["eligible"]["left"]),7)
        self.assertEqual(len(totals["common"]),5)
        self.assertNotIn("100",totals["common"])
        self.assertIn("110",totals["common"])
        self.assertNotIn(str(self.task),(self.out/"compare.html").read_text())
        with self.assertRaises(ValueError):
            dual.check(self.task,self.out,"3"*64)
        with (self.out/"left.work").open("ab") as log:
            log.write(b"\n")
        with self.assertRaises(ValueError):
            dual.check(self.task,self.out,result["receipt_sha256"])

    def test_child_failure_is_preserved(self):
        with self.assertRaises(ValueError):
            self.experiment("fail",parallel=True)
        self.assertTrue((self.out/"failure.json").exists())
        self.assertFalse((self.out/"receipt.json").exists())
        self.assertEqual(inspect_run(self.out/"display","left")["status"],"completed")
        self.assertEqual(inspect_run(self.out/"display","right")["status"],"failed")
        records = parse((self.out/"processes.json").read_bytes())
        self.assertEqual([records[s]["exit"] for s in ("left","right")],[0,2])

    def test_sequential_identical_parents_do_not_count(self):
        with self.assertRaises(ValueError):
            self.experiment("duplicate",parallel=False)
        self.assertTrue((self.out/"failure.json").exists())
        self.assertFalse((self.out/"receipt.json").exists())
        records = parse((self.out/"processes.json").read_bytes())
        self.assertLessEqual(records["left"]["end"],records["right"]["start"])
        self.assertEqual([records[s]["exit"] for s in ("left","right")],[0,0])

    def test_preflight_rejects_same_snapshot_or_bad_alias(self):
        with self.assertRaises(ValueError):
            dual.run(self.task,self.out,self.left,self.left)
        with self.assertRaises(ValueError):
            dual.run(self.task,self.out,self.left,self.left,labels={"left":"same","right":"Same"})
        self.assertFalse(self.out.exists())
