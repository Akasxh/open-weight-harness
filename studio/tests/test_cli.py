"""Local CLI contracts. These tests need no editor account, model cache or network."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from wsp_studio.agent import EditorSession
from wsp_studio.host import check
from wsp_studio.record import Run, inspect_run


class CLI(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.root = self.folder/"display"

    def cli(self,*args,body=None,rc=0):
        flags=["-I"] if sys.flags.isolated else []
        res = subprocess.run([sys.executable,*flags,"-B","-m","wsp_studio",*map(str,args)],
                             input=json.dumps(body),capture_output=True,text=True,timeout=15)
        self.assertEqual(res.returncode,rc,res.stderr)
        return json.loads(res.stderr if rc else res.stdout)

    def test_own_stream_and_stale_or_foreign_head(self):
        fields=dict(task="test",title="Trial",model="Example",actor="Local",goal="Round trip")
        def req(**data):
            return self.cli("agent","--root",self.root,body=data)
        opened=req(op="open",**fields)
        mutation=dict(op="emit",id=opened["id"],head=opened["head"],event=dict(action="edit",title="Attempt"))
        receipt=req(**mutation)
        self.cli("agent","--root",self.root,body=mutation,rc=2)
        done=req(op="finish",id=receipt["id"],head=receipt["head"])
        self.assertEqual(self.cli("verify","--root",self.root,"--id",done["id"],"--head",done["head"])[0]["events"],1)
        self.cli("verify","--root",self.root,"--id",done["id"],"--head",opened["head"],rc=2)
        with Run(self.root,**fields,kind="Host-scored") as run:
            source=run.path.read_bytes()
            for op in ("emit","finish","fail"):
                body=dict(op=op,id=run.id,head=run.head)
                if op=="emit":
                    body["event"]=mutation["event"]
                self.cli("agent","--root",self.root,body=body,rc=2)
                self.assertEqual(run.path.read_bytes(),source)

    def test_public_unlearning(self):
        f,out=self.folder/"a.npz",self.folder/"b.npz"
        self.cli("deletion-sample",f)
        original=f.read_bytes()
        res=self.cli("unlearn",f,"--output",out,"--root",self.root)
        self.assertEqual(res["status"],"exported")
        self.assertEqual(self.cli("stats",out,"ridge.weight")["shape"][1],3)
        self.assertEqual(f.read_bytes(),original)
        self.assertEqual(len(self.cli("verify","--root",self.root)),1)

    def test_edit_and_restore(self):
        f,p,b,r=[self.folder/x for x in ("original.npz","delta.npz","child.npz","undo.npz")]
        original=self.cli("sample",f)
        changes=self.cli("edit",f,"readout.weight","--prune","0.25","--patch",p,"--root",self.root)
        self.assertEqual(changes["current"],original["digest"])
        child=self.cli("apply",f,p,b)
        self.assertNotEqual(child["current"],original["digest"])
        self.cli("apply",b,p,r,rc=2)
        self.assertFalse(r.exists())
        self.assertEqual(self.cli("revert",b,p,r)["current"],original["digest"])
        self.assertTrue(self.cli("diff",f,r)["identical"])

    def test_aligned_analyses(self):
        a=self.cli("analyze","predictions",body=dict(groups={"a":"control"},labels={"a":1},
                                                   before={"a":1},after={"a":0}))
        self.assertEqual(a["counts"]["groups"]["control"]["lost"],1)
        b=self.cli("analyze","factorial",body=dict(groups={"b":"target"},base={"b":False},
                    left={"b":False},right={"b":False},both={"b":True}))
        self.assertEqual(b["rescued"]["joint_only"],["b"])
        c=self.cli("analyze","readout",body=dict(rows=[dict(id="t",group="target",base=[0,1],delta=[2,0])],
                                               expected={"t":{"group":"target","gold":0}},alpha=1))
        self.assertTrue(c["joint"]["feasible"])

    def test_tour(self):
        root=self.folder/"walk"
        r=self.cli("tour",root)
        self.assertTrue(r["scripted"])
        self.assertEqual(r["model_calls"],0)
        self.assertEqual(r["verified"]["cost"]["turns"],7)
        self.assertEqual(r["verified"]["replay_rows"],16)
        self.assertIn("Scripted", inspect_run(root/"display",r["verified"]["id"])["actor"])
        self.assertTrue((root/"report.html").is_file())
        self.cli("tour",root,rc=2)
        self.assertEqual(self.cli("host-check",root/"task.json","--root",root/"display",
                                   "--out",root/"operator"),r["verified"])

    def test_editor_session(self):
        task,out=self.folder/"task.json",self.folder/"operator"
        self.cli("host-sample",task)
        with EditorSession(task,root=self.root,out=out,tries=2,turns=10,cells=2) as e:
            old=e.state
            self.assertEqual(e.send("inspect",what="rows")["total"],4)
            self.assertEqual(e.send("inspect",what="weights")["total"],2)
            self.assertNotEqual(e.state["head"],old["head"])
            self.assertFalse(e.send("try",edits=[[0,1,2]])["eligible"])
            self.assertEqual(e.send("rollback")["current"],old["base"])
            good=e.send("try",edits=[[0,1,1.25]])
            self.assertTrue(good["eligible"])
            self.assertEqual(e.send("retain")["current"],good["candidate"])
            done=e.send("finish")
            self.assertTrue(done["done"])
            with self.assertRaises(RuntimeError):
                e.send("abstain")
        verified = check(task, out, self.root)
        self.assertEqual(verified["head"], done["head"])
        self.assertEqual(verified["decision"], "saved")
        with self.assertRaises(RuntimeError):
            with e:
                pass
