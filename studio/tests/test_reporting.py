"""Offline acceptance of the event boundary, including the silent-loss falsifier."""
from contextlib import closing
from http.client import HTTPConnection
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

from wsp_studio import Run, inspect_run, tally
from wsp_studio.bridge import dispatch
from wsp_studio.record import canonical, parse, payload
from wsp_studio.viewer import export, server
from wsp_studio.workflows import demo

FIELDS = dict(task="unit", title="Synthetic trial", actor="Uno", model="Toy", goal="Observe.")
ROWS = [dict(id=str(i),group="protect" if i<4 else "target",before=i<4,after=i in (0,1,2,4,5))
        for i in range(8)]
EXPECT = {r["id"]:r["group"] for r in ROWS}


class TestReporting(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_hidden_regression_and_incomplete(self):
        r = tally(ROWS,EXPECT)
        self.assertEqual(r["total"],dict(n=8,before_correct=4,after_correct=5,
            fixed=2,lost=1,kept=3,missed=2,invalid=0))
        self.assertEqual(r["groups"]["protect"]["lost"],1)
        missing = [dict(ROWS[0],after=None)] + ROWS[1:]
        s = tally(missing,EXPECT)["total"]
        self.assertEqual([s[k] for k in ("n","invalid","kept","lost","fixed")],[8,1,2,1,2])
        for bad in (ROWS[1:],ROWS+[ROWS[0]], [dict(ROWS[0],id="sub")] + ROWS[1:],
                    [dict(ROWS[0],group="target")] + ROWS[1:], [dict(ROWS[0],after=1)] + ROWS[1:]):
            with self.assertRaises(ValueError):
                tally(bad,EXPECT)

    def test_optimistic_agent_protocol(self):
        c=lambda **request:dispatch(self.root,request)
        a=c(op="open",**FIELDS)
        event={"title":"First","action":"verify","pairs":ROWS}
        address={"id":a["id"],"head":a["head"]}
        with self.assertRaises(ValueError):
            c(op="emit",event=event,**address)
        event["expected"]=EXPECT
        b=c(op="emit",event=event,**address)
        with self.assertRaises(ValueError):
            c(op="emit",event=event,**address)
        self.assertEqual(c(op="tally",expected=EXPECT,pairs=ROWS)["total"]["lost"],1)
        c(op="finish",id=a["id"],head=b["head"])
        state=c(op="read",id=a["id"])
        with self.assertRaises(ValueError):
            c(op="finish",id=a["id"],head=state["head"])
        self.assertEqual(state["status"],"completed")
        self.assertEqual(len(state["events"]),1)
        for name in ("../file","/tmp/run","a/b","", "a\\b"):
            with self.assertRaises(ValueError):
                c(op="open",run_id=name,**FIELDS)

    def test_append_integrity(self):
        with Run(self.root,kind="Fixture",run_id="single",**FIELDS) as r:
            for kwargs in [dict(cost={"attempt":-1}),dict(metrics={"x":float("inf")}),
                           dict(metrics={"x":True}),dict(metrics={"x":float("nan")}),
                           dict(plots=[dict(x=["a"],y=["a"],title="A",z=[[1,2]])])]:
                with self.assertRaises(ValueError):
                    r.emit("step","Bad",**kwargs)
            r.emit("step","Good")
        with self.assertRaises(FileExistsError):
            Run(self.root,kind="Fixture",run_id="single",**FIELDS)
        raw=r.path.read_bytes()
        for sample in (raw.replace(b"Good",b"Evil"),raw[:-1],raw+raw.splitlines(keepends=True)[1]):
            r.path.write_bytes(sample)
            with self.assertRaises(ValueError):
                inspect_run(self.root,"single")
        # An intact prefix is only a running stream. Its head fails a check against the trusted end.
        r.path.write_bytes(b"".join(raw.splitlines(keepends=True)[:-1]))
        self.assertEqual(inspect_run(self.root,"single")["status"],"running")
        self.assertNotEqual(inspect_run(self.root,"single")["head"],r.head)
        for invalid in ('{"op": "emit", "op":"finish"}','[NaN]'):
            with self.assertRaises(ValueError):
                parse(invalid)

    def test_failure_keeps_events_omits_error_body(self):
        with self.assertRaises(RuntimeError):
            with Run(self.root,kind="Fixture",**FIELDS) as r:
                r.emit("inspect","Started",cost={"started":1})
                raise RuntimeError("omit_me")
        self.assertEqual(r.data()["status"],"failed")
        self.assertNotIn("omit_me",r.path.read_text())
        self.assertEqual(r.data()["events"][0]["cost"],{"started":1})

    def test_selfcontained_report_and_outcomes(self):
        pointer="</script><script>alert(0)</script>"
        with Run(self.root,kind="Fixture",**FIELDS) as r:
            r.emit("step",pointer)
        trials=demo(self.root,"all")
        self.assertEqual(len(trials),4)
        for run in payload(self.root)["runs"]:
            self.assertEqual(run["status"],"completed")
            for step in run["events"]:
                rows=step["pairs"]
                counted=tally(rows)["total"]
                # A direct alternative with no display and no library classification logic.
                self.assertEqual(counted["fixed"],sum(x["before"] is False and x["after"] is True for x in rows))
                self.assertEqual(counted["lost"],sum(x["before"] is True and x["after"] is False for x in rows))
                if step["title"]=="Add both task vectors":
                    self.assertEqual([counted["fixed"],counted["lost"]],[4,2])
        out=self.root/"offline.html"
        summary=export(self.root,out)
        page=out.read_text()
        self.assertEqual(summary["runs"],5)
        self.assertNotIn(pointer,page)
        self.assertNotIn("__STUDIO_DATA__",page)
        self.assertIn("connect-src 'none'",page)
        self.assertIn("script-src 'sha256-",page)
        data=page.split('<script id="studio-data" type="application/json">')[1].split("</script>")[0]
        self.assertEqual(canonical(json.loads(data)),canonical(payload(self.root)))
        with self.assertRaises(FileExistsError):
            export(self.root,out)

    def test_live_is_readonly_and_current(self):
        with server(self.root,0) as httpd:
            thread=Thread(target=httpd.serve_forever,kwargs={"poll_interval":0.05})
            thread.start()
            def response(path="/api/runs",method="GET",headers=None):
                with closing(HTTPConnection(*httpd.server_address,timeout=4)) as client:
                    client.request(method,path,headers=headers or {})
                    r=client.getresponse()
                    return r.status,r.read()
            try:
                self.assertEqual(json.loads(response()[1])["runs"],[])
                self.assertEqual(response("/")[0],200)
                self.assertEqual(response("/../etc/passwd")[0],404)
                self.assertEqual(response("/api/runs",headers={"Host":"foreign.invalid"})[0],403)
                self.assertEqual(response("/api/runs",headers={"Origin":"null"})[0],403)
                self.assertEqual(response("/api/runs",method="POST")[0],501)
                with Run(self.root,kind="Fixture",**FIELDS) as r:
                    self.assertEqual(json.loads(response()[1])["runs"][0]["status"],"running")
                    r.emit("step","Updated")
                    self.assertEqual(json.loads(response()[1])["runs"][0]["events"][0]["title"],"Updated")
                self.assertEqual(json.loads(response()[1]),payload(self.root,live=True))
                r.path.write_text("bad record")
                self.assertEqual(response()[0],409)
            finally:
                httpd.shutdown()
                thread.join(3)
