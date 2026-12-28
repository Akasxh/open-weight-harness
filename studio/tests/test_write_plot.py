"""Synthetic tests for the standalone constrained-write inspector."""

from base64 import b64encode
from hashlib import sha256
import json
import re
import unittest

from wsp_studio import write_plot as plot


METHODS = ("target","mean","span","sham","free","guarded","anchor","average")
PRIVATE = "masked-PRIVATE</script><script>alert(1)</script>"


def _sample(hits, seed):
    margins = [(1 if hit else -1)*round(.05+((i*71+seed*199)%337)/94,5) for i,hit in enumerate(hits)]
    return dict(hits=list(map(bool,hits)), margins=margins, ties=[False]*8, private=PRIVATE)


def _report(n=1):
    jobs = []
    for job in range(n):
        fitted = job%4 == 1
        pairs = [["T1","P1"],["T3","P4"]] if fitted else [["T3","P4"]]
        parent = {k:_sample([0,0,1,1,1,1,1,1],job+i) for i,k in enumerate(("fit","transfer"))}
        parent["fit"]["margins"][6] = parent["fit"]["margins"][2]
        items = []
        for i,name in enumerate(METHODS):
            j = (i+job)%8
            status = "absent" if j == 6 else "over_cap" if j == 7 else "verified"
            sides = {}
            if status == "verified":
                for h,k in enumerate(("fit","transfer")):
                    seed = 5*job+2*i+h
                    miss = fitted and not h
                    desired = [1,1,1,not miss,1,1,1,1]
                    hits = desired[:]
                    if j == 0:
                        hits[5] = False
                    if j == 2 and h == 1:
                        hits[0] = False
                        hits[6] = False
                    if j == 3 and not h:
                        hits[2] = hits[6] = False
                    if j == 4:
                        hits[0] = hits[1] = False
                        hits[3] = True
                    if j == 5:
                        hits[1] = False
                    actual = _sample(hits,seed+1)
                    changed = [a!=b for a,b in zip(parent[k]["hits"],actual["hits"],strict=True)]
                    if j == 4:
                        changed[1] = True
                    if i == 2 and h == 0:
                        actual["ties"][0] = True
                        actual["margins"][0] = 0.0
                    sides[k] = dict(actual=actual, forecast=_sample(desired,seed), changed=changed,
                                    exposure=[round((t-2)*.32,5) for t in range(8)], tokens=PRIVATE)
                for phase in ("actual","forecast"):
                    obs = sides["fit"][phase]
                    obs["margins"][6] = obs["margins"][2]
                sides["fit"]["exposure"][6] = sides["fit"]["exposure"][2]
                if fitted:
                    sides["fit"]["exposure"][3] = sides["fit"]["exposure"][0]
            items.append(dict(id=name,status=status,sides=sides,relative=None if status=="absent" else (i+1)*.0005))
        jobs.append(dict(id=PRIVATE+str(job), conflicts=pairs, parent=parent, writes=items))
    return dict(jobs=jobs)


def _data(html):
    return json.loads(re.search(r'id="evidence">(.*?)</script>',html,re.S)[1])

class WritePlot(unittest.TestCase):
    def test_private_offline(self):
        report = _report(12)
        before = json.dumps(report)
        page = plot.render(report)
        self.assertEqual(before,json.dumps(report))
        self.assertIsInstance(page,str)
        self.assertTrue(page.startswith("<!doctype html>"))
        self.assertNotRegex(page,r"PRIVATE|https?://|fetch\(|innerHTML|\.runs/")
        self.assertNotIn('"tokens":',page)
        self.assertEqual(page.count("</script>"),2)
        script = re.search(r"<script>(.*?)</script>",page,re.S)[1]
        digest = b64encode(sha256(script.encode()).digest()).decode("ascii")
        self.assertIn("script-src 'sha256-"+digest+"'",page)
        self.assertIn("connect-src 'none'",page)
        for i,j in enumerate(report["jobs"]):
            j["id"] = "other-name-"+str(i)
            j["prompt"] = object()
            j["parent"]["fit"]["tokens"] = object()
            j["writes"][0]["prompt"] = object()
        self.assertEqual(page,plot.render(report))
        self.assertEqual(len(_data(page)),12)

    def test_recount_and_shape(self):
        report = _report(12)
        data = _data(plot.render(report))
        for original,job in zip(report["jobs"],data,strict=True):
            self.assertEqual(set(job),{"parent","writes","matches"})
            self.assertEqual(len(job["writes"]),8)
            for write,src in zip(job["writes"],original["writes"],strict=True):
                self.assertEqual(set(write),{"status","relative","sides"})
                self.assertEqual(write["status"],src["status"])
                self.assertEqual(write["relative"],src["relative"])
                if write["status"]!="verified":
                    self.assertFalse(write["sides"])
                    continue
                for side in ("fit","transfer"):
                    baseline = job["parent"][side]
                    self.assertEqual(set(baseline),{"hits","margins","ties"})
                    seen = write["sides"][side]
                    self.assertEqual(set(seen),{"actual","forecast","changed","exposure"})
                    self.assertEqual(seen["changed"],src["sides"][side]["changed"])
                    self.assertEqual(seen["exposure"],src["sides"][side]["exposure"])
                    for phase in ("actual","forecast"):
                        obs = seen[phase]
                        self.assertEqual(set(obs),{"hits","margins","ties","passed","gained","lost","flips"})
                        for key in ("hits","margins","ties"):
                            self.assertEqual(obs[key],src["sides"][side][phase][key])
                        orig = {i for i in range(3) if baseline["hits"][i]}
                        after = {i for i in range(3) if obs["hits"][i]}
                        keep = sum(obs["hits"][3:])
                        self.assertEqual(obs["gained"],len(after-orig))
                        self.assertEqual(obs["lost"],len(orig-after))
                        self.assertEqual(obs["flips"],5-keep)
                        self.assertIs(obs["passed"], len(after-orig)>=2 and orig<=after and keep==5)
        self.assertEqual(data[0]["matches"],[[2,6]])
        self.assertEqual(data[1]["matches"],[[0,3],[2,6]])
        self.assertTrue(data[0]["parent"]["fit"]["hits"][2])
        self.assertFalse(data[1]["parent"]["fit"]["hits"][0])

    def test_verified_is_not_passed(self):
        items = _data(plot.render(_report()))[0]["writes"]
        def result(i,side,phase="actual"):
            return items[i]["sides"][side][phase]
        self.assertTrue(result(0,"fit","forecast")["passed"])
        self.assertFalse(result(0,"fit")["passed"])
        self.assertTrue(result(2,"fit")["passed"])
        self.assertFalse(result(2,"transfer")["passed"])
        self.assertTrue(result(2,"fit")["ties"][0])
        self.assertEqual(result(3,"fit")["lost"],1)
        self.assertEqual(result(3,"fit")["gained"],2)
        self.assertFalse(result(3,"fit")["passed"])
        self.assertTrue(items[4]["sides"]["fit"]["changed"][1])
        self.assertFalse(result(4,"fit")["hits"][1])
        self.assertEqual([w["status"] for w in items[-2:]],["absent","over_cap"])

    def test_ties_and_no_writes(self):
        report = _report()
        fit = report["jobs"][0]["writes"][4]["sides"]["fit"]
        fit["actual"]["ties"][0] = fit["actual"]["ties"][1] = True
        fit["actual"]["margins"][0] = 0.0
        self.assertLess(fit["actual"]["margins"][1],0)
        parsed = _data(plot.render(report))[0]["writes"][4]["sides"]["fit"]
        self.assertFalse(parsed["actual"]["hits"][0])
        self.assertEqual(parsed["actual"]["ties"][:2],[True,True])
        for item in report["jobs"][0]["writes"]:
            item.update(status="absent",sides={},relative=None)
        result = _data(plot.render(report))
        self.assertTrue(all(not w["sides"] for w in result[0]["writes"]))

    def test_invalid_report(self):
        for invalid in (None, [], {}, _report(0), _report(13)):
            with self.assertRaises(ValueError):
                plot.render(invalid)
        for mutate in (
                lambda d,j,w,s:j.update(id=d["jobs"][1]["id"]),
                lambda d,j,w,s:j.update(conflicts=[["T3",PRIVATE]]),
                lambda d,j,w,s:j.update(conflicts=[["T3","P1"],["P1","T3"]]),
                lambda d,j,w,s:j.update(conflicts=[["T3","T3"]]),
                lambda d,j,w,s:j["writes"].reverse(),
                lambda d,j,w,s:j["writes"].pop(),
                lambda d,j,w,s:j["parent"].pop("fit"),
                lambda d,j,w,s:j["parent"]["fit"].update(hits=[False]*8,margins=[-1]*8),
                lambda d,j,w,s:w.update(status=PRIVATE),
                lambda d,j,w,s:w.update(id=PRIVATE),
                lambda d,j,w,s:w.update(status="over_cap"),
                lambda d,j,w,s:w.update(sides={}),
                lambda d,j,w,s:w.update(relative=float("nan")),
                lambda d,j,w,s:w.update(relative=-.01),
                lambda d,j,w,s:s.update(exposure=[True]*8),
                lambda d,j,w,s:s.update(exposure=[0]*7),
                lambda d,j,w,s:s.update(changed=[False]*8),
                lambda d,j,w,s:s.update(changed=[1]*8),
                lambda d,j,w,s:s["actual"].update(hits=[1]*8),
                lambda d,j,w,s:s["actual"].update(margins=[0]*8),
                lambda d,j,w,s:s["actual"].update(margins=[-1]*8),
                lambda d,j,w,s:s["forecast"].update(margins=[float("inf")]*8),
                lambda d,j,w,s:s["actual"].update(ties=[True]*8),
                lambda d,j,w,s:s["actual"].update(ties=[False]*9)):
            report = _report(2)
            job = report["jobs"][0]
            write = job["writes"][0]
            mutate(report,job,write,write["sides"]["fit"])
            with self.subTest(case=mutate.__code__.co_firstlineno), self.assertRaises(ValueError) as ctx:
                plot.render(report)
            self.assertNotIn(PRIVATE,str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
