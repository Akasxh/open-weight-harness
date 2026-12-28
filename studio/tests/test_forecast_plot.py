"""Synthetic checks for the offline forecast comparison. No model or job files required."""

from base64 import b64encode
from hashlib import sha256
import json
import re
import unittest

from wsp_studio import forecast_plot as plot


LABELS = ("T1R","T1O","T2R","T2O","T3R","T3O")
PRIVATE = "fixture-PRIVATE</script><script>alert(1)</script>"


def _fixture_scores(hits, seed):
    margins = [round(.2+((i*383+seed*617)%433)/83, 6)*(1 if hit else -1) for i,hit in enumerate(hits)]
    return dict(hits=list(map(bool,hits)), margins=margins, prompt=PRIVATE, ids=[PRIVATE])


def _report(n=1):
    data = dict(identity=dict(model_type="qwen2",state_sha256="ab"*32,details=PRIVATE), jobs=[])
    for i in range(n):
        original = _fixture_scores([0,0,0,1,1,1,1,1], i)
        candidates = []
        for j,label in enumerate(LABELS):
            # Match, false safe, miss, fail, fail, fail. Shift the order in each job.
            state = (j+5*i)%6
            forecast = _fixture_scores([1,state!=3,state not in (1,3),1,1,state!=2,1,state<4], i*7+j)
            real = _fixture_scores([1,state!=3,state in (0,2),1,state!=1,state<4,1,state<4],i*7+j+1)
            if state == 1:
                real["margins"][4] = 0.0
            change = dict(name=PRIVATE, changed=16550112-i*615-j, l2=0.123456+j/10, relative=0.00123,
                          before=PRIVATE, after=PRIVATE)
            candidates.append(dict(id=label, predicted=forecast, actual=real, change=change, tokens=[PRIVATE]))
        data["jobs"].append(dict(id=PRIVATE+str(i), baseline=original, candidates=candidates))
    return data


def _data(html):
    return json.loads(re.search(r'id="evidence">(.*?)</script>',html,re.S)[1])

class ForecastPlot(unittest.TestCase):
    def test_numeric_only_and_order(self):
        report = _report(12)
        original = json.dumps(report)
        html = plot.render(report)
        self.assertEqual(json.dumps(report), original)
        self.assertIsInstance(html, str)
        self.assertTrue(html.startswith("<!doctype html>"))
        for value in ("PRIVATE", "ab"*32, "qwen2", "https://", "http://", "fetch(", ".runs/", "innerHTML"):
            self.assertNotIn(value,html)
        self.assertEqual(html.count("</script>"), 2)
        script = re.search(r"<script>(.*?)</script>", html, re.S)[1]
        digest = b64encode(sha256(script.encode()).digest()).decode("ascii")
        self.assertIn("script-src 'sha256-"+digest+"'",html)
        self.assertIn("connect-src 'none'",html)
        data = _data(html)
        self.assertEqual(data["counts"], {"held":12,"false":12,"missed":12,"neither":36})
        self.assertEqual(len(data["jobs"]),12)
        self.assertEqual(set(data), {"counts","jobs"})
        for raw,job in zip(report["jobs"],data["jobs"],strict=True):
            self.assertEqual(set(job), {"baseline","candidates"})
            self.assertEqual(set(job["baseline"]), {"hits","margins"})
            self.assertEqual(len(job["candidates"]),6)
            for src,c in zip(raw["candidates"],job["candidates"],strict=True):
                self.assertEqual(set(c), {"actual","predicted","kind","changed","l2","relative"})
                for k in ("predicted","actual"):
                    self.assertEqual(set(c[k]), {"hits","margins","gain","lost","flips","eligible"})
                    self.assertEqual(src[k]["margins"],c[k]["margins"])
                    self.assertEqual(src[k]["hits"],c[k]["hits"])
        # Input names, private fields and recipe list order must not affect a recipient's view.
        for i,job in enumerate(report["jobs"]):
            job["id"] = str(i)
            job["candidates"].reverse()
            for c in job["candidates"]:
                c["change"]["name"] = "other"
        report["identity"]["model_type"] = PRIVATE
        report["extra"] = object()
        self.assertEqual(plot.render(report),html)

    def test_eligibility_uses_all_eight_rows(self):
        report = _report()
        raw = report["jobs"][0]
        raw["baseline"] = _fixture_scores([1,0,0,1,1,1,1,1],3)
        for c in raw["candidates"]:
            c["predicted"] = _fixture_scores([1]*8,4)
            c["actual"] = _fixture_scores([1]*8,5)
        menu = raw["candidates"]
        menu[0]["actual"] = _fixture_scores([0,1,1,1,1,1,1,1],6)
        menu[1]["actual"] = _fixture_scores([1,1,1,0,1,0,1,1],7)
        menu[2]["actual"] = _fixture_scores([1,1,0,1,1,1,1,1],8)
        menu[3]["predicted"] = _fixture_scores([1,0,0,1,1,1,1,1],9)
        menu[4]["change"]["relative"] = None
        menu[5]["actual"]["margins"][6] = 0.0
        menu[5]["predicted"]["margins"][6] = 0.0
        menu[5]["predicted"]["hits"][6] = False
        result = _data(plot.render(report))
        self.assertEqual(result["counts"], {"held":1,"false":3,"missed":2,"neither":0})
        candidates = result["jobs"][0]["candidates"]
        self.assertEqual([c["actual"]["gain"] for c in candidates], [1,2,1,2,2,2])
        self.assertEqual([c["actual"]["lost"] for c in candidates], [1,0,0,0,0,0])
        self.assertEqual([c["actual"]["flips"] for c in candidates], [0,2,0,0,0,0])
        self.assertIsNone(candidates[4]["relative"])
        self.assertTrue(candidates[5]["actual"]["eligible"])
        self.assertFalse(candidates[5]["predicted"]["eligible"])

    def test_none_projected(self):
        report = _report()
        for i,c in enumerate(report["jobs"][0]["candidates"]):
            c["predicted"] = _fixture_scores([0,0,0,1,1,1,1,1],i)
        self.assertEqual(_data(plot.render(report))["counts"],
                         {"held":0,"false":0,"missed":2,"neither":4})

    def test_malformed_report(self):
        for invalid in (None, [], {}, _report(0), _report(13)):
            with self.assertRaises(ValueError):
                plot.render(invalid)
        for mutate in (
                lambda d,j,c:d.update(identity=None),
                lambda d,j,c:d["identity"].update(state_sha256="0"*63),
                lambda d,j,c:j.update(id=d["jobs"][1]["id"]),
                lambda d,j,c:j.update(baseline={}),
                lambda d,j,c:j["baseline"].update(hits=[True]*7),
                lambda d,j,c:j["baseline"].update(hits=[False]*8,margins=[-1]*8),
                lambda d,j,c:j["candidates"].pop(),
                lambda d,j,c:c.update(id="T1O"),
                lambda d,j,c:c.update(id=PRIVATE),
                lambda d,j,c:c.update(actual=None),
                lambda d,j,c:c["predicted"].update(hits=[1]*8),
                lambda d,j,c:c["actual"].update(margins=[0.0]*9),
                lambda d,j,c:c["actual"].update(margins=[-1.0]*8),
                lambda d,j,c:c["actual"].update(margins=[True]*8),
                lambda d,j,c:c["actual"].update(margins=[float("nan")]*8),
                lambda d,j,c:c["change"].pop("name"),
                lambda d,j,c:c["change"].update(changed=-1),
                lambda d,j,c:c["change"].update(changed=True),
                lambda d,j,c:c["change"].update(l2=float("inf")),
                lambda d,j,c:c["change"].update(relative=PRIVATE)):
            d = _report(2)
            job = d["jobs"][0]
            mutate(d,job,job["candidates"][0])
            with self.subTest(case=mutate.__code__.co_firstlineno), self.assertRaises(ValueError) as ctx:
                plot.render(d)
            self.assertNotIn(PRIVATE,str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
