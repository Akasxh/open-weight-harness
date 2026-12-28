"""Synthetic pipeline exports. No raw feature rows, fitted models or external data."""

from base64 import b64encode
from copy import deepcopy
from hashlib import sha256
import json
import math
import re
import unittest

from wsp_studio import pipeline_plot as plot


def _case(number, removed, scores):
    labels = [0,1,2,0,1,2,0,1]
    probes = [dict(id="P"+str(41+i), label=label) for i,label in enumerate(labels)]
    ref = dict(count=120-removed, mean=[13.1,2.24,1.15,0.], variance=[.64,1.,.25,0.],
               scale=[.8,1.,.5,1.], slope=[[.2,-.3,.1],[.02,0.,-.02],[.01,.21,-.22],[0.,0.,0.]],
               intercept=[.2,.3,.5], scores=[[.6,.2,.2],[.33,.31,.36],[.1,.5,.4],[.7,.1,.2],
                                           [.11,.62,.27],[.12,.18,.7],[.4,.35,.25],[.24,.54,.22]])
    variants = {key:deepcopy(ref) for key in ("parent", "stale", "center", "scale", "fresh")}
    for name, v in variants.items():
        if not removed:
            continue
        if name in ("parent", "stale"):
            v["count"] = 120
        if name in ("parent", "center", "stale"):
            v["mean"][0] = 13.14
        if name in ("parent", "stale", "scale"):
            v["variance"][1] = 1.0404
            v["scale"][1] = 1.02
            v["slope"][0] = [.22,-.31,.09]
            v["intercept"] = [.21,.28,.51]
            v["scores"][:len(scores)] = deepcopy(scores)
    return dict(id=number, dataset="Synthetic blend", training=120, removed=removed,
                classes=["Amber", "Jade", "Cobalt"], features=["Mass", "Acidity", "Lightness", "Constant"],
                probes=probes, variants=variants)


def sample_data():
    return dict(title="What survives a deletion?", attribution="Synthetic examples for layout checks.",
                cases=[_case("W00",0,[]), _case("W01",1,[[.57,.19,.24],[.31,.28,.41]]),
                       _case("W04",4,[[.45,.45,.1],[.18,.5,.32],[.55,.35,.1],[.28,.47,.25]])])


def _data(data):
    return json.loads(re.search(r'id="evidence">(.*?)</script>',plot.render(data),re.S)[1])


class PipelinePlot(unittest.TestCase):
    def test_three_distinct_checks(self):
        data = _data(sample_data())
        self.assertEqual((data["initial"], data["hidden"]), (1,1))
        clean, hidden, visible = [c["checks"] for c in data["cases"]]
        self.assertFalse(clean["stale"]["count_diff"])
        self.assertEqual(clean["stale"]["stats"], 0)
        self.assertEqual(hidden["stale"]["stats"], 3)
        self.assertEqual(hidden["stale"]["features"], 2)
        self.assertEqual(hidden["stale"]["coefficients"], 6)
        self.assertEqual(hidden["stale"]["intercepts"], 3)
        self.assertEqual(hidden["stale"]["drift"], [0,1])
        self.assertEqual(hidden["stale"]["flips"], [])
        self.assertTrue(hidden["stale"]["count_diff"])
        self.assertFalse(hidden["scale"]["count_diff"])
        self.assertEqual(hidden["center"]["stats"], 1)
        self.assertEqual(hidden["center"]["coefficients"], 0)
        self.assertEqual(hidden["center"]["drift"], [])
        self.assertEqual(visible["stale"]["flips"], [1,2,3])
        self.assertEqual(visible["stale"]["losses"], [0,3])
        self.assertEqual(visible["stale"]["gains"], [1])
        self.assertEqual(visible["stale"]["ties"], [0])
        self.assertEqual(visible["fresh"]["parent_losses"], 1)
        self.assertEqual(visible["fresh"]["parent_gains"], 2)
        self.assertEqual(data["cases"][2]["ranks"]["stale"][0], dict(lead=0.,gap=0.,winner=0))
        for case in data["cases"]:
            for check in case["checks"].values():
                self.assertEqual(check["correct"]-case["checks"]["fresh"]["correct"],
                                 len(check["gains"])-len(check["losses"]))

    def test_tolerance_is_absolute_count_is_separate(self):
        source = sample_data()
        source["cases"] = source["cases"][:1]
        stale = source["cases"][0]["variants"]["stale"]
        stale["count"] -= 1
        for x, changed in ((1e-8,0), (math.nextafter(1e-8,1),1)):
            stale["mean"][3] = -x
            stale["slope"][1][1] = x
            result = _data(source)["cases"][0]["checks"]["stale"]
            self.assertTrue(result["count_diff"])
            self.assertEqual(result["stats"], changed)
            self.assertEqual(result["coefficients"], changed)
            self.assertFalse(result["drift"])
        stale["slope"][1][1] = 0.
        stale["intercept"][2] += .01
        self.assertEqual(_data(source)["cases"][0]["checks"]["stale"]["max_map"][1:], [-1,2])

    def test_labels_are_inert_and_data_unchanged(self):
        source = sample_data()
        payload = '</script><img src=x onerror="alert(1)"> & /*JS*/'
        source["title"] = source["attribution"] = payload
        row = source["cases"][0]
        row["id"] = row["probes"][0]["id"] = row["classes"][0] = row["features"][1] = payload
        orig = deepcopy(source)
        page = plot.render(source)
        self.assertEqual(orig, source)
        self.assertEqual(page, plot.render(source))
        self.assertEqual(_data(source)["cases"][0]["id"], payload)
        self.assertTrue(page.startswith("<!doctype html>"))
        self.assertNotIn(payload, page)
        self.assertNotRegex(page, r"fetch\(|innerHTML|document\.write|eval\(|localStorage|https?://")
        self.assertEqual(page.count("</script>"), 2)
        script = re.search(r"<script>(.*?)</script>",page,re.S)[1]
        digest = b64encode(sha256(script.encode()).digest()).decode("ascii")
        self.assertIn("script-src 'sha256-"+digest+"'",page)
        self.assertIn("connect-src 'none'",page)

    def test_malformed_exports_are_rejected(self):
        for change in (
            lambda d,c,v:d.update(raw="PRIVATE"),
            lambda d,c,v:d.update(cases=[]),
            lambda d,c,v:c.update(id=d["cases"][0]["id"]),
            lambda d,c,v:c.update(training=True),
            lambda d,c,v:c.update(removed=120),
            lambda d,c,v:c["classes"].pop(),
            lambda d,c,v:c.update(features=["x"]*4),
            lambda d,c,v:c["probes"][0].update(id="P42"),
            lambda d,c,v:c["probes"][0].update(label=3),
            lambda d,c,v:c["probes"][0].update(raw="PRIVATE"),
            lambda d,c,v:c["variants"].pop("center"),
            lambda d,c,v:c["variants"]["fresh"].update(count=121),
            lambda d,c,v:v.update(count=0),
            lambda d,c,v:v["mean"].pop(),
            lambda d,c,v:v["scale"].__setitem__(0,0.),
            lambda d,c,v:v["variance"].__setitem__(0,-1.),
            lambda d,c,v:v["slope"][0].pop(),
            lambda d,c,v:v["intercept"].__setitem__(0,False),
            lambda d,c,v:v["scores"][0].__setitem__(0,float("nan")),
            lambda d,c,v:v["scores"].pop(),
        ):
            d = sample_data()
            case = d["cases"][1]
            change(d,case,case["variants"]["stale"])
            with self.subTest(line=change.__code__.co_firstlineno), self.assertRaises(ValueError) as caught:
                plot.render(d)
            self.assertNotIn("PRIVATE", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
