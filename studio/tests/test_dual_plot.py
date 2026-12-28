"""Synthetic pairs for the standalone rollback compatibility page."""

from base64 import b64encode
from hashlib import sha256
import json
import re
import unittest

from wsp_studio import dual_plot


def _display(model, ids, fresh):
    initial = [4]*4 + [5]*4 + [6]*4 + [7]*4 + fresh
    branches = {}
    for number in range(8):
        key = f"{number:03b}"
        lookup = [199991, *ids]  # Intentionally the same off-menu ID on both sides.
        for i, bit in enumerate(key, 1):
            if bit == "1":
                lookup[i], lookup[i+3] = lookup[i+3], lookup[i]
        branches[key] = dict(winners=[lookup[j] for j in initial], verified=True,
                             sha256=sha256((model+key).encode()).hexdigest())
    catalog = dict(id="coast", domain="Coastal guide", names=["Ferries", "Tides", "Walks", "Weather"],
                   parent=sha256(model.encode()).hexdigest(), branches=branches)
    return dict(format="wsp.tag-display.v1", model=model, ids=ids, catalogs=[catalog])


def sample_report():
    """B and A+B pass jointly. A alone changes a left error, C loses an old right hit."""
    left = _display("Harbor", [30, 19, 53, 5, 87, 9, 21], [4, 0, 5, 4, 6, 6, 7, 7])
    right = _display("Estuary", [87, 5, 30, 53, 19, 9, 21], [4, 0, 5, 0, 6, 3, 7, 7])
    return dict(format="wsp.dual.v1", left=left, right=right)


def _data(report):
    return json.loads(re.search(r'id="evidence">(.*?)</script>', dual_plot.render(report), re.S)[1])


class DualPlot(unittest.TestCase):
    def test_joint_verdict_and_first_witness(self):
        data = _data(sample_report())
        choices = data["choices"]
        self.assertEqual(choices["000"]["status"], "No change")
        self.assertEqual({k for k,v in choices.items() if v["status"] == "Eligible"}, {"010", "110"})
        self.assertEqual(choices["100"]["left"]["witness"], {"kind":"changed", "row":3})
        self.assertIsNone(choices["100"]["right"]["witness"])
        self.assertEqual(choices["101"]["right"]["witness"], {"kind":"lost", "row":5})
        self.assertEqual(choices["101"]["left"]["witness"], {"kind":"changed", "row":3})
        for key, item in choices.items():
            self.assertEqual(item["status"] == "Eligible",
                             all(item[s]["status"] == "Eligible" for s in ("left", "right")))
            for side in ("left", "right"):
                self.assertEqual(item[side]["status"] == "Blocked", item[side]["witness"] is not None)
                self.assertEqual(item[side]["fresh"], choices["000"][side]["fresh"])
                self.assertEqual(item[side]["sha256"],
                                 sample_report()[side]["catalogs"][0]["branches"][key]["sha256"])

    def test_normalize_with_local_vocabularies(self):
        data = _data(sample_report())
        a = data["choices"]["100"]
        self.assertEqual(a["left"]["tags"], ["1", None, "5", "1", "6", "6", "7", "7"])
        self.assertEqual(a["right"]["tags"], ["1", None, "5", None, "6", "3", "7", "7"])
        self.assertEqual(a["same"], [True, None, True, None, True, False, True, True])
        # Left #5 means tag 4, right #5 means tag 2. Their raw equality cannot imply agreement.
        d = sample_report()
        d["right"] = _display("Estuary", d["right"]["ids"], [2, 0, 5, 0, 6, 3, 7, 7])
        item = _data(d)["choices"]["000"]
        self.assertIs(item["same"][0], False)
        self.assertNotIn("199991", json.dumps(data))
        self.assertNotIn('"ids"', json.dumps(data))

    def test_missing_recovery_stable_flip_and_no_eligible_sets(self):
        report = sample_report()
        report["right"] = _display("Estuary", report["right"]["ids"], [7, 0, 7, 0, 6, 6, 7, 6])
        choices = _data(report)["choices"]
        self.assertFalse(any(v["status"] == "Eligible" for v in choices.values()))
        self.assertEqual(choices["100"]["right"]["witness"], {"kind":"missing", "row":0})
        self.assertEqual(choices["001"]["right"]["witness"], {"kind":"changed", "row":7})
        self.assertEqual(choices["111"]["right"]["witness"], {"kind":"missing", "row":0})
        self.assertEqual(choices["100"]["goals"], ["1", "5", "6", "7"])
        self.assertEqual(choices["111"]["goals"], ["1", "2", "3", "7"])

    def test_reject_mismatch_extra_fields_or_bad_replay(self):
        for invalid in (None, False, [], {}, {"format":"wsp.dual.v1"}):
            with self.assertRaises(ValueError):
                dual_plot.render(invalid)
        for change in (
            lambda d,l,r: d.update(format="wsp.dual.v2"),
            lambda d,l,r: d.update(prompt="PRIVATE"),
            lambda d,l,r: d["left"].update(model="x"*65),
            lambda d,l,r: d["right"].update(ids=[1]*7),
            lambda d,l,r: d["right"].update(catalogs=[r, dict(r, id="second")]),
            lambda d,l,r: r.update(parent=l["parent"]),
            lambda d,l,r: r.update(parent=l["parent"].upper()),
            lambda d,l,r: r.update(id="other"),
            lambda d,l,r: r.update(domain="other"),
            lambda d,l,r: r["names"].reverse(),
            lambda d,l,r: l["branches"]["010"].update(verified=1),
            lambda d,l,r: r["branches"]["011"]["winners"].__setitem__(23,1),
            lambda d,l,r: r["branches"]["100"].update(prompt="PRIVATE"),
        ):
            d = sample_report()
            change(d, d["left"]["catalogs"][0], d["right"]["catalogs"][0])
            with self.subTest(line=change.__code__.co_firstlineno), self.assertRaises(ValueError) as caught:
                dual_plot.render(d)
            self.assertNotIn("PRIVATE", str(caught.exception))

    def test_offline_static_links_and_escaped_operator_labels(self):
        d = sample_report()
        payload = '</script><img src=x onerror="alert(1)"> & /*JS*/'
        d["left"]["model"] = d["right"]["model"] = payload
        for s in ("left", "right"):
            d[s]["catalogs"][0]["names"][0] = payload
        before = json.dumps(d)
        page = dual_plot.render(d)
        self.assertEqual(before, json.dumps(d))
        self.assertEqual(page, dual_plot.render(d))
        self.assertTrue(page.startswith("<!doctype html>"))
        self.assertEqual(page.count("</script>"), 2)
        self.assertEqual(_data(d)["left"]["model"], payload)
        self.assertNotIn(payload, page)
        self.assertCountEqual(re.findall(r'href="([^"]*)"', page),
                              ["left/tags.html", "right/tags.html", "timeline.html"])
        self.assertNotRegex(page, r"https?://|fetch\(|innerHTML|document\.write|eval\(|localStorage|\.href")
        script = re.search(r"<script>(.*?)</script>", page, re.S)[1]
        digest = b64encode(sha256(script.encode()).digest()).decode("ascii")
        self.assertIn("script-src 'sha256-"+digest+"'", page)
        self.assertIn("connect-src 'none'", page)


if __name__ == "__main__":
    unittest.main()
