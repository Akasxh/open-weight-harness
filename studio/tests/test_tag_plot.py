"""Synthetic output-row swaps only. No model, artifacts, or recorded cases."""

from base64 import b64encode
from hashlib import sha256
import json
import re
import unittest

from wsp_studio import tag_plot as plot


def _case(name, domain, topics, fresh, ids):
    # Numbers in the fixture are printed tags. Zero is an unrelated token.
    initial = [4]*4 + [5]*4 + [6]*4 + [7]*4 + fresh
    branches = {}
    for number in range(8):
        key = f"{number:03b}"
        mapping = [190001, *ids]
        for i, bit in enumerate(key, 1):
            if bit == "1":
                mapping[i], mapping[i+3] = mapping[i+3], mapping[i]
        branches[key] = dict(sha256=sha256((name+key).encode()).hexdigest(),
                             winners=[mapping[tag] for tag in initial], verified=True)
    return dict(id=name, domain=domain, names=topics, parent="a"*64, branches=branches)


def sample_display():
    """Offer a blocked link, a panel with zero eligible requests and a clean panel."""
    ids = [18, 42, 0, 103, 72, 200000, 114]
    return {
        "format": "wsp.tag-display.v1", "model": "Synthetic demonstration", "ids": ids,
        "catalogs": [
            _case("harbor", "Harbor schedules", ["Ferries", "Tides", "Cargo", "Weather"],
                  [4, 0, 5, 4, 6, 6, 7, 6], ids),
            _case("garden", "Garden notes", ["Herbs", "Vines", "Bulbs", "Ferns"],
                  [4, 1, 2, 5, 0, 7, 7, 7], ids),
            _case("museum", "Museum guide", ["Prints", "Sculpture", "Paintings", "Ceramics"],
                  [4, 4, 5, 5, 6, 6, 7, 7], ids),
        ],
    }


def _data(page):
    return json.loads(re.search(r'id="evidence">(.*?)</script>', page, re.S)[1])


class TagPlot(unittest.TestCase):
    def test_eligibility_and_protected_misses(self):
        first, second, third = _data(plot.render(sample_display()))["catalogs"]
        def grades(catalog):
            return {key: branch["score"] for key, branch in catalog["branches"].items()}
        linked, none, clean = map(grades, (first, second, third))
        for scores in linked, none, clean:
            self.assertEqual(scores["000"]["status"], "No change")
            self.assertTrue(all(item["fit"] == 16 for item in scores.values()))
        self.assertEqual({k for k, s in linked.items() if s["status"] == "Eligible"}, {"010", "110"})
        self.assertTrue(all(none[f"{i:03b}"]["status"] == "Blocked" for i in range(1, 8)))
        self.assertTrue(all(clean[f"{i:03b}"]["status"] == "Eligible" for i in range(1, 8)))
        self.assertEqual(linked["100"]["restored"], [1, 0, 0])
        self.assertEqual(linked["100"]["changed"], [3])  # B2 changed from one wrong tag to another.
        self.assertEqual(linked["100"]["fresh"], linked["000"]["fresh"])
        self.assertEqual(linked["110"]["restored"], [1, 1, 0])
        self.assertEqual(linked["111"]["changed"], [7])  # D2 is always protected.
        self.assertEqual(none["100"]["lost"], [1])
        self.assertEqual(none["010"]["lost"], [2])
        self.assertEqual(none["001"]["restored"], [0, 0, 0])
        self.assertEqual(none["001"]["lost"], [])
        self.assertEqual(none["001"]["changed"], [])
        self.assertEqual(clean["111"]["restored"], [2, 2, 2])
        self.assertEqual(clean["111"]["fresh"], 8)

    def test_all_winners_and_token_ids_survive(self):
        display = sample_display()
        original = json.dumps(display)
        page = plot.render(display)
        self.assertEqual(original, json.dumps(display))
        self.assertEqual(page, plot.render(display))
        data = _data(page)
        self.assertEqual(display["ids"], data["ids"])
        for a, b in zip(display["catalogs"], data["catalogs"], strict=True):
            for key, original in a["branches"].items():
                branch = b["branches"][key]
                for name in ("sha256", "winners"):
                    self.assertEqual(original[name], branch[name])
                for i, wanted in enumerate(branch["score"]["goals"]):
                    self.assertEqual([wanted]*4, branch["winners"][4*i:4*i+4])

    def test_offline_and_untrusted_labels(self):
        display = sample_display()
        payload = '</script><img src=x onerror="alert(1)"> & /*JS*/'
        display["model"] = display["catalogs"][0]["names"][1] = payload
        page = plot.render(display)
        self.assertTrue(page.startswith("<!doctype html>"))
        self.assertEqual(page.count("</script>"), 2)
        self.assertNotIn(payload, page)
        self.assertEqual(_data(page)["model"], payload)
        self.assertEqual(_data(page)["catalogs"][0]["names"][1], payload)
        self.assertNotRegex(page, r"https?://|fetch\(|innerHTML|document\.write|eval\(|localStorage")
        script = re.search(r"<script>(.*?)</script>", page, re.S)[1]
        digest = b64encode(sha256(script.encode()).digest()).decode("ascii")
        self.assertIn("script-src 'sha256-"+digest+"'", page)
        self.assertIn("connect-src 'none'", page)

    def test_bad_shape_data_and_provenance(self):
        for invalid in (None, False, {}, [], "unknown"):
            with self.assertRaises(ValueError):
                plot.render(invalid)
        for change in (
            lambda d,c,b: d.update(format="wsp.tag-display.v2"),
            lambda d,c,b: d.update(raw="PRIVATE"),
            lambda d,c,b: d.update(model="M"*65),
            lambda d,c,b: d["ids"].__setitem__(0, True),
            lambda d,c,b: d["ids"].__setitem__(0, 42),
            lambda d,c,b: d["ids"].__setitem__(0, -1),
            lambda d,c,b: d["ids"].__setitem__(0, 200001),
            lambda d,c,b: d["ids"].pop(),
            lambda d,c,b: d.update(catalogs=[]),
            lambda d,c,b: d.update(catalogs=d["catalogs"]*3),
            lambda d,c,b: c.update(id=d["catalogs"][1]["id"]),
            lambda d,c,b: c.update(id="q"*17),
            lambda d,c,b: c.update(domain="q"*81),
            lambda d,c,b: c.update(names=["x"]*3),
            lambda d,c,b: c["names"].__setitem__(0, "x"*81),
            lambda d,c,b: c["names"].__setitem__(0, None),
            lambda d,c,b: c.update(parent="a"*63),
            lambda d,c,b: c.update(private="PRIVATE"),
            lambda d,c,b: c["branches"].pop("001"),
            lambda d,c,b: c["branches"].update(extra=b),
            lambda d,c,b: b.update(private="PRIVATE"),
            lambda d,c,b: b.update(verified=1),
            lambda d,c,b: b.update(verified=False),
            lambda d,c,b: b.update(sha256="A"*64),
            lambda d,c,b: b.update(sha256=c["branches"]["100"]["sha256"]),
            lambda d,c,b: b["winners"].pop(),
            lambda d,c,b: b["winners"].__setitem__(0, True),
            lambda d,c,b: b["winners"].__setitem__(16, -1),
            lambda d,c,b: b["winners"].__setitem__(17, 200001),
        ):
            d = sample_display()
            c = d["catalogs"][0]
            change(d, c, c["branches"]["010"])
            with self.subTest(line=change.__code__.co_firstlineno), self.assertRaises(ValueError) as caught:
                plot.render(d)
            self.assertNotIn("PRIVATE", str(caught.exception))

    def test_reject_wrong_fit_and_inconsistent_exchanges(self):
        invalid = sample_display()
        for branch in invalid["catalogs"][0]["branches"].values():
            branch["winners"][0] = 190001  # Consistently wrong despite respecting every swap.
        with self.assertRaises(ValueError):
            plot.render(invalid)
        for key in ("000", "100", "010", "001", "110", "101", "011", "111"):
            for row in (0, 15, 16, 17, 19, 22, 23):
                d = sample_display()
                d["catalogs"][0]["branches"][key]["winners"][row] = 190002
                with self.subTest(key=key, row=row), self.assertRaises(ValueError):
                    plot.render(d)


if __name__ == "__main__":
    unittest.main()
