"""Synthetic attention-head report fixtures. Pure standard library, no model access."""

from base64 import b64encode
from copy import deepcopy
from hashlib import sha256
from html.parser import HTMLParser
import json
import math
import re
import unittest

from wsp_studio.head_plot import render


def fixture(layers=6, heads=8, count=16, *, sample=False):
    hidden = "</script><img src='private/file'><script>bad()</script>"
    report = dict(layout=dict(architecture="gpt_neox", layers=layers, query_heads=heads,
                              head_dim=64, vocab=1024, path=hidden),
                  identity=dict(model_type="gpt_neox", state_sha256="a7" * 32, file=hidden),
                  maps={}, nominees={}, effects={}, private=hidden)
    for j, (name, n) in enumerate((("gradient", 10), ("attention", 12), ("activation", 2),
                                   ("weight", 8), ("fixed", 0), ("product", 12))):
        n %= layers * heads
        l, h = divmod(n, heads)
        score = None
        if name != "fixed":
            score = 0.254 + j * .05
            matrix = [[.10 * math.sin((i + k * 5 + j) / 4) + (.12 if j else 0)
                       for k in range(heads)] for i in range(layers)]
            matrix[l][h] = score
            report["maps"][name] = matrix
        estimate = report["maps"]["gradient"][l][h]
        report["nominees"][name] = dict(layer=l, head=h, score=score, ties=1, path=hidden,
            calibration=dict(first_abs=.05, repeat=estimate+.05, selective=estimate, text=hidden))
        rows = []
        for i in range(count):
            first = math.cos(i + n) * (i + 1) * .01
            repeat = .13 * math.sin((i + n) * .47) + (n - 5) * .015
            rows.append(dict(id=hidden+str(i), family="sample" if sample else ("stdlib" if i%2 else "numpy"),
                             first_drop=first, repeat_drop=repeat, selective=repeat-abs(first),
                             first_flip=i == 4, repeat_flip=i % 5 == 0, note=hidden))
        report["effects"][name] = rows
    report["maps"]["unknown"] = hidden
    report["effects"]["other"] = hidden
    return report


def embedded(page):
    source = re.search(r"<script>(.*?)</script>", page, re.S).group(1)
    return json.loads(re.search(r"const data=(.+?);\n", source).group(1))


class PageParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.references = []
        self.tags = []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        for attr, value in attrs:
            if attr in ("src", "href", "action", "srcset") or attr.startswith("on"):
                self.references.append(value)


class HeadPlotTests(unittest.TestCase):
    def test_offline_script_and_public_fields_only(self):
        obj = fixture()
        before = deepcopy(obj)
        page = render(obj)
        self.assertEqual(before, obj)
        self.assertEqual(page, render(obj))
        parser = PageParser()
        parser.feed(page)
        self.assertEqual(parser.references, [])
        self.assertEqual(parser.tags.count("script"), 1)
        source = re.search(r"<script>(.*?)</script>", page, re.S).group(1)
        digest = b64encode(sha256(source.encode()).digest()).decode()
        self.assertIn("script-src 'sha256-" + digest + "'", page)
        for sensitive in ("private/file", "bad()", "http:", "https:", "fetch(", "innerHTML"):
            self.assertNotIn(sensitive, page)
        public = embedded(page)
        self.assertEqual(len(public["nominees"]), 6)
        self.assertEqual(len(public["effects"]), 6)
        self.assertEqual(len(public["maps"]), 5)
        self.assertEqual(public["effects"]["attention"], public["effects"]["product"])
        self.assertEqual(public["effects"]["gradient"][0]["pair"], 1)
        self.assertNotIn("id", public["effects"]["gradient"][0])
        self.assertEqual(public["maps"]["gradient"], obj["maps"]["gradient"])

    def test_either_layout_and_sample_family(self):
        obj = fixture(28, 12, 4, sample=True)
        obj["layout"]["model_type"] = obj["identity"]["model_type"] = "qwen2"
        del obj["layout"]["architecture"]
        data = embedded(render(obj))
        self.assertEqual(data["architecture"], "qwen2")
        self.assertEqual(data["effects"]["gradient"][0]["family"], "sample")

    def test_align_by_private_id_and_reject_unmatched_nominees(self):
        obj = fixture()
        expected = render(obj)
        obj["effects"]["attention"].reverse()
        self.assertEqual(render(obj), expected)
        obj["effects"]["activation"].pop()
        with self.assertRaisesRegex(ValueError, "^invalid head sensitivity report$"):
            render(obj)

    def test_bad_values_and_conflicting_shared_measurements(self):
        for field, value in (("id", "other"), ("first_flip", 1), ("repeat_drop", float("inf")),
                             ("selective", 10), ("family", "private/path"), ("repeat_flip", False)):
            with self.subTest(field=field):
                obj = fixture()
                obj["effects"]["product"][0][field] = value
                with self.assertRaises(ValueError):
                    render(obj)
        obj = fixture()
        obj["maps"]["gradient"][0].pop()
        with self.assertRaises(ValueError):
            render(obj)
        obj = fixture()
        obj["nominees"]["gradient"]["head"] = -1
        with self.assertRaises(ValueError):
            render(obj)

    def test_flat_map_and_overlapping_points_keep_all_pairs(self):
        obj = fixture(1, 1, 3, sample=True)
        for rule in obj["nominees"]:
            rows = obj["effects"][rule]
            for r in rows:
                r.update(first_drop=0, repeat_drop=0, selective=0)
        data = embedded(render(obj))
        self.assertEqual(len(data["effects"]["fixed"]), 3)
        self.assertEqual(data["maps"]["gradient"], [[.254]])


if __name__ == "__main__":
    unittest.main()
