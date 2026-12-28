"""Synthetic feature maps and scores only. No dataset, fit, or saved patches."""

from base64 import b64encode
from hashlib import sha256
import json
import re
import unittest

from wsp_studio import digit_plot


def _image(i, uid):
    # Seven-segment glyphs. A reserved cell identifies the synthetic score row.
    label = i % 10
    segments = ("abcdef", "bc", "abdeg", "abcdg", "bcfg", "acdfg", "acdefg", "abc", "abcdefg", "abcdfg")
    stroke = {"a": (10,11,12,13), "b": (13,21,29), "c": (37,45,53), "d": (50,51,52,53),
              "e": (34,42,50), "f": (10,18,26), "g": (26,27,28,29)}
    pixels = [0]*64
    for part in segments[label]:
        for p in stroke[part]:
            pixels[p] = 16 - (p+i)%5
    pixels[56+label-8 if label >= 8 else label] = 16
    return dict(id=uid, label=label, pixels=pixels)


def _model(changes):
    weights = [[0.]*10 for _ in range(65)]
    classes = []
    for digit in range(10):
        values = [-.1]*10
        values[(digit+1)%10] = .5
        values[digit] = changes.get(digit, .23 if digit in (1,2) else .79)
        weights[56+digit-8 if digit >= 8 else digit] = values.copy()
        classes.append(values)
    return dict(weights=weights, scores=[classes[i%10].copy() for i in range(160)])


def sample_data(mode="mixed"):
    """D02 masks a lost strict hit at test 100 while retaining its greedy digit."""
    train = [_image(i, 100+i*4) for i in range(384)]
    test = [_image(i, 100+i*11%160) for i in range(160)]
    parent = _model({})
    requests, j = [], 0
    for i in range(48):
        variant = ("loss", "tie", "up", "stable", "gain")[i%5] if mode == "mixed" else mode
        moves = {"loss":{0:.19}, "tie":{0:.5,1:.91}, "up":{0:.25,1:.81,2:.90}, "stable":{}, "gain":{1:.93}}
        model = _model(moves[variant])
        n = (1,4,19)[i//16]
        changes = {"loss":([0],[]), "tie":([0],[1]), "up":([0],[1,2]), "stable":([],[]), "gain":([],[1])}
        lost, gained = changes[variant]
        requests.append(dict(id=f"D{i+1:02d}", removed=[x["id"] for x in train[j:j+n]], **model,
                             losses=[x["id"] for x in test if x["label"] in lost],
                             gains=[x["id"] for x in test if x["label"] in gained],
                             patch_sha256=sha256(str(i).encode()).hexdigest(),
                             weight_error=2.3e-15, score_error=0.0))
        j += n
    return dict(format="wsp.digit-impact.v1", train=train, test=test, parent=parent, requests=requests)


class DigitPlot(unittest.TestCase):
    def test_self_contained_and_faithful(self):
        data = sample_data()
        original = json.dumps(data)
        page = digit_plot.render(data)
        self.assertEqual(original, json.dumps(data))
        self.assertEqual(page, digit_plot.render(data))
        self.assertEqual(json.loads(re.search(r'id="evidence">(.*?)</script>', page, re.S)[1]), data)
        self.assertTrue(page.startswith("<!doctype html>"))
        self.assertEqual(page.count("</script>"), 2)
        self.assertNotRegex(page, r"fetch\(|innerHTML|document\.write|eval\(|localStorage| src=")
        self.assertEqual(re.findall(r'https?://[^"]+', page),
                         ["https://doi.org/10.24432/C50P49", "https://creativecommons.org/licenses/by/4.0/"])
        script = re.search(r"<script>(.*?)</script>", page, re.S)[1]
        digest = b64encode(sha256(script.encode()).digest()).decode("ascii")
        self.assertIn("script-src 'sha256-"+digest+"'", page)
        self.assertIn("connect-src 'none'", page)

    def test_ties_and_fallback_panels(self):
        data = sample_data()
        self.assertEqual(data["requests"][1]["scores"][0][:2], [.5,.5])
        self.assertIn(100, data["requests"][1]["losses"])
        for mode in ("stable", "loss", "gain"):
            self.assertIsInstance(digit_plot.render(sample_data(mode)), str)

    def test_reject_malformed_or_misleading_display(self):
        for change in (
            lambda d,r:d.update(format="other"),
            lambda d,r:d.update(private="PRIVATE"),
            lambda d,r:d["test"][0].update(id=d["test"][1]["id"]),
            lambda d,r:d["train"][0]["pixels"].__setitem__(0, 17),
            lambda d,r:d["train"][0].update(label=True),
            lambda d,r:d["requests"].pop(),
            lambda d,r:r.update(id="</script>"),
            lambda d,r:r.update(patch_sha256="x"*64),
            lambda d,r:r.update(weight_error=-1.),
            lambda d,r:r.update(removed=d["requests"][0]["removed"]),
            lambda d,r:r["weights"].pop(),
            lambda d,r:r["scores"][0].__setitem__(0,float("nan")),
            lambda d,r:r["losses"].reverse(),
            lambda d,r:r["losses"].remove(100),
            lambda d,r:r["gains"].append(100),
        ):
            data = sample_data()
            change(data, data["requests"][1])
            with self.subTest(line=change.__code__.co_firstlineno), self.assertRaises(ValueError):
                digit_plot.render(data)


if __name__ == "__main__":
    unittest.main()
