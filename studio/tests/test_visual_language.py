"""Offline presentation contracts shared by the desk, viewer and reports."""

from csv import DictReader
from importlib.resources import files
from io import StringIO
import re
import unittest

from wsp_studio import desk


class VisualLanguage(unittest.TestCase):
    def test_static_palette_and_plain_product_name(self):
        root = files("wsp_studio")
        screens = [
            "desk/desk.html", "desk/compare_page.py", "desk/inspect_scores_page.py",
            "web/index.html", "web/app.js", "web/style.css", "web/parallel.css",
            "web/parallel.js", "scope_compare.py",
            *(name + "_plot.py" for name in
              ("scope", "tag", "token", "write", "dual", "head", "digit", "pipeline", "forecast")),
        ]
        colors = 0
        for name in screens:
            with self.subTest(asset=name):
                source = root.joinpath(name).read_text(encoding="utf-8")
                if name.endswith((".html", ".py")):
                    self.assertIn("Open Weight Harness", source)
                self.assertNotIn("M1 7h7v16H1z", source)
                self.assertNotRegex(source, r'class="brand">\s*<(?:img|svg)\b')
                for color in re.findall(r"#([0-9a-fA-F]{8}|[0-9a-fA-F]{6}|[0-9a-fA-F]{3,4})(?![\w-])", source):
                    width = 2 if len(color) >= 6 else 1
                    rgb = [color[i * width:(i + 1) * width].lower() for i in range(3)]
                    self.assertEqual(len(set(rgb)), 1, "#" + color)
                    colors += 1
                for rgb in re.findall(r"rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)", source):
                    self.assertEqual(len(set(rgb)), 1, rgb)
        self.assertGreater(colors, 0)

    def test_scriptless_preview_matches_every_csv_column_order_and_tie(self):
        assets = desk.contents()
        start = assets["Start.html"].decode()

        def read(stem):
            rows = DictReader(StringIO(assets[f"Data/example/{stem}.csv"].decode()))
            return {row.pop("id"): row for row in rows}

        def margin(row, label):
            return int(row[label]) - max(int(v) for k, v in row.items() if k != label)

        def signed(n):
            return f"{n:+d}".replace("-", "−") if n else "0"

        labels, baseline = read("labels"), read("before")
        for edit in ("left", "right", "both"):
            with self.subTest(edit=edit):
                candidate = read(edit)
                expected = []
                for key, case in labels.items():
                    before = margin(baseline[key], case["label"])
                    after = margin(candidate[key], case["label"])
                    outcome = (("Missed", "Fixed"), ("Lost", "Kept"))[before > 0][after > 0]
                    expected.append((f"{signed(before)} → {signed(after)}", outcome))
                pattern = (rf'<div class="row" data-edit="{edit}">[^<]*<strong>[^<]*</strong>'
                           r'.*?<span class="value">([^<]+)</span><em[^>]*>([^<]+)</em>')
                self.assertEqual(re.findall(pattern, start, re.S), expected)
