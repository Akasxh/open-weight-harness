"""Compare the offline preview against the supplied score tables."""

from csv import DictReader
from io import StringIO
import re
import unittest

from wsp_studio import desk


class VisualLanguage(unittest.TestCase):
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
