"""Synthetic cases only for the standalone scope audit."""

from base64 import b64encode
from hashlib import sha256
import json
import re
import unittest

from wsp_studio import scope_plot as plot


PRIVATE = "PRIVATE</script><script>alert(1)</script>"


def _report(decision="refit", choice="ADF"):
    verified = decision == "refit"
    copies = {"A": ["K2", "C"], "C": ["A", "K2"], "H": ["F"], "F": ["H"]}
    replaces = {"A": "B", "D": "A", "G": "D"}
    records = [dict(id=i, copies=copies.get(i, []), replaces=replaces.get(i)) for i in "ABCDEFGH"]
    rows = []
    if verified:
        ids = list("ABCDEFGH") + [f"K{i}" for i in range(1, 5)] + [f"P{i}" for i in range(1, 9)]
        for n, i in enumerate(ids):
            group = "fresh" if i.startswith("P") else "forget" if i in (choice or "") else "retain"
            rows.append(dict(id=i, group=group, before=i not in {"B", "E", "K1", "P3", "P6"},
                             after=i not in {"A", "D", "E", "H", "K2", "P3", "P8"},
                             score_drift=round(((n * 17 + 7) % 23)**2 / 910, 7)))
    return dict(case_sha256="b1" * 32, choice=choice, decision=decision, records=records,
                rows=rows, verified=verified)


def _data(html):
    return json.loads(re.search(r'id="evidence">(.*?)</script>', html, re.S)[1])


class ScopePlot(unittest.TestCase):
    def test_single_case_offline_document(self):
        report = _report()
        html = plot.render(report)
        self.assertEqual(_data(html), report | {"records": [
            r | {"copies": sorted(r["copies"])} for r in report["records"]
        ]})
        self.assertIn("does not establish erasure", html)
        self.assertIn("3 new errors on protected rows", html)
        self.assertIn("Retained losses 2 · Fresh probe losses 1", html)
        self.assertIn("Protected losses", html)
        self.assertIn("default-src 'none'; connect-src 'none'", html)
        script, = re.findall(r"<script>(.*?)</script>", html, re.S)
        digest = b64encode(sha256(script.encode()).digest()).decode("ascii")
        self.assertIn("script-src 'sha256-" + digest + "'", html)
        self.assertNotRegex(html, r"https?://|<script src|innerHTML|fetch\(|eval\(")
        self.assertNotIn(PRIVATE, html)

    def test_fresh_only_loss_and_protected_changes(self):
        case = _report()
        rows = {r["id"]: r for r in case["rows"]}
        for r in rows.values():
            if r["group"] != "forget":
                r.update(after=r["before"], score_drift=0)
        html = plot.render(case)
        self.assertIn("Correctness stayed the same on every protected row", html)
        self.assertIn("Scores changed on 0 of 17 protected rows", html)
        rows["K1"].update(score_drift=0.5)
        self.assertIn("Scores changed on 1 of 17 protected rows", plot.render(case))
        rows["K1"].update(after=True)
        self.assertIn("gained correct predictions without losses", plot.render(case))
        rows["P8"].update(after=False, score_drift=0.2)
        html = plot.render(case)
        self.assertIn("1 new error on protected rows", html)
        self.assertIn("Retained losses 0 · Fresh probe losses 1", html)
        self.assertIn("Scores changed on 2 of 17 protected rows", html)

    def test_deterministic_order(self):
        report = _report()
        expected = plot.render(report)
        report["records"].reverse()
        report["rows"].reverse()
        for r in report["records"]:
            r["copies"].reverse()
        self.assertEqual(plot.render(report), expected)

    def test_all_nonempty_proposals(self):
        for bits in range(1, 256):
            choice = "".join(i for k, i in enumerate("ABCDEFGH") if bits & (1 << k))
            result = _data(plot.render(_report(choice=choice)))
            self.assertTrue(result["verified"])
            self.assertEqual("".join(r["id"] for r in result["rows"] if r["group"] == "forget"), choice)
            self.assertEqual(len(result["rows"]), 20)

    def test_decisions_without_measurements(self):
        for status, choice in (("proposed", "AC"), ("blocked", "A"), ("clarify", "?"),
                               ("empty", "-"), ("failed", None)):
            report = _report(status, choice)
            data = _data(plot.render(report))
            self.assertFalse(data["verified"])
            self.assertEqual(data["rows"], [])
            self.assertEqual((data["decision"], data["choice"]), (status, choice))
            self.reject(report | {"verified": True})
            self.reject(report | {"rows": _report()["rows"]})

    def reject(self, report):
        with self.assertRaises(ValueError) as ctx:
            plot.render(report)
        self.assertNotIn(PRIVATE, str(ctx.exception))

    def test_incomplete_or_inconsistent(self):
        case = _report()
        for field, values in {
            "choice": (None, "?", "-", "", "AA", "DA", "AB", "K2", PRIVATE),
            "decision": ("blocked", PRIVATE),
            "verified": (1, False),
            "case_sha256": ("f" * 63, "g" * 64, PRIVATE),
            "records": (case["records"][:-1], case["records"][:1] * 8),
            "rows": ([], case["rows"][:-1], case["rows"][:1] * 20)
        }.items():
            self.reject({k:v for k, v in case.items() if k != field})
            for value in values:
                self.reject(case | {field: value})
        self.reject(case | {"authorization": PRIVATE})

    def test_invalid_links_and_protected_rows(self):
        for change in (dict(id="P1"), dict(id=PRIVATE), dict(copies=["K5"]), dict(copies=["P1"]),
                       dict(copies=["A"]), dict(copies="B"), dict(copies=["G", "G"]),
                       dict(replaces="K1"), dict(replaces="A"), dict(replaces=PRIVATE), dict(text=PRIVATE)):
            case = _report()
            case["records"][0].update(change)
            self.reject(case)
        for i, group in ((0, "retain"), (1, "forget"), (8, "forget"), (12, "retain")):
            case = _report()
            case["rows"][i]["group"] = group
            self.reject(case)
        for change in (dict(before=1), dict(after=None), dict(id=PRIVATE), dict(group=PRIVATE),
                       dict(raw=PRIVATE), dict(score_drift=True), dict(score_drift=-1),
                       dict(score_drift=float("inf")), dict(score_drift=float("nan"))):
            case = _report()
            case["rows"][0].update(change)
            self.reject(case)


if __name__ == "__main__":
    unittest.main()
