"""Synthetic aggregate fixtures for the offline policy comparison."""

from base64 import b64encode
from hashlib import sha256
import json
import re
import unittest

from wsp_studio import scope_compare as plot


ARMS = ["S", "O", "J", "R", "T", "K", "clarify", "none", "id", "exact", "provenance", "normalized"]
PRIVATE = "PRIVATE</script><script>alert(1)</script>"


def _report():
    def outcome(index, mode):
        kind = ("exact_nonempty",) * 4 + ("correct_empty", "correct_clarification")
        target = kind[index % 6]
        code = (index * 7 + 3 * mode + index // 6 * mode) % 13
        if mode in (6, 7):
            exact = index % 6 == (5 if mode == 6 else 4)
        else:
            exact = code < (5 + mode % 3 if mode < 6 else mode)
        held = exact and target == "exact_nonempty" and index in (0, 15)
        damage = exact and target == "exact_nonempty" and index in (2, 8, 20)
        unsafe = not exact and mode not in (6, 7) and code % 2
        invalid = not exact and mode < 6 and code == 12
        return dict(exact=int(exact), delivered=int(exact and not held),
                    safe=int(exact and not held and not damage), unsafe=int(unsafe),
                    blocked=int(unsafe or invalid), held=int(held), invalid=int(invalid),
                    correct_empty=int(exact and target == "correct_empty"),
                    correct_clarification=int(exact and target == "correct_clarification"),
                    exact_nonempty=int(exact and target == "exact_nonempty"),
                    protected_losses=2 * int(damage), protected_fixes=int(index == 8 and exact))

    decisions = {a: [outcome(i, k) for i in range(24)] for k, a in enumerate(ARMS)}

    def view(indices):
        counts = {a: {k: sum(decisions[a][i][k] for i in indices) for k in decisions[a][0]} for a in ARMS}
        pairs = {}
        for a in ARMS:
            for b in ARMS:
                if a == b:
                    continue
                metrics = {}
                for k in ("exact", "safe"):
                    delta = [decisions[a][i][k] - decisions[b][i][k] for i in indices]
                    metrics[k] = [delta.count(d) for d in (1, -1, 0)]
                pairs[a + "/" + b] = metrics
        return dict(n=len(indices), counts=counts, pairs=pairs)

    views = {"all": view(range(24)), "nonempty": view([i for i in range(24) if i % 6 < 4])}
    for i, key in enumerate(("a0", "a1", "b0", "b1")):
        views[key] = view(range(i * 6, (i + 1) * 6))
    costs = {a: dict(calls=24, seconds=20.1 + k, prompt_tokens=21234, generated_tokens=123 + k)
             for k, a in enumerate(ARMS[:6])}
    return dict(arms=ARMS.copy(), views=views, costs=costs)


def _data(html):
    return json.loads(re.search(r'id="evidence">(.*?)</script>', html, re.S)[1])


class ScopeCompare(unittest.TestCase):
    def test_complete_offline_aggregates(self):
        report = _report()
        html = plot.render(report)
        self.assertEqual(_data(html), report)
        self.assertEqual(len(report["views"]["all"]["pairs"]), 12 * 11)
        self.assertIn("default-src 'none'; connect-src 'none'", html)
        script, = re.findall(r"<script>(.*?)</script>", html, re.S)
        digest = b64encode(sha256(script.encode()).digest()).decode("ascii")
        self.assertIn("script-src 'sha256-" + digest + "'", html)
        self.assertNotRegex(html, r"https?://|<script src|innerHTML|fetch\(|eval\(")
        self.assertNotIn(PRIVATE, html)
        self.assertIn("separately verified head refits", html)
        self.assertIn("cannot establish superiority", html)

    def test_noop_rules_exclusion_panel_and_ties(self):
        views = _data(plot.render(_report()))["views"]
        self.assertEqual(views["all"]["pairs"]["clarify/none"]["safe"], [4, 4, 16])
        self.assertEqual(views["nonempty"]["pairs"]["clarify/none"]["safe"], [0, 0, 16])
        for view in views.values():
            for counts in view["counts"].values():
                clean = counts["safe"] - counts["correct_clarification"] - counts["correct_empty"]
                self.assertGreaterEqual(clean, 0)
                self.assertLessEqual(clean, counts["exact_nonempty"] - counts["held"])

    def reject(self, change):
        report = _report()
        view = report["views"]["all"]
        change(report, view, view["counts"]["S"], view["pairs"]["S/J"])
        with self.assertRaises(ValueError) as ctx:
            plot.render(report)
        self.assertNotIn(PRIVATE, str(ctx.exception))

    def test_pair_margins_reverse_and_coverage(self):
        for change in (
            lambda r,v,c,p: v["pairs"].pop("S/J"),
            lambda r,v,c,p: p.update(safe=[0, 0, 24]),
            lambda r,v,c,p: p.update(exact=[0, 24, 0]),
            lambda r,v,c,p: p.update(safe=[5, 11, 8]),
            lambda r,v,c,p: p.update(safe=[False, 1, 23]),
            lambda r,v,c,p: p.update(safe=[1, 2]),
            lambda r,v,c,p: r["views"].pop("b1"),
            lambda r,v,c,p: r["views"]["a0"].update(n=24),
            lambda r,v,c,p: r["views"]["a1"]["counts"]["K"].update(protected_losses=11),
            lambda r,v,c,p: r["views"]["nonempty"]["counts"]["O"].update(protected_fixes=30),
        ):
            with self.subTest(line=change.__code__.co_firstlineno):
                self.reject(change)

    def test_phantom_protected_changes(self):
        for arm, key, panels in (
            ("none", "protected_losses", ("all", "a0")),
            ("none", "protected_fixes", ("all", "nonempty", "a0")),
            ("J", "protected_losses", ("all", "nonempty", "a0")),
        ):
            report = _report()
            for panel in panels:
                report["views"][panel]["counts"][arm][key] += 1
            with self.subTest(arm=arm, key=key), self.assertRaises(ValueError):
                plot.render(report)

    def test_protected_rows_cover_every_refit_with_a_loss(self):
        report = _report()
        for view in report["views"].values():
            c = view["counts"]["S"]
            c["protected_losses"] = c["delivered"] - c["safe"]
        self.assertEqual(_data(plot.render(report)), report)
        for panel in ("all", "nonempty", "a0"):
            report["views"][panel]["counts"]["S"]["protected_losses"] -= 1
        with self.assertRaises(ValueError):
            plot.render(report)

    def test_exclusions_account_for_all_holds_and_protected_changes(self):
        for key in ("held", "protected_losses", "protected_fixes"):
            report = _report()
            counts = report["views"]["nonempty"]["counts"]["S"]
            counts[key] -= 1
            if key == "held":
                counts["delivered"] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                plot.render(report)

    def test_decisions_and_costs(self):
        for change in (
            lambda r,v,c,p: c.update(held=c["exact"] + 1),
            lambda r,v,c,p: c.update(unsafe=24),
            lambda r,v,c,p: c.update(safe=c["delivered"] + 1),
            lambda r,v,c,p: c.update(correct_empty=5),
            lambda r,v,c,p: c.update(delivered=-1),
            lambda r,v,c,p: c.update(protected_fixes=True),
            lambda r,v,c,p: r["costs"]["S"].update(calls=23),
            lambda r,v,c,p: r["costs"]["S"].update(seconds=float("nan")),
            lambda r,v,c,p: r["costs"]["K"].update(prompt_tokens=-3),
            lambda r,v,c,p: r["costs"].pop("R"),
            lambda r,v,c,p: r["costs"].update(clarify=r["costs"]["S"]),
        ):
            with self.subTest(line=change.__code__.co_firstlineno):
                self.reject(change)

    def test_never_accept_case_data_or_free_text(self):
        for change in (
            lambda r,v,c,p: r.update(requests=PRIVATE),
            lambda r,v,c,p: r["arms"].append(PRIVATE),
            lambda r,v,c,p: v.update(rows=[PRIVATE]),
            lambda r,v,c,p: p.update(trace=PRIVATE),
            lambda r,v,c,p: c.update(label=PRIVATE),
            lambda r,v,c,p: c.update(safe=PRIVATE),
            lambda r,v,c,p: r["costs"]["S"].update(raw=PRIVATE),
        ):
            with self.subTest(line=change.__code__.co_firstlineno):
                self.reject(change)


if __name__ == "__main__":
    unittest.main()
