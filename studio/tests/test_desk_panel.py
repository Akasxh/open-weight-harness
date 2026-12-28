"""Exhaustive tiny panels and contract faults. No model, files or recorded results.

Run python -B -m unittest discover -s studio/tests -p test_desk_panel.py
"""

import json
from fractions import Fraction
from functools import cache
from itertools import product
from unittest import TestCase

from wsp_studio.desk.panel import audit, loads


def possible_menus(job, threshold):
    """Enumerate missing bit maps, then the complete menu in each possible world."""
    targets, protected = job["target"], job["protected"]
    keys = [*targets, *protected]

    def qualifies(after):
        fixed = sum(not hit and after[k] for k, hit in targets.items())
        broken = sum(hit and not after[k] for k, hit in targets.items())
        return fixed >= threshold + broken and all(after[k] >= hit for k, hit in protected.items())

    options = []
    for action in job["actions"].values():
        if action == "pending":
            options.append({qualifies(dict(zip(keys, bits))) for bits in product((0, 1), repeat=len(keys))})
        else:
            options.append({action != "failed" and qualifies(action)})
    return {frozenset((False, *outcomes)) for outcomes in product(*options)}  # Free hold.


def selections(keys, choices):
    return [frozenset(k for k, bit in zip(keys, bits) if bit) for bits in product(*choices)]


@cache
def exact(w, l):
    signs = product((-1, 1), repeat=w + l)
    extreme = sum(abs(sum(draw)) >= abs(w - l) for draw in signs)
    return Fraction(extreme, 2**(w + l))


def pair(selected, other, margin, panel):
    w, l = len(selected - other), len(other - selected)
    p = exact(w, l)
    passed = w - l >= margin and (not panel["sign_test"] or p < Fraction(1, 20))
    return dict(wins=w, losses=l, ties=len(panel["jobs"]) - w - l, net=w - l, passed=passed, p=str(p))


def oracle(panel):
    """Existential over legal policies, then classify across all completions."""
    jobs, rivals = panel["jobs"], panel["rivals"]
    states = [possible_menus(job, panel["min_gain"]) for job in jobs.values()]
    alternatives = []
    for r in rivals.values():
        alternatives.append(selections(jobs, [(False, True)] * len(jobs)) if r["hits"] is None
                            else [frozenset(r["hits"])])
    outcomes, reachable = set(), []
    for menus in product(*states):
        choices = selections(jobs, menus)
        reachable.append(set.union(set(), *choices))
        for rivals_now in product(*alternatives):
            outcomes.add(any(all(pair(s, t, r["margin"], panel)["passed"]
                                 for t, r in zip(rivals_now, rivals.values())) for s in choices))
    verdict = "OPEN" if outcomes == {True} else "BLOCKED" if outcomes == {False} else "UNKNOWN"
    return verdict, set.intersection(*reachable), set.union(*reachable)


def job(code="Y"):
    item = {"target": {"t": 0}, "protected": {"p": 1}, "actions": {}}
    actions = {"Y": {"t": 1, "p": 1}, "N": {"t": 1, "p": 0}, "F": "failed", "?": "pending"}
    item["actions"] = {str(i): actions[c] for i, c in enumerate(code)}
    return item


def example(pattern="Y", sign=False):
    return dict(schema="owh-panel-1", independent=True, min_gain=1, sign_test=sign,
                jobs={str(i): job(c) for i, c in enumerate(pattern)},
                rivals={"r": {"hits": [], "margin": 1}})


class IndependentOracle(TestCase):
    def compare(self, panel, details=False):
        status, lower, upper = oracle(panel)
        actual = audit(panel, details=details)
        self.assertEqual((actual["verdict"], actual["jobs"], actual["lower"], actual["upper"]),
                         (status, len(panel["jobs"]), len(lower), len(upper)), panel)
        self.assertEqual(actual["rivals"].keys(), panel["rivals"].keys())
        for key, r in panel["rivals"].items():
            record = actual["rivals"][key]
            if r["hits"] is None:
                for field in ("hits", "lower", "upper"):
                    self.assertIsNone(record[field])
                continue
            self.assertEqual(record["hits"], len(r["hits"]))
            for boundary, chosen in (("lower", lower), ("upper", upper)):
                expected = pair(chosen, set(r["hits"]), r["margin"], panel)
                self.assertEqual({k: record[boundary][k] for k in expected}, expected, panel)

    def test_target_and_protection_truth_tables(self):
        for bits in product((0, 1), repeat=8):
            for threshold in (1, 2):
                panel = example()
                panel["min_gain"] = threshold
                panel["jobs"]["0"] = dict(target=dict(zip("ab", bits[:2])),
                                          protected=dict(zip("cd", bits[2:4])),
                                          actions={"one": dict(zip("abcd", bits[4:]))})
                self.compare(panel)

    def test_same_action_required(self):
        panel = example()
        current = panel["jobs"]["0"]
        current.update(target={"t": 0, "u": 0, "v": 1}, protected={"p": 1, "q": 0})
        current["actions"] = {str(i): dict(zip("tuvpq", map(int, row))) for i, row in
                              enumerate(("10110", "01110", "11101", "11010"))}
        # Separate single fixes, a protection swap and a regression. None gives net +2 safely.
        for state in ("failed", "pending"):
            current["actions"]["last"] = state
            for threshold in (1, 2, 3):
                panel["min_gain"] = threshold
                self.compare(panel, details=True)

    def test_all_three_job_states_and_missing_rivals(self):
        for pattern in product(("Y", "N", "?"), repeat=3):
            panel = example(pattern)
            rivals = [*map(list, selections(panel["jobs"], [(0, 1)] * 3)), None]
            for known_or_missing, second in product(rivals, ([], ["1"], None)):
                panel["rivals"] = dict(first=dict(margin=1, hits=known_or_missing),
                                       second=dict(margin=2, hits=second))
                self.compare(panel)

    def test_signs_in_both_directions(self):
        for n in range(1, 10):
            for w in range(n + 1):
                panel = example("Y" * w + "F" * (n - w), sign=True)
                panel["rivals"]["r"]["hits"] = [str(i) for i in range(w, n)]
                self.compare(panel)
        for pattern in ("YYYYY", "YYYYY?", "YYYYYY"):
            panel = example(pattern, sign=True)
            panel["rivals"]["not_yet"] = dict(margin=1, hits=None)
            self.compare(panel)

    def test_equal_rival_counts_different_overlap(self):
        panel = example("YYYYYYY?", sign=True)
        panel["rivals"] = dict(shared=dict(margin=6, hits=["1"]), outside=dict(margin=6, hits=["7"]))
        self.compare(panel)
        panel["jobs"]["7"] = job("")
        self.compare(panel)

    def test_ids_holds_and_terminal_actions(self):
        panel = example()
        panel["jobs"] = {"01": job(""), "1": job("FF"), "Case": job("?Y"), "case": job("F?")}
        panel["rivals"]["r"]["hits"] = ["01", "case"]
        self.compare(panel)


class ContractFaults(TestCase):
    def test_schema(self):
        bad = {
            (): [("schema", "owh-panel-2"), ("sign_test", 0), ("independent", False),
                 ("independent", 1), ("min_gain", True), ("min_gain", 0), ("min_gain", 4097),
                 ("jobs", {}), ("rivals", {}), ("extra", 1)],
            ("jobs", "0"): [("target", {}), ("protected", {}), ("target", {"p": 0}),
                            ("target", {"t": False}), ("protected", {"p": 1.0}),
                            ("actions", []), ("extra", 0)],
            ("jobs", "0", "actions"): [("0", v) for v in (None, "unknown", [], {"t": 1},
                                      {"t": 0, "p": 1, "q": 0}, {"t": 1, "p": True}, {"t": 2, "p": 1})],
            ("rivals", "r"): [("margin", n) for n in (0, -1, 4097, True, 1.0)]
                             + [("hits", x) for x in ("0", {}, ["1"], ["0", "0"], [0], [None], [[]])]
                             + [("extra", 1)],
        }
        for path, alterations in bad.items():
            for field, value in alterations:
                panel = example()
                node = panel
                for k in path:
                    node = node[k]
                node[field] = value
                with self.subTest(path=path, field=field, value=value), self.assertRaises(ValueError):
                    audit(panel)
        for path in ((), ("jobs", "0"), ("rivals", "r")):
            for key in (example() if not path else example()[path[0]][path[1]]):
                panel = example()
                del (panel if not path else panel[path[0]][path[1]])[key]
                with self.subTest(missing=key), self.assertRaises(ValueError):
                    audit(panel)

    def test_id_alphabet_and_limits(self):
        for key in ("", ".a", "-job", "bad id", "abc\n", "a" * 97, "é", "a\\b", "j@1"):
            for slot in ("jobs", "rivals", "actions"):
                panel = example()
                mapping = panel[slot] if slot in panel else panel["jobs"]["0"][slot]
                mapping[key] = mapping.pop(next(iter(mapping)))
                with self.subTest(slot=slot, key=key), self.assertRaises(ValueError):
                    audit(panel)
        panel = example("Y" * 512, sign=True)
        panel["jobs"]["0"]["actions"] = {str(i): "failed" for i in range(63)}
        panel["jobs"]["0"]["actions"]["_:/-." + "x" * 91] = {"t": 1, "p": 1}
        panel["rivals"] = {str(i): dict(hits=[], margin=1) for i in range(64)}
        self.assertEqual(audit(panel)["rivals"]["0"]["upper"]["p"], str(Fraction(1, 2**511)))
        for obj in (panel["jobs"], panel["rivals"], panel["jobs"]["0"]["actions"]):
            obj["overflow"] = obj["0"]
            with self.assertRaises(ValueError):
                audit(panel)
            del obj["overflow"]
        panel = example("?")
        panel["min_gain"] = panel["rivals"]["r"]["margin"] = 4096
        target = panel["jobs"]["0"]["target"] = {str(i): 0 for i in range(4095)}
        self.assertEqual(audit(panel)["upper"], 0)
        target["extra"] = 0
        with self.assertRaises(ValueError):
            audit(panel)

    def test_json_transport(self):
        for raw in (b'{"a":1,"a":2}', b'{"outer":{"x":1,"\\u0078":2}}', b'{}{}',
                    b'{"id":"\xff"}', b'{"x":NaN}', b'{"x":Infinity}', b'{"unclosed":'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                loads(raw)
        raw = json.dumps(example()).encode().ljust(8 * 1024 * 1024)
        self.assertEqual(loads(raw), example())
        with self.assertRaises(ValueError):
            loads(raw + b" ")
