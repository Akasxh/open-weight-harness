"""Independent direct-logit checks for token_audit. Synthetic inputs only."""

import json
import tempfile
import unittest
from copy import deepcopy
from decimal import Decimal
from itertools import permutations, product
from pathlib import Path

import numpy as np

from wsp_studio import token_audit as t


def snapshot(rows):
    return {"format": 1, "vocabulary": "v1", "rows": rows}


def row(x, name="a", role="target", new=1, old=0):
    return t.reduce_logits(x, case_id=name, role=role, new_id=new, old_id=old)


def direct(x, new, old):
    """Read every original score, without reconstructing the winner from a summary."""
    x = np.asarray(x, dtype=np.float64)
    other = np.flatnonzero(~np.isin(np.arange(len(x)), [new, old]))
    peak = x[other].max()
    return {
        "new_logit": float(x[new]), "old_logit": float(x[old]),
        "other_id": int(other[x[other].argmax()]), "other_logit": float(peak),
        "other_count": int(np.count_nonzero(x[other] == peak)),
        "winner": int(x.argmax()), "tie": bool(np.count_nonzero(x == x.max()) > 1),
        "pair_gap": float(x[new] - x[old]),
        "top_gap": float(x[new] - np.delete(x, new).max()),
    }


def expected_counts(a, b, new, old, role):
    def indicators(x):
        return (x[:, new] > x[:, old],
                x[:, new] > np.delete(x, new, axis=1).max(axis=1),
                x.argmax(axis=1) == new)

    p, q, g = indicators(a)
    r, s, h = indicators(b)
    supported = a[:, old] > a[:, new]
    target = role == "target"
    return {
        "target": len(a) if target else 0,
        "protect": 0 if target else len(a),
        "pair_gains": int((~p & r).sum()) if target else 0,
        "pair_losses": int((p & ~r).sum()) if target else 0,
        "top_gains": int((~q & s).sum()) if target else 0,
        "top_losses": int((q & ~s).sum()) if target else 0,
        "pair_gains_without_top": int((~p & r & ~s).sum()) if target else 0,
        "greedy_gains": int((~g & h).sum()) if target else 0,
        "greedy_losses": int((g & ~h).sum()) if target else 0,
        "old_supported": 0 if target else int(supported.sum()),
        "old_losses": 0 if target else int((supported & (b[:, old] <= b[:, new])).sum()),
        "winner_changes": 0 if target else int((a.argmax(axis=1) != b.argmax(axis=1)).sum()),
    }


class TestTokenAudit(unittest.TestCase):
    def test_every_four_token_vector_and_ordered_pair(self):
        cases = [(x, new, old) for x in np.array(list(product((-1., 0., 1.), repeat=4)))
                 for new, old in permutations(range(4), 2)]
        rows = [row(x, str(i), new=n, old=o) for i, (x, n, o) in enumerate(cases)]
        report = t.compare(snapshot(rows), snapshot(rows[::-1]))
        self.assertEqual(len(report["rows"]), 972)
        self.assertIs(report["release_authorized"], False)
        self.assertEqual((report["format"], report["vocabulary"], report["width"]), (1, "v1", 4))
        for i, ((x, n, o), actual) in enumerate(zip(cases, report["rows"], strict=True)):
            expected = direct(x, n, o)
            self.assertEqual(actual, {"id": str(i), "role": "target", "new_id": n,
                                      "old_id": o, "before": expected, "after": expected})
            self.assertIs(actual["before"]["tie"], expected["tie"])
        json.dumps(report, allow_nan=False)

    def test_each_three_token_transition_counts(self):
        # Separate each starting vector and role so gains cannot cancel losses.
        b = np.array(list(product((-1., 0., 1.), repeat=3)))
        for new, old in ((0, 2), (2, 0)):
            for role in ("target", "protect"):
                after = [row(x, str(i), role, new, old) for i, x in enumerate(b)]
                for start in b:
                    a = np.broadcast_to(start, b.shape)
                    base = row(start, "a", role, new, old)
                    before = [dict(base, id=str(i)) for i in range(len(b))]
                    counts = t.compare(snapshot(before), snapshot(after[::-1]))["counts"]
                    self.assertEqual(counts, expected_counts(a, b, new, old, role))

    def test_hidden_flips_and_same_winner_ties(self):
        a = np.array([[0., 1, 4, 3, 4], [1, 0, 3, 0, 0], [3, 1, 5, 0, 0], [2, 2, 0, 0, 0]])
        b = np.array([[0., 1, 3, 4, 4], [1, 1, 3, 0, 0], [3, 4, 5, 0, 0], [3, 2, 0, 0, 0]])
        def mixed(x):
            return snapshot([row(x[0], "a", "protect"), row(x[1], "b", "protect"),
                             row(x[2], "c"), row(x[3], "d", new=0, old=1)])
        report = t.compare(mixed(a), mixed(b))
        self.assertEqual(report["counts"], {
            "target": 2, "protect": 2, "pair_gains": 2, "pair_losses": 0,
            "top_gains": 1, "top_losses": 0, "pair_gains_without_top": 1,
            "greedy_gains": 0, "greedy_losses": 0, "old_supported": 1,
            "old_losses": 1, "winner_changes": 1,
        })
        self.assertEqual(report["rows"][0]["before"]["other_count"], 2)
        self.assertEqual(report["rows"][0]["after"]["winner"], 3)
        self.assertIs(report["rows"][3]["before"]["tie"], True)
        self.assertIs(report["rows"][3]["after"]["tie"], False)

    def test_precision_readonly_and_noncontiguous(self):
        for dtype in (np.float16, np.float32, np.float64):
            up = np.nextafter(dtype(1), dtype(2))
            x = np.array([1., 0, up, 0, -1., 0, -1.], dtype=dtype)[::2]
            x.flags.writeable = False
            for values in (x, np.array([-65504., 65504., 0], dtype=dtype)):
                s = snapshot([row(values)])
                self.assertEqual(t.compare(s, s)["rows"][0]["before"], direct(values, 1, 0))

    def test_malformed_logits_and_identifiers(self):
        for bad in (np.ones(2), np.zeros((1, 4)), [1., 2., 3.], np.ma.array([1., 2., 3.]),
                    np.ones(3, dtype=int), np.ones(3, dtype=bool), np.ones(3, dtype=complex),
                    np.array([0., 1., np.nan]), np.array([0., np.inf, 1.]),
                    np.array([1., 0., -1e21]), np.broadcast_to(0., (2_000_001,))):
            with self.assertRaises(ValueError):
                row(bad)
        for kwargs in ({"name": ""}, {"name": "../b"}, {"name": "x" * 97},
                       {"role": "ignore"}, {"new": True}, {"old": 1},
                       {"new": -1}, {"new": 3}, {"old": 0.}):
            with self.assertRaises(ValueError):
                row(np.ones(3), **kwargs)

    def test_snapshot_invariants_and_exact_joins(self):
        a = row(np.array([1., 0., 0., 2., 2.]))
        b = dict(a, id="b")
        s = snapshot([a, b])
        for bad in (dict(s, vocabulary="v2"), dict(s, format=True), dict(s, extra=False),
                    snapshot([]), snapshot([a]), snapshot([a, a]), snapshot([b, dict(a, id="c")]),
                    snapshot([b, dict(a, role="protect")]), snapshot([b, dict(a, new_id=2)]),
                    snapshot([b, dict(a, old_id=2)]), snapshot([b, dict(a, width=6)]),
                    snapshot([dict(a, width=6), dict(b, width=6)])):
            with self.assertRaises(ValueError):
                t.compare(s, bad)
        oversized = snapshot([dict(a, id=str(i)) for i in range(4097)])
        with self.assertRaises(ValueError):
            t.compare(oversized, oversized)
        for patch in ({"other_count": 3}, {"other_count": 0}, {"other_count": True},
                      {"other_id": 1, "new_id": 2, "old_id": 4, "other_count": 3},
                      {"other_id": 1}, {"other_id": 5}, {"new_id": 0}, {"old_id": False},
                      {"new_logit": 2**53 + 1}, {"old_logit": True}, {"other_logit": np.nan},
                      {"old_logit": "0"}, {"width": 2_000_001}, {"width": 2}):
            malformed = snapshot([dict(a, **patch)])
            with self.assertRaises(ValueError):
                t.compare(malformed, malformed)

    def test_file_roundtrip_precision_and_duplicate_keys(self):
        s = snapshot([row(np.array([0., .1, 2.]))])
        saved = deepcopy(s)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.json"
            t.write(path, s)
            self.assertEqual(s, saved)
            with self.assertRaises(FileExistsError):
                t.write(path, s)
            self.assertEqual(t.load(path), saved)
            original = json.dumps(s)
            invalid = Path(directory) / "bad.json"
            for corrupt in (original.replace('{"format":', '{"format":1,"format":'),
                            original.replace('"id":', '"id":"a","id":'),
                            original.replace("0.1", "0.10000000000000001"),
                            original.replace("0.1", "NaN"), original.replace("0.1", "1e309")):
                self.assertNotEqual(original, corrupt)
                invalid.write_text(corrupt, encoding="utf-8")
                with self.assertRaises(ValueError):
                    t.load(invalid)
            for number in ("0.1000", "1e-1", str(Decimal.from_float(.1))):
                invalid.write_text(original.replace("0.1", number), encoding="utf-8")
                self.assertEqual(t.load(invalid), saved)
            link = Path(directory) / "link.json"
            link.symlink_to(path)
            with self.assertRaises(OSError):
                t.load(link)
            with self.assertRaises(FileExistsError):
                t.write(link, s)


if __name__ == "__main__":
    unittest.main()
