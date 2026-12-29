"""Synthetic pipeline checks. No datasets, models, or run directories."""

from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from wsp_studio import pipeline as p


def _fixture(train, test):
    """Deliberately store rows in a different order from both ID lists."""
    rows, split = [], {}
    for kind, cases in (("train", train), ("test", test)):
        split[kind] = []
        for index, (x, label) in enumerate(cases):
            key = f"private-{kind}-{index}"
            rows.append(dict(id=key, x=x, label=label))
            split[kind].append(key)
    return dict(id="toy", rows=rows[::-1], **split)


def _binary(probes=None):
    return _fixture([([-1], -1), ([0], -1), ([1], 1), ([5], 1)],
                    probes or [([.75], 1), ([1], -1), ([-2], -1)])


def _moments(x):
    """Population moments computed column by column, independently of the scaler."""
    mean = np.array([math.fsum(col) / len(x) for col in x.T])
    var = np.array([math.fsum((v - m) ** 2 for v in col) / len(x)
                    for col, m in zip(x.T, mean, strict=True)])
    return mean, var, np.array([math.sqrt(v) if v else 1. for v in var])


def _reference(data, ids, classes, scale):
    """Solve the unit ridge equations in *raw* coordinates, with a free intercept."""
    rows = {row["id"]: row for row in data["rows"]}
    x = np.array([rows[i]["x"] for i in ids], dtype=float)
    indices = [classes.index(rows[i]["label"]) for i in ids]
    y = 2 * np.eye(len(classes))[indices] - 1
    xc, yc = x - x.mean(0), y - y.mean(0)
    system, rhs = xc.T @ xc + np.diag(scale ** 2), xc.T @ yc
    slope = np.linalg.solve(system, rhs)
    return slope, y.mean(0) - x.mean(0) @ slope, system, rhs


class Pipeline(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "heads.json"

    def fit(self, data, drop=(), *, path=None, trace=None):
        features = [f"column{i}" for i in range(len(data["rows"][0]["x"]))]
        request = dict(id="delete", remove=[data["train"][i] for i in drop])
        return p.evaluate(data, request, features, path or self.path, trace=trace)

    def test_id_complement_duplicate_rows_order_and_no_mutation(self):
        data = _fixture([([1], 1), ([-1], -1), ([1], 1), ([-1], -1), ([2], 1)],
                        [([1], 1), ([-2], -1)])
        data["train"].reverse()
        before = deepcopy(data)
        first = self.fit(data, [0, 2])
        again = self.fit(data, [2, 0], path=self.path.with_name("again"))
        self.assertEqual(first, again)
        self.assertEqual(data, before)
        self.assertEqual(first["retained"], [data["train"][i] for i in (1, 3, 4)])
        self.assertEqual([r["id"] for r in first["case"]["probes"]], data["test"])
        self.assertEqual(first["case"]["removed"], 2)

    def test_equal_heads_do_not_identify_which_duplicate_was_removed(self):
        data = _fixture([([1], 1), ([1], 1), ([-1], -1), ([-3], -1)], [([1], 1)])
        first = self.fit(data, [0])
        second = self.fit(data, [1], path=self.path.with_name("other"))
        self.assertEqual(first["artifact"], second["artifact"])
        self.assertEqual(first["retained"], data["train"][1:])
        self.assertEqual(second["retained"], data["train"][:1] + data["train"][2:])

    def test_invalid_assignments_fail_before_export(self):
        data = _binary()
        a, b, c, d = data["train"]
        for remove in ([a, a], [c, d], [data["test"][0]], ["absent"], [a, b, c, d], [None]):
            with self.subTest(remove=remove), self.assertRaises(ValueError):
                p.retained(data, {"remove": remove})
        for mutate in (lambda x: x["test"].append(a),
                       lambda x: x["train"].append(d),
                       lambda x: x["rows"].append(x["rows"][0]),
                       lambda x: x["rows"].pop(),
                       lambda x: x["rows"][0].update(label=19)):
            candidate = deepcopy(data)
            mutate(candidate)
            with self.assertRaises(ValueError):
                self.fit(candidate)
        self.assertFalse(self.path.exists())

    def test_train_and_test_and_removals_must_be_id_lists(self):
        data = _binary()
        for row, key in zip(reversed(data["rows"]), "ABCDEXY", strict=True):
            row["id"] = key
        data.update(train=list("ABCD"), test=list("EXY"))
        self.assertEqual(p.retained(data, dict(remove=["A", "C"]))[0], ["B", "D"])
        for override, remove in (({}, "AC"), (dict(train="ABCD"), []), (dict(test="EXY"), [])):
            with self.assertRaises(ValueError):
                p.retained(data | override, dict(remove=remove))

    def test_binary_and_multiclass_raw_equations_and_reloaded_heads(self):
        for k, width in ((2, 1), (3, 6), (5, 24), (16, 4)):
            with self.subTest(classes=k, width=width):
                rng = np.random.default_rng(2026 + k)
                classes = sorted([f"class-{i}" for i in range(k)])
                labels = classes[::-1]
                train = [(rng.normal(size=width).tolist() + [3.], labels[i % k]) for i in range(3 * k)]
                test = [(rng.normal(size=width).tolist() + [3.], labels[i % k]) for i in range(7)]
                data = _fixture(train, test)
                path = self.path.with_name(f"heads{k}")
                result = self.fit(data, [1, 2], path=path)
                keep = data["train"][:1] + data["train"][3:]
                self.assertEqual(result["retained"], keep)
                raw = path.read_bytes()
                self.assertEqual(result["artifact"], sha256(raw).hexdigest())
                artifact = json.loads(raw)
                self.assertEqual(artifact["classes"], classes)
                self.assertEqual(artifact["features"], result["case"]["features"])
                self.assertEqual(set(artifact["arms"]), {"parent", "fresh", "stale", "center", "scale"})
                x = np.array([item[0] for item in train])
                probes = np.array([item[0] for item in test])
                old, new = _moments(x), _moments(np.delete(x, [1, 2], axis=0))
                variants = result["case"]["variants"]
                parent = _reference(data, data["train"], classes, old[2])
                stale = _reference(data, keep, classes, old[2])
                fresh = _reference(data, keep, classes, new[2])
                reference = dict(parent=parent, stale=stale, scale=stale, fresh=fresh, center=fresh)
                for name, head in artifact["arms"].items():
                    mean = (old if name in ("parent", "stale", "center") else new)[0]
                    _, var, scale = old if name in ("parent", "stale", "scale") else new
                    slope, intercept, _, _ = reference[name]
                    self.assertEqual(head["count"], len(train) if name in ("parent", "stale") else len(keep))
                    for key, expected in (("mean", mean), ("variance", var), ("scale", scale),
                                          ("weight", slope * scale[:, None]), ("bias", intercept + mean @ slope)):
                        np.testing.assert_allclose(head[key], expected, atol=1e-10, rtol=0)
                    for key, expected in (("slope", slope), ("intercept", intercept),
                                          ("scores", probes @ slope + intercept)):
                        np.testing.assert_allclose(variants[name][key], expected, atol=1e-10, rtol=0)
                    np.testing.assert_allclose(np.sum(variants[name]["scores"], axis=1), 2 - k, atol=1e-10, rtol=0)
                _, _, system, rhs = fresh
                residual = system @ variants["stale"]["slope"] - rhs
                self.assertAlmostEqual(result["diagnostic"]["residual_max"], np.max(abs(residual)), places=10)
                self.assertLessEqual(result["diagnostic"]["scaled_residual_check_error"], p.TOL)

    def test_count_statistics_and_zero_slope_are_separate(self):
        kept = [([-1, 0], -1), ([1, 0], 1)] * 2
        for extra in (0, 6):
            data = _fixture(kept + [([-1, extra], -1), ([1, extra], 1)],
                            [([1, 7], 1), ([-2, -10], -1)])
            result = self.fit(data, [4, 5], path=self.path.with_name(f"zero{extra}"))
            delta = p.compare(result["case"], "stale")
            self.assertTrue(delta["count_changed"])
            self.assertEqual(delta["state_changed"], extra != 0)
            self.assertFalse(delta["map_changed"])
            self.assertFalse(delta["test_scores_changed"])
            self.assertLess(result["diagnostic"]["residual_max"], p.TOL)
            self.assertFalse(delta["winners_changed"])

    def test_winner_agreement_can_hide_a_changed_map(self):
        data = _fixture([([-2], -1), ([-1], -1), ([1], 1), ([2], 1), ([6], 1)],
                        [([-5], -1), ([-.5], -1), ([.5], 1), ([5], 1)])
        case = self.fit(data, [4])["case"]
        variants = case["variants"]
        self.assertAlmostEqual(variants["fresh"]["slope"][0][1], 6 / (10 + 2.5))
        self.assertAlmostEqual(variants["stale"]["slope"][0][1], 6 / (10 + 7.76))
        changed = p.compare(case, "stale")
        self.assertTrue(changed["state_changed"] and changed["map_changed"] and changed["test_scores_changed"])
        self.assertTrue(changed["contrasts_changed"])
        self.assertFalse(changed["winners_changed"])
        for name, reference in (("center", "fresh"), ("scale", "stale")):
            delta = p.compare(case, name, reference)
            self.assertTrue(delta["state_changed"])
            self.assertFalse(delta["map_changed"] or delta["test_scores_changed"])

    def test_equal_scores_on_a_probe_can_hide_a_changed_map(self):
        case = self.fit(_binary([([0], -1)]), [3])["case"]
        delta = p.compare(case, "stale")
        self.assertTrue(delta["map_changed"])
        self.assertFalse(delta["test_scores_changed"])
        self.assertFalse(delta["winners_changed"])

    def test_equal_accuracy_can_hide_paired_gains_and_losses(self):
        data = _binary()
        case = self.fit(data, [3])["case"]
        delta = p.compare(case, "stale")
        self.assertEqual(case["classes"], [-1, 1])
        self.assertEqual(delta["winners_changed"], data["test"][:2])
        self.assertEqual(delta["hits"], delta["reference_hits"])
        self.assertEqual(delta["losses"], data["test"][:1])
        self.assertEqual(delta["gains"], data["test"][1:2])
        reverse = p.compare(case, "fresh", "stale")
        self.assertEqual(reverse["losses"], delta["gains"])
        self.assertEqual(reverse["gains"], delta["losses"])

    @staticmethod
    def _scores(a, b, truth):
        def arm(scores):
            return dict(count=3, mean=[0.], scale=[1.], variance=[1.], slope=[[0.] * 3],
                        intercept=[0.] * 3, scores=scores)
        return dict(removed=1, probes=[dict(id=f"x{i}", label=y) for i, y in enumerate(truth)],
                    variants=dict(stale=arm(a), fresh=arm(b)))

    def test_strict_hits_wrong_to_wrong_near_ties_and_first_argmax(self):
        eps = p.TOL / 4
        case = self._scores([[1., 1. - eps, 0.], [1., 1., 0.], [0., 0., 1.]],
                            [[1. - eps, 1., 0.], [1., 0., 0.], [0., 0., 1.]], [2, 0, 2])
        delta = p.compare(case, "stale")
        self.assertEqual(delta["winners_changed"], ["x0"])
        self.assertEqual(delta["ties"], ["x1"])
        self.assertEqual(delta["reference_ties"], [])
        self.assertEqual(delta["losses"], ["x1"])
        self.assertEqual(delta["gains"], [])
        self.assertEqual(delta["near_boundary"], ["x0", "x1"])
        self.assertEqual((delta["hits"], delta["reference_hits"]), (1, 2))

    def test_all_class_contrasts_and_common_offset(self):
        e = .75 * p.TOL
        delta = p.compare(self._scores([[0., e, -e]], [[0., 0., 0.]], [0]), "stale")
        self.assertFalse(delta["test_scores_changed"])
        self.assertTrue(delta["contrasts_changed"])
        shifted = p.compare(self._scores([[2., 1., 1.]], [[1., 0., 0.]], [0]), "stale")
        self.assertTrue(shifted["test_scores_changed"])
        self.assertFalse(shifted["contrasts_changed"])

    def test_controls_reject_a_hidden_tie_change(self):
        for name in ("center", "scale", "parent"):
            case = self._scores([[1., 1., 0.]], [[1., 1., 0.]], [2])
            case["removed"] = 0 if name == "parent" else 1
            variants = case["variants"]
            for key in ("center", "scale", "parent"):
                variants[key] = deepcopy(variants["fresh"])
            variants[name]["scores"][0][1] -= .25 * p.TOL
            diff = p.compare(case, name)
            self.assertFalse(diff["gains"] or diff["losses"] or diff["winners_changed"])
            self.assertNotEqual(diff["ties"], diff["reference_ties"])
            with self.assertRaisesRegex(ValueError, "Control|No-op"):
                p._verify_controls(case, None, None, {})

    def test_empty_removal_and_noop_sample_count_guard(self):
        case = self.fit(_binary())["case"]
        for name in set(p.ARMS) - {"fresh"}:
            self.assertEqual(case["variants"][name], case["variants"]["fresh"])
        case["variants"]["stale"]["count"] += 1
        with self.assertRaisesRegex(ValueError, "No-op"):
            p._verify_controls(case, None, None, {})

    def test_serialization_reload_no_overwrite_and_final_symlink(self):
        result = self.fit(_binary(), [3])
        before = self.path.read_bytes()
        self.assertEqual(result["artifact"], sha256(before).hexdigest())
        self.assertEqual(self.path.stat().st_mode & 0o077, 0)
        with self.assertRaises(FileExistsError):
            self.fit(_binary())
        alias = self.path.with_name("link")
        alias.symlink_to(self.path)
        with self.assertRaises(OSError):
            p.write(alias, b"replacement")
        with self.assertRaises(OSError):
            p.read(alias)
        with self.assertRaises(ValueError):
            p.read(self.path, len(before) - 1)
        self.assertEqual(self.path.read_bytes(), before)

    def test_late_failure_keeps_head_and_full_reservation(self):
        trace = _Trace()
        with patch.object(p, "read", return_value=b"{}"), patch.object(p, "score") as score:
            with self.assertRaisesRegex(ValueError, "Reload"):
                self.fit(_binary(), [3], trace=trace)
            score.assert_not_called()
        self.assertTrue(self.path.is_file())
        self.assertNotIn("verify", [a for a, _ in trace.events])
        self.assertEqual(trace.total(), _BILL)

    def test_final_control_failure_does_not_erase_charges(self):
        trace = _Trace()
        with patch.object(p, "_verify_controls", side_effect=ValueError("synthetic control failure")):
            with self.assertRaisesRegex(ValueError, "synthetic control"):
                self.fit(_binary(), [3], trace=trace)
        self.assertEqual(trace.total(), _BILL)
        self.assertNotIn("verify", [a for a, _ in trace.events])

    def test_trace_reserves_once_and_uses_only_display_ordinals(self):
        trace = _Trace()
        result = self.fit(_binary(), [3], trace=trace)
        self.assertEqual(result["work"], _BILL)
        self.assertEqual(trace.total(), _BILL)
        self.assertEqual(trace.events[0][0], "partition")
        self.assertEqual(trace.events[0][1]["cost"], _BILL)
        self.assertEqual(trace.events[-1][1]["tags"]["artifact"], result["artifact"])
        pairs = [record["pairs"] for action, record in trace.events if action == "compare"]
        self.assertEqual(len(pairs), 5)
        for name, rows in zip(p.ARMS, pairs, strict=True):
            comparison = p.compare(result["case"], name)
            self.assertEqual([r["id"] for r in rows], ["p0001", "p0002", "p0003"])
            self.assertEqual(sum(r["before"] for r in rows), comparison["reference_hits"])
            self.assertEqual(sum(r["after"] for r in rows), comparison["hits"])
        self.assertNotIn("private-", json.dumps(trace.events))

    def test_bad_inputs_and_tiny_nonconstant_scale_fail_closed(self):
        for value in (float("nan"), float("inf"), 1_000_001):
            data = _binary()
            data["rows"][0]["x"][0] = value
            with self.assertRaises(ValueError):
                self.fit(data)
        data = _binary()
        for row in data["rows"]:
            row["x"][0] *= 1e-13
        trace = _Trace()
        with self.assertRaisesRegex(ValueError, "small feature"):
            self.fit(data, [3], trace=trace)
        self.assertEqual(trace.total(), _BILL)
        self.assertFalse(self.path.exists())


# Four training rows, three retained, three probes. All five variants are charged.
_BILL = dict(scaler_fit_rows=7, train_transform_rows=16, head_fit_rows=16,
             test_transform_rows=15, scored_rows=15, raw_replay_rows=15, residual_rows=3)


class _Trace:
    def __init__(self):
        self.events = []

    def emit(self, action, title, note, **values):
        self.events.append((action, dict(values, title=title, note=note)))

    def total(self):
        total = Counter()
        for _, record in self.events:
            total.update(record.get("cost", {}))
        return dict(total)


if __name__ == "__main__":
    unittest.main()
