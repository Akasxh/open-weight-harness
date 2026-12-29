"""Offline checks for the two-branch classifier study."""

from collections import Counter
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.numpy import load, save

from wsp_studio import study_repair as repair
from wsp_studio.record import canonical, tally
from wsp_studio.tensors import Weights


def attempt(value, feature=0, label=1):
    return {"op": "try", "edit": {"feature": feature, "class": label, "value": value}}


def commit(n):
    return dict(op="commit", trial=n)


class Context:
    def __init__(self, spec, actions=None):
        self.limits = repair.validate(spec)
        self.actions = None if actions is None else iter(actions)
        self.used = Counter()
        self.packets, self.events, self.artifacts = [], [], {}

    def charge(self, **deltas):
        for key, v in deltas.items():
            assert type(v) is int and v >= 0
            self.used[key] += v
            assert self.used[key] <= self.limits[key]

    def ask(self, packet, *, default):
        assert not self.events and not self.artifacts
        assert self.used["parent_rows"] == len(packet["rows"])
        assert not self.used["solver_runs"] and not self.used["one_shot_runs"]
        self.charge(turns=1)
        self.packets.append(json.loads(canonical(packet)))
        return default if self.actions is None else next(self.actions)

    def event(self, title, note, *, metrics=None, pairs=None):
        assert len(title) <= 120 and len(note) <= 300
        tally(pairs or [])
        self.events.append((title, note, metrics, pairs))

    def save(self, name, data):
        assert self.used["verify_rows"] and name not in self.artifacts
        self.artifacts[name] = data


def study(actions=None, spec=None):
    spec = repair.sample() if spec is None else spec
    original = deepcopy(spec)
    ctx = Context(spec, actions)
    result = repair.execute(spec, ctx)
    assert spec == original and result == json.loads(canonical(result))
    assert all(ctx.used[k] == n for k, n in result["effort"].items())
    return result, ctx


class RepairStudyTests(unittest.TestCase):
    def test_default_replays_and_reloads_a_single_changed_cell(self):
        result, ctx = study()
        again, replay = study(spec=json.loads(canonical(repair.sample())))
        self.assertEqual((result, ctx.artifacts, ctx.events), (again, replay.artifacts, replay.events))
        self.assertEqual(ctx.used, ctx.limits)
        self.assertEqual((result["verdict"], result["committed"]), ("supported", 2))
        self.assertEqual(set(ctx.artifacts), {"repair.safetensors"})
        original = Weights({"readout.weight": np.eye(3)})
        loaded = Weights(load(ctx.artifacts[result["artifact"]]))
        diff = original.diff(loaded)
        self.assertEqual(diff.changes()[0]["changed"], 1)
        self.assertEqual((diff.parent, diff.result), (result["parent"], result["candidate"]))
        self.assertEqual(loaded["readout.weight"][0, 1], result["trials"][1]["edit"]["value"])
        self.assertEqual((result["target_gain"], result["variant_gain"]), (1, 1))
        self.assertEqual(result["protected_losses"], 0)
        self.assertTrue(result["tested"] and result["success"])
        self.assertEqual(result["baseline"]["cost"]["logical_rows"], 26)
        self.assertEqual(result["baseline"]["cost"]["physical_rows"], 12)
        self.assertEqual(result["baseline"]["evaluation_rows"], 5)
        self.assertFalse(result["baseline"]["success"])
        self.assertEqual(result["baseline"]["target_gain"], 0)  # Argmax tie fails strict regrade.

    def test_variants_need_new_directions_including_rounded_decimal_scalings(self):
        for target, variant in (
            ([1, 0, 0], [2, 0, 0]),
            ([1, 0, 0], [0, 0, 0]),
            ([0, -3, 2], [0, -1.5, 1]),
            ([0.1, 0.2, -0.3], [0.3, 0.6, -0.9]),
            ([0.1, -0.2, 0.3], [0.1 * 3, -0.2 * 3, 0.3 * 3]),
            ([1e-9, -2e-9, 3e-9], [1, -2, 3]),
        ):
            spec = repair.sample()
            spec["rows"][0]["x"] = target
            spec["rows"][2]["x"] = variant
            for rows in (spec["rows"], spec["rows"][::-1]):
                with self.subTest(target=target, variant=variant), self.assertRaisesRegex(
                        ValueError, "distinct nonzero"):
                    repair.validate(dict(spec, rows=rows))
        for features in ([0, 0, 2], [4, -2, 0], [-2, 0, 2], [8, -1, 1]):
            spec = repair.sample()
            spec["rows"].append(dict(id="another", group="variant", x=features, y=1))
            with self.assertRaisesRegex(ValueError, "distinct nonzero"):
                repair.validate(spec)
        for features in ([-2, 0, 0], [2, 1e-9, 0], [0, -1, 0]):
            spec = repair.sample()
            spec["rows"][2]["x"] = features
            repair.validate(spec)

    def test_direct_edit_ties_the_demo_without_trial_feedback(self):
        result, ctx = study()
        direct = result["one_shot"]
        self.assertEqual(direct["edit"], result["trials"][1]["edit"])
        self.assertEqual(direct["pairs"], result["pairs"])
        self.assertTrue(direct["tested"] and direct["success"])
        self.assertEqual(direct["evaluation_rows"], 5)
        self.assertEqual((ctx.used["one_shot_runs"], ctx.used["one_shot_rows"]), (1, 5))
        self.assertEqual(ctx.used["trials"], 2)
        for actions in ([dict(op="abstain")], [attempt(2), commit(1)]):
            other, actor = study(actions)
            self.assertEqual(other["one_shot"], direct)
            self.assertFalse(actor.artifacts)

    def test_one_shot_has_no_outer_foresight_or_fallback(self):
        spec = repair.sample()
        spec["rows"][3]["x"] = [2, -0.6, 0]
        result, ctx = study([attempt(1.25), commit(1)], spec)
        self.assertTrue(result["success"])
        direct = result["one_shot"]
        self.assertEqual(direct["edit"], attempt(4 / 3)["edit"])
        self.assertEqual(direct["failed"], ["near"])
        self.assertEqual((ctx.used["trial_rows"], ctx.used["one_shot_rows"]), (2, 5))
        self.assertEqual(direct["protected_losses"], 1)

    def test_commit_either_visible_winner_and_only_check_that_choice(self):
        large, first = study([attempt(2), attempt(1.25), commit(1)])
        small, second = study([attempt(2), attempt(1.25), commit(2)])
        self.assertEqual(first.packets, second.packets)
        self.assertEqual(large["trials"][0]["pairs"], small["trials"][1]["pairs"])
        self.assertEqual((large["verdict"], large["failed"]), ("refuted", ["near"]))
        self.assertEqual(large["losses"], dict(near=1, unrelated=0, protected=0))
        self.assertEqual(large["protected_losses"], 1)
        self.assertEqual((first.used["commit_rows"], first.used["verify_rows"]), (5, 0))
        self.assertFalse(first.artifacts)
        self.assertEqual(small["verdict"], "supported")
        self.assertEqual(small["effects"][3]["max_score_drift"], 2.5)
        self.assertEqual([x["id"] for x in small["pairs"]], [r["id"] for r in repair.sample()["rows"]])

    def test_failed_tries_are_observable_and_do_not_accumulate(self):
        result, ctx = study([attempt(1.25), attempt(-1, 1, 0), commit(1)])
        self.assertEqual(result["verdict"], "supported")
        history = ctx.packets[-1]["history"]
        self.assertEqual(history, result["trials"])
        self.assertEqual(ctx.packets[-1]["actions"], [dict(op="abstain"), commit(1), commit(2)])
        self.assertEqual([t["trial"] for t in history], [1, 2])
        self.assertEqual([t["totals"]["target"]["after_correct"] for t in history], [1, 0])
        self.assertEqual(ctx.used["trial_rows"], 4)
        self.assertEqual(ctx.used["turns"], 3)

    def test_no_outer_information_or_aggregate_mode_side_channel(self):
        pairs, p = study()
        changed = repair.sample()
        changed["rows"][3].update(id="outer-secret", x=[2, -0.25, 0])
        changed["rows"].append(dict(id="extra", group="unrelated", x=[0, 0, 3], y=2))
        failed, c = study(spec=changed)
        self.assertEqual(c.packets, p.packets)
        self.assertEqual(failed["verdict"], "refuted")
        totals, t = study(spec=dict(repair.sample(), feedback="totals"))
        self.assertEqual(totals, dict(pairs, feedback="totals"))
        for paired, aggregate in zip(p.packets, t.packets, strict=True):
            self.assertEqual({r["id"] for r in aggregate["rows"]}, {"request", "keep"})
            paired["feedback"] = "totals"
            for item in paired["history"]:
                item.pop("pairs")
                self.assertEqual(item.keys(), {"trial", "edit", "totals"})
                self.assertEqual(item["totals"]["protected"].keys(),
                                 {"n", "before_correct", "after_correct"})
            self.assertEqual(paired, aggregate)

    def test_one_new_hit_cannot_cancel_a_lost_original_hit(self):
        spec = repair.sample()
        spec["rows"][3]["x"] = [2, -3, 0]
        spec["rows"].extend([dict(id="was-right", group="protected", x=[4, -2, 0], y=0),
                             dict(id="was-wrong", group="protected", x=[3, -2, 0], y=1)])
        for feedback in ("pairs", "totals"):
            result, ctx = study([attempt(2), commit(1)], dict(spec, feedback=feedback))
            self.assertEqual(result["failed"], ["protected"])
            self.assertEqual(result["groups"]["protected"]["fixed"], 1)
            self.assertEqual(result["groups"]["protected"]["lost"], 1)
            self.assertFalse(ctx.artifacts)
            observed = ctx.packets[1]["history"][0]
            self.assertEqual("pairs" in observed, feedback == "pairs")
            self.assertEqual(observed["totals"]["protected"], dict(n=3, before_correct=2, after_correct=2))

    def test_ties_lose_in_every_role_and_third_classes_count(self):
        for value, failed in ((1, "target"), (1.125, "variant"), (1.5, "near")):
            result, ctx = study([attempt(value), commit(1)])
            self.assertIn(failed, result["failed"])
            self.assertFalse(ctx.artifacts)
        spec = repair.sample()
        spec["weight"][0][2] = 1.3
        result, ctx = study([attempt(1.25), commit(1)], spec)
        self.assertIn("target", result["failed"])
        self.assertFalse(ctx.artifacts)

    def test_vacuous_controls_or_ceiling_do_not_pass(self):
        for index, label, group in ((1, 0, "protected"), (2, 0, "variant")):
            spec = repair.sample()
            spec["rows"][index]["y"] = label
            if index == 2:
                spec["rows"][index]["x"] = [-1, -2, -3]
            result, ctx = study([attempt(1.25), commit(1)], spec)
            self.assertEqual((result["verdict"], result["uninformative"]), ("inconclusive", [group]))
            self.assertFalse(ctx.artifacts)

    def test_abstentions_keep_costs_and_mark_parent_as_untested(self):
        for n in range(3):
            result, ctx = study([attempt(2)] * n + [dict(op="abstain")])
            self.assertEqual(result["verdict"], "abstained")
            self.assertFalse(result["tested"] or result["success"] or ctx.artifacts)
            self.assertIsNone(result["committed"])
            self.assertTrue(all(p["before"] == p["after"] for p in result["pairs"]))
            self.assertEqual((ctx.used["turns"], ctx.used["trial_rows"]), (n + 1, 2 * n))
            self.assertEqual(ctx.used["solver_runs"], 1)
            self.assertFalse(ctx.used["commit_rows"] or ctx.used["verify_rows"])

    def test_invalid_actions_consume_a_turn_and_never_release_a_repair(self):
        for actions in ([None], [commit(1)], [attempt(True)], [attempt(0)], [attempt(1, True)],
                        [attempt(1, 3)], [attempt(1, 0, -1)], [attempt(float("nan"))],
                        [attempt(10001)], [dict(op="abstain", edit=1)], [attempt(2), commit(True)],
                        [attempt(2), commit(2)], [attempt(2), attempt(1.25), attempt(1.3)],
                        [{"op": "try", "edit": [0, 1, 2]}], [dict(op="finish")]):
            spec = repair.sample()
            ctx = Context(spec, actions)
            with self.subTest(actions=actions), self.assertRaises(ValueError):
                repair.execute(spec, ctx)
            self.assertEqual(ctx.used["turns"], len(actions))
            self.assertFalse(ctx.artifacts or ctx.used["commit_rows"])

    def test_bad_inputs(self):
        spec = repair.sample()
        for bad in (None, dict(spec, extra=1), dict(spec, feedback="all"), dict(spec, rows=[]),
                    dict(spec, weight=[[1]]), dict(spec, weight=[[1, float("inf")]] * 3),
                    dict(spec, weight=[[1, 0, 0]] * 5)):
            with self.assertRaises(ValueError):
                repair.validate(bad)
        for update in (dict(x=[1, 0]), dict(x=[0, 0, 1]), dict(x=[1, False, 1]),
                       dict(x=[10**600, 1, 1]), dict(id="keep"), dict(id="bad\n"),
                       dict(group="near"), dict(y=True), dict(y=3), dict(extra=1)):
            bad = repair.sample()
            bad["rows"][0].update(update)
            with self.assertRaises(ValueError):
                repair.validate(bad)

    def test_maximum_work_reserves_each_system_even_when_the_solver_caches(self):
        spec = repair.sample()
        spec["weight"].append([0, 0, 0])
        for row in spec["rows"]:
            row["x"].append(0)
        for i in range(6):
            spec["rows"].append(dict(id=f"t{i}", group="target", x=[1, 0, 0, i+1], y=1))
        for i in range(128 - len(spec["rows"])):
            spec["rows"].append(dict(id=f"n{i}", group="near", x=[2, -1, 0, i+1], y=0))
        result, ctx = study([attempt(2), attempt(1.25), commit(2)], spec)
        self.assertEqual(ctx.used, ctx.limits)
        cost = result["baseline"]["cost"]
        self.assertEqual(cost["systems"], 13 * 128)
        self.assertGreater(cost["cache_hits"], 0)
        self.assertEqual(cost["logical_rows"], 8 * (1 + cost["feasible_systems"]))
        extra = dict(id="extra", group="near", x=[2, -1, 0, 129], y=0)
        with self.assertRaises(ValueError):
            repair.validate(dict(spec, rows=[*spec["rows"], extra]))
        spec["rows"][-1]["group"] = "protected"
        with self.assertRaises(ValueError):
            repair.validate(spec)

    def test_baseline_abstention_keeps_parent_and_does_not_get_edit_credit(self):
        spec = repair.sample()
        spec["rows"][0]["x"] = [0, 0, 0]
        result, ctx = study(spec=spec)
        self.assertEqual(result["verdict"], "abstained")
        self.assertEqual(result["baseline"]["status"], "abstained")
        self.assertFalse(result["baseline"]["tested"] or result["baseline"]["success"])
        self.assertEqual(result["pairs"], result["baseline"]["pairs"])
        self.assertEqual(ctx.used["baseline_rows"], 5)
        self.assertEqual(result["one_shot"]["status"], "abstained")
        self.assertIsNone(result["one_shot"]["edit"])
        self.assertEqual(result["one_shot"]["pairs"], result["pairs"])
        self.assertFalse(result["one_shot"]["tested"] or result["one_shot"]["success"])
        self.assertEqual(ctx.used["one_shot_rows"], 5)

    def test_reloaded_digest_must_match_before_save(self):
        spec = repair.sample()
        ctx = Context(spec)
        with patch.object(repair, "save", return_value=save({"readout.weight": np.zeros((3, 3))})):
            with self.assertRaisesRegex(ValueError, "differs"):
                repair.execute(spec, ctx)
        self.assertEqual(ctx.used["verify_rows"], 5)
        self.assertFalse(ctx.artifacts)
