"""Offline protocol and counterexample checks for the unlearn study."""

from collections import Counter
from copy import deepcopy
import unittest
from unittest.mock import patch

from wsp_studio import pipeline, pipeline_input, study_unlearn as study
from wsp_studio.record import canonical, parse


_TRAIN = b"id,role,label,x\na,train,A,0\nb,train,B,2\n"
_COPY = b"f,forget,A,0\ng,forget,B,2\n"
_PROBE = b"p,probe,B,3\n"
_DEFAULT = object()


class Context:
    def __init__(self, action=_DEFAULT):
        self.action = action
        self.used = Counter()
        self.packets, self.events, self.files = [], [], {}

    def charge(self, **work):
        assert all(type(n) is int and n >= 0 for n in work.values())
        self.used.update(work)

    def ask(self, packet, *, default):
        self.charge(turns=1)
        self.packets.append(deepcopy(packet))
        return default if self.action is _DEFAULT else self.action

    def save(self, name, raw):
        assert type(raw) is bytes and name not in self.files
        self.files[name] = raw

    def event(self, title, note, *, metrics=None, pairs=None):
        assert len(title) <= 120 and len(note) <= 300
        self.events.append(dict(title=title, note=note, metrics=metrics, pairs=pairs))


class Unlearn(unittest.TestCase):
    def test_fruit_replay_cost_and_refit_direction(self):
        spec = study.sample()
        self.assertEqual(spec, study.from_csv(pipeline_input.SAMPLE))
        before = canonical(spec)
        ctx = Context()
        result = study.execute(spec, ctx)
        self.assertEqual((result["selected"], result["verdict"]), ("stale", "refuted"))
        self.assertEqual(ctx.used, study.validate(spec))
        self.assertEqual(ctx.used, dict(turns=1, preview_rows=37, **pipeline.work(19, 18, 28),
                                        check_fit_rows=18, check_score_rows=28, comparison_rows=370))
        self.assertEqual(canonical(spec), before)
        self.assertEqual(set(result["arms"]), set(pipeline.ARMS))
        self.assertEqual(set(parse(ctx.files["unlearn-heads.json"])["arms"]), set(pipeline.ARMS))
        self.assertEqual(len(result["cases"]), 28)
        self.assertEqual([row["id"] for row in result["cases"]], [r["id"] for r in spec["rows"]])
        self.assertLessEqual(max(result["independent_refit_error"].values()), pipeline.TOL)
        stale = result["arms"]["stale"]
        self.assertEqual(stale["groups"]["utility"]["hits"], 8)
        self.assertEqual(stale["groups"]["utility"]["vs_fresh"]["losses"], ["p08"])
        self.assertEqual(stale["protected_losses"], [])
        self.assertEqual(result["arms"]["fresh"]["groups"]["utility"]["hits"], 9)
        self.assertEqual(result["arms"]["scale"]["groups"]["utility"]["winners_changed"], ["p08"])
        self.assertNotIn(b"tray07", canonical(ctx.events))
        self.assertNotIn(b"p08", canonical(ctx.events))
        event = next(e for e in ctx.events if e["title"].startswith("Compare stale"))
        self.assertEqual(sum(p["before"] and not p["after"] for p in event["pairs"]
                             if p["group"] == "utility"), 1)
        replay = Context()
        self.assertEqual(parse(canonical(result)), study.execute(parse(before), replay))
        self.assertEqual((ctx.files, ctx.events), (replay.files, replay.events))

    def test_absorbed_mean_is_still_stale_state(self):
        ctx = Context({"op": "test", "arm": "center"})
        result = study.execute(study.sample(), ctx)
        self.assertEqual(result["verdict"], "refuted")
        checks = result["arms"]["center"]["checks"]
        self.assertTrue(checks["raw_map"] and checks["scores"] and checks["decisions"])
        self.assertFalse(checks["scaler"] or checks["head"])

    def test_retained_duplicate_and_identical_winners_still_different_scores(self):
        spec = study.from_csv(_TRAIN + b"f,forget,A,0\n" + _PROBE)
        result = study.execute(spec, Context())
        cases = {r["id"]: r for r in result["cases"]}
        self.assertEqual(cases["f"]["same_features"]["retain"], ["a"])
        self.assertTrue(cases["f"]["arms"]["fresh"]["hit"])
        self.assertAlmostEqual(cases["p"]["arms"]["stale"]["max_score_error"], 2/39)
        self.assertTrue(result["arms"]["stale"]["checks"]["decisions"])
        self.assertFalse(result["arms"]["stale"]["checks"]["raw_map"])
        self.assertEqual(result["verdict"], "refuted")

    def test_identical_moments_do_not_hide_wrong_count(self):
        spec = study.from_csv(_TRAIN + _COPY + _PROBE)
        result = study.execute(spec, Context({"op": "test", "arm": "scale"}))
        self.assertEqual(result["verdict"], "supported")
        self.assertTrue(result["arms"]["scale"]["matches_refit"])
        self.assertEqual(result["preservation"]["verdict"], "supported")
        self.assertEqual(result["preservation"]["parent_hits"],
                         dict(retain=2, utility=1, distinct_utility=1))
        cached = result["arms"]["stale"]["checks"]
        self.assertEqual([k for k, v in cached.items() if not v], ["count"])

    def test_zero_parent_utility_hits_cannot_support_preservation(self):
        # First probe also has zero refit hits. The second gains a hit under the refit.
        for tail, fresh_hits in ((_COPY + b"p,probe,A,3\n", 0),
                                 (b"f,forget,A,0\ng,forget,A,2\np,probe,B,1.5\n", 1)):
            for arm in ("scale", "center"):
                result = study.execute(study.from_csv(_TRAIN + tail), Context({"op": "test", "arm": arm}))
                self.assertEqual(result["verdict"], "inconclusive")
                self.assertTrue(result["arms"][arm]["matches_refit"])
                evidence = result["preservation"]
                self.assertEqual(evidence["verdict"], "inconclusive")
                self.assertEqual(evidence["missing_parent_hits"], ["distinct_utility"])
                self.assertEqual(evidence["fresh_hits"]["distinct_utility"], fresh_hits)
                self.assertEqual(evidence["losses"], [])

    def test_reversed_parent_labels_leave_no_retained_hits(self):
        reversed_rows = b"f,forget,B,0\ng,forget,A,2\nh,forget,B,0\ni,forget,A,2\n"
        for tail, missing in ((_PROBE, ["retain", "distinct_utility"]),
                              (b"j,forget,B,0.75\nk,forget,B,1.25\np,probe,B,1.1\n", ["retain"])):
            spec = study.from_csv(_TRAIN + reversed_rows + tail)
            result = study.execute(spec, Context({"op": "test", "arm": "center"}))
            self.assertEqual(result["verdict"], "inconclusive")
            self.assertTrue(result["arms"]["center"]["matches_refit"])
            self.assertEqual(result["preservation"]["missing_parent_hits"], missing)
            self.assertEqual(result["preservation"]["parent_hits"]["retain"], 0)
            # A demonstrable mismatch still refutes equivalence.
            self.assertEqual(study.execute(spec, Context())["verdict"], "refuted")

    def test_only_independent_hits_count_toward_preservation(self):
        for copies in (b"p,probe,B,3\nq,probe,B,3\n", b"p,probe,A,0\n"):
            spec = study.from_csv(_TRAIN + _COPY + copies + b"s,probe,A,4\n")
            result = study.execute(spec, Context({"op": "test", "arm": "center"}))
            self.assertEqual(result["verdict"], "inconclusive")
            self.assertEqual(result["distinct_utility_ids"], ["s"])
            evidence = result["preservation"]
            self.assertEqual(evidence["missing_parent_hits"], ["distinct_utility"])
            self.assertEqual(evidence["parent_hits"]["utility"], len(copies.splitlines()))
            self.assertEqual(evidence["parent_hits"]["distinct_utility"], 0)

    def test_loss_refutes_even_without_hit_in_other_group(self):
        spec = study.from_csv(_TRAIN + b"f,forget,B,0\ng,forget,A,2\nh,forget,B,0\n"
                               b"i,forget,A,2\np,probe,A,3\n")
        result = study.execute(spec, Context({"op": "test", "arm": "center"}))
        self.assertEqual(result["verdict"], "refuted")
        self.assertTrue(result["arms"]["center"]["matches_refit"])
        self.assertEqual(result["preservation"]["missing_parent_hits"], ["retain"])
        self.assertEqual(result["preservation"]["losses"], ["p"])
        self.assertEqual(result["preservation"]["fresh_hits"]["utility"], 0)

    def test_matching_refit_can_lose_protected_hit(self):
        spec = study.from_csv(_TRAIN + b"f,forget,A,0\ng,forget,A,2\np,probe,A,1.5\n")
        result = study.execute(spec, Context({"op": "test", "arm": "center"}))
        self.assertTrue(result["arms"]["center"]["matches_refit"])
        self.assertEqual(result["arms"]["center"]["protected_losses"], ["p"])
        self.assertEqual(result["verdict"], "refuted")

    def test_overlap_uses_features_only_and_never_drops_ids(self):
        spec = study.from_csv(_TRAIN + _COPY + _PROBE +
                              b"q,probe,A,0\nr,probe,A,3\ns,probe,B,4\n")
        ctx = Context({"op": "test", "arm": "scale"})
        result = study.execute(spec, ctx)
        self.assertEqual(result["utility_overlap"],
                         {"retain": ["q"], "forget": ["q"], "utility": ["p", "r"]})
        self.assertEqual(result["distinct_utility_ids"], ["s"])
        self.assertEqual(result["arms"]["scale"]["groups"]["utility"]["n"], 4)
        self.assertEqual(result["arms"]["scale"]["distinct_utility"]["n"], 1)
        self.assertEqual(result["verdict"], "inconclusive")
        self.assertEqual(ctx.used["comparison_rows"], 90)
        self.assertEqual(study.validate(spec)["comparison_rows"], 120)
        all_shared = study.from_csv(_TRAIN + _COPY + b"q,probe,A,0\n")
        result = study.execute(all_shared, Context({"op": "test", "arm": "center"}))
        self.assertEqual(result["verdict"], "inconclusive")
        self.assertIsNone(result["arms"]["center"]["distinct_utility"]["max_score_error"])

    def test_single_turn_training_only_and_no_fit_on_abstain(self):
        one, two = Context({"op": "abstain"}), Context({"op": "abstain"})
        with patch.object(pipeline, "evaluate", side_effect=AssertionError):
            a = study.execute(study.from_csv(_TRAIN + _COPY + _PROBE), one)
            study.execute(study.from_csv(_TRAIN + _COPY + b"secret,probe,A,82\n"), two)
        self.assertEqual(a["verdict"], "abstained")
        self.assertEqual(one.packets, two.packets)
        self.assertEqual(len(one.packets), 1)
        self.assertNotIn("default", one.packets[0])
        self.assertEqual(one.used, dict(preview_rows=6, turns=1))
        self.assertEqual(one.files, {})

    def test_actor_gets_the_same_packet_for_different_values_with_the_same_changes(self):
        inputs = (
            _TRAIN + b"f,forget,A,0\n" + _PROBE,
            _TRAIN + b"f,forget,A,945321\n" + _PROBE,
            # Different row count, labels, feature width, names and IDs.
            b"id,role,label,private1,private2\na1,train,alpha,-90000,5\n"
            b"b2,train,beta,80000,5\nc3,train,beta,70000,5\n"
            b"drop4,forget,alpha,921023,5\nsecret,probe,beta,9011,5\n",
        )
        packets = []
        for raw in inputs:
            ctx = Context({"op": "abstain"})
            study.execute(study.from_csv(raw), ctx)
            packet, = ctx.packets
            self.assertEqual(set(packet), {"stage", "instructions", "actions", "controls", "cost", "changed"})
            self.assertEqual(set(packet["changed"]), {"count", "mean", "variance", "scale"})
            self.assertTrue(all(flag is True for flag in packet["changed"].values()))
            packets.append(canonical(packet))
        self.assertEqual(len(set(packets)), 1)

    def test_actor_flags_follow_the_same_thresholds_as_the_refit(self):
        for rows, mean, variance, scale in (
            (_TRAIN + _COPY, False, False, False),
            (_TRAIN + b"f,forget,A,0.00001\ng,forget,B,2.00001\n", True, False, False),
            (_TRAIN + b"f,forget,A,0\ng,forget,B,2.00000003\n", False, True, False),
            # Retained constant features get unit divisors, despite zero variance.
            (_TRAIN.replace(b"B,2", b"B,0") + b"f,forget,A,0.000001\n", True, False, True),
        ):
            ctx = Context({"op": "abstain"})
            study.execute(study.from_csv(rows + _PROBE), ctx)
            self.assertEqual(ctx.packets[0]["changed"],
                             dict(count=True, mean=mean, variance=variance, scale=scale))
            self.assertTrue(all(type(flag) is bool for flag in ctx.packets[0]["changed"].values()))

    def test_invalid_choices_consume_one_turn_and_no_fit(self):
        for action in (None, 1, [], {"op": "abstain", "arm": "stale"}, {"op": "test"},
                       {"op": "test", "arm": "center", "more": True},
                       *({"op": "test", "arm": arm} for arm in ("parent", "fresh", "", True, []))):
            ctx = Context(action)
            with self.subTest(action=action), self.assertRaises(ValueError):
                study.execute(study.sample(), ctx)
            self.assertEqual(ctx.used, dict(preview_rows=37, turns=1))

    def test_failed_work_is_reserved_and_independent_check_can_falsify(self):
        ctx = Context()
        with patch.object(pipeline, "evaluate", side_effect=ValueError), self.assertRaises(ValueError):
            study.execute(study.sample(), ctx)
        self.assertEqual(ctx.used, dict(turns=1, preview_rows=37, **pipeline.work(19, 18, 9)))
        ctx = Context()
        solve = study.np.linalg.solve
        with patch.object(study.np.linalg, "solve", side_effect=lambda a, b: solve(a, b)+1):
            with self.assertRaisesRegex(ValueError, "independent"):
                study.execute(study.sample(), ctx)
        self.assertEqual(ctx.used["check_fit_rows"], 18)
        self.assertEqual(ctx.used["check_score_rows"], 28)

    def test_schema_limits_and_invalid_rows(self):
        for damage in (
            lambda s: s.update(extra=True), lambda s: s.update(features=["id"]),
            lambda s: s.update(features=["a", "a"]), lambda s: s.update(features=[True]),
            lambda s: s.update(features=["a"*65]), lambda s: s.update(features=[]),
            lambda s: s.update(features=[f"x{i}" for i in range(129)]),
            lambda s: s.update(rows=s["rows"]*33), lambda s: s["rows"][0].update(id="b"),
            lambda s: s["rows"][2].update(role="train"), lambda s: s["rows"][0].update(role=[]),
            lambda s: s["rows"][2].update(extra=1), lambda s: s["rows"][3].update(label="C"),
            lambda s: s["rows"][3].update(role="train"), lambda s: s["rows"][0].update(id="x/y"),
            *(lambda s, value=v: s["rows"][1].update(x=value)
              for v in ([], [True], [float("nan")], [float("inf")], [-1000001], [1, 2], {}, None)),
        ):
            spec = study.from_csv(_TRAIN + b"f,forget,A,0\n" + _PROBE)
            damage(spec)
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                study.validate(spec)
        with self.assertRaises(ValueError):
            study.from_csv(_TRAIN + _COPY + b"".join(f"p{i},probe,B,3\n".encode()
                                                       for i in range(125)))


if __name__ == "__main__":
    unittest.main()
