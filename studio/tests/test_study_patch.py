"""Offline numerical and protocol checks for the paired patch recipe."""
from collections import Counter
from copy import deepcopy
import math
import unittest
from unittest.mock import patch

from wsp_studio import study_patch as study
from wsp_studio.record import canonical, parse


_DEFAULT = object()


class Context:
    def __init__(self, reply=_DEFAULT):
        self.reply = reply
        self.spent = Counter()
        self.packets = []
        self.events = []
        self.default = None

    def charge(self, **deltas):
        if not all(type(n) is int and n >= 0 for n in deltas.values()):
            raise AssertionError("bad cost")
        self.spent.update(deltas)

    def ask(self, packet, *, default):
        self.charge(turns=1)
        self.packets.append(canonical(packet))
        self.default = default
        return default if self.reply is _DEFAULT else self.reply

    def event(self, title, note, *, metrics=None, pairs=None):
        if len(title) > 120 or len(note) > 300 or len(metrics or {}) > 20:
            raise AssertionError("oversized event")
        self.events.append((title, note, metrics, pairs))


def _nominate(site):
    return Context({"op": "nominate", "site": site})


def _fixture(weight, bias, hidden=None):
    spec = study.sample()
    spec["suffix"] = dict(kind="linear", output=dict(weight=weight, bias=bias))
    if hidden is not None:
        spec["suffix"].update(kind="relu", hidden=dict(weight=hidden, bias=[0] * len(hidden)))
    spec["cases"] = spec["cases"][::2]
    for i, row in enumerate(spec["cases"]):
        row.update(clean=[1, 1, 1 + i, 1], corrupt=[0, 0, 0, 0])
    return spec


class PairedPatch(unittest.TestCase):
    def test_sample_costs_precede_work_and_replay_is_exact(self):
        spec = study.sample()
        frozen = deepcopy(spec)
        limits = study.validate(spec)
        ctx = Context()
        original = study._measure
        seen = []

        def measure(x, suffix, case):
            self.assertGreater(ctx.spent["multiply_adds"], len(seen) * 14)
            self.assertEqual(ctx.spent["turns"], int(case["split"] == "transfer"))
            seen.append(case["id"])
            return original(x, suffix, case)

        with patch.object(study, "_measure", measure):
            result = study.execute(spec, ctx)
        self.assertEqual(spec, frozen)
        self.assertEqual(ctx.spent, limits)
        self.assertEqual(limits["multiply_adds"], 4 * 18 * 14)
        self.assertEqual(Counter(seen), {"d1": 18, "d2": 18, "t1": 18, "t2": 18})
        self.assertEqual(result["verdict"], "supported")
        self.assertEqual(result["nomination"], "AB")
        self.assertEqual(result["strongest_single"], "A")
        self.assertEqual(result["against_single"]["total"]["fixed"], 2)
        transfer = result["transfer"]
        self.assertEqual(transfer["sites"]["AB"]["leave_one_template_out_range"], [1, 1])
        self.assertEqual(transfer["sites"]["AB"]["hits"]["noise"]["lost"], 2)
        self.assertEqual(transfer["sites"]["AB"]["control_hits"]["restore"]["fixed"], 0)
        for row in transfer["rows"]:
            self.assertTrue(row["rechecked"])
            for endpoint in ("clean", "corrupt"):
                self.assertEqual(row[endpoint], row["identity"][endpoint])
        self.assertEqual([p["id"] for p in ctx.events[-1][3]], ["t1", "t2"])
        fresh = _nominate("AB")
        replay = study.execute(parse(canonical(spec)), fresh)
        self.assertEqual(parse(canonical(result)), result)
        self.assertEqual(canonical(replay), canonical(result))
        self.assertEqual(fresh.packets, ctx.packets)
        self.assertEqual(fresh.events, ctx.events)

    def test_or_redundancy_separates_restoration_from_damage(self):
        # max(a,b) - 0.5 = ReLU(a-b) + ReLU(b) - ReLU(-b) - 0.5
        spec = _fixture([[1, 1, -1], [0, 0, 0]], [-0.5, 0],
                        [[1, -1, 0, 0], [0, 1, 0, 0], [0, -1, 0, 0]])
        result = study.execute(spec, _nominate("A"))
        self.assertEqual(result["verdict"], "inconclusive")
        panel = result["transfer"]
        row = panel["rows"][0]
        for site in ("A", "B"):
            self.assertTrue(row["restore"][site]["hit"])
            self.assertTrue(row["noise"][site]["hit"])
            self.assertEqual(row["effects"][site]["R"], 1)
            self.assertEqual(row["effects"][site]["D"], 0)
        self.assertEqual(row["effects"]["AB"]["D"], 1)
        self.assertEqual(panel["factorial"]["restore"]["rescued"]["either"], ["t1"])
        for direction in ("restore", "noise"):
            self.assertEqual(panel["factorial"][direction]["interaction"], {"t1": -1})
        self.assertEqual(study.execute(spec, Context())["nomination"], "AB")

    def test_linear_joint_hit_does_not_imply_logit_interaction(self):
        spec = _fixture([[2, 2, 0, 0], [0, 0, 0, 0]], [-3, 0])
        result = study.execute(spec, Context())
        panel = result["transfer"]
        self.assertTrue(result["linear_dependence"])
        row = panel["rows"][0]
        self.assertEqual([row["corrupt"]["margin"]] +
                         [row["restore"][s]["margin"] for s in ("A", "B", "AB")],
                         [-3, -1, -1, 1])
        self.assertEqual(panel["factorial"]["restore"]["rescued"]["joint_only"], ["t1"])
        for direction in ("restore", "noise"):
            self.assertEqual(panel["factorial"][direction]["interaction"], {"t1": 0})
        for effect in row["effects"].values():
            self.assertEqual(effect["R"], effect["D"])

    def test_beating_the_foil_can_lose_to_a_third_class(self):
        spec = _fixture([[2, 0, 0, 0], [-1, 0, 0, 0], [8, -9, 0, 0]], [0, 1, 0])
        result = study.execute(spec, _nominate("A"))
        row = result["transfer"]["rows"][0]
        restored = row["restore"]["A"]
        self.assertEqual(restored["logits"], [2, 0, 8])
        self.assertEqual(restored["margin"], 2)
        self.assertEqual(restored["target_gap"], -6)
        self.assertEqual(restored["winner"], 2)
        self.assertFalse(restored["hit"])
        self.assertLess(restored["p_target"], row["corrupt"]["p_target"])
        self.assertAlmostEqual(restored["p_target"], math.exp(2) / (math.exp(2) + 1 + math.exp(8)))
        self.assertEqual(result["verdict"], "inconclusive")

    def test_top_tie_has_no_winner(self):
        spec = _fixture([[1, 1, 0, 0], [0, 0, 0, 0]], [-1, 0])
        result = study.execute(spec, _nominate("B"))
        m = result["transfer"]["rows"][0]["restore"]["B"]
        self.assertEqual((m["winner"], m["top_tie"], m["hit"], m["p_target"]),
                         (None, True, False, 0.5))
        self.assertEqual(result["verdict"], "inconclusive")

    def test_null_site_and_noninformative_pairs(self):
        spec = _fixture([[0, 1, 0, 0], [0, 0, 0, 0]], [-0.5, 0])
        result = study.execute(spec, _nominate("A"))
        self.assertEqual(result["verdict"], "refuted")
        self.assertEqual(result["baseline"], {"op": "nominate", "site": "B"})
        self.assertEqual(result["against_single"]["total"]["lost"], 1)
        spec["cases"][1]["clean"] = [0, 0, 0, 0]
        result = study.execute(spec, _nominate("A"))
        self.assertEqual(result["verdict"], "inconclusive")
        self.assertEqual(result["transfer"]["sites"]["A"]["n"], 1)

    def test_unchanged_or_competing_controls_prevent_support(self):
        spec = study.sample()
        spec["cases"][-1]["clean"][2] = spec["cases"][-1]["corrupt"][2]
        result = study.execute(spec, Context())
        self.assertEqual(result["verdict"], "inconclusive")
        self.assertEqual(result["transfer"]["sites"]["AB"]["passes"], 1)
        self.assertEqual(result["transfer"]["sites"]["AB"]["leave_one_template_out_range"], [0, 1])
        spec = _fixture([[1, 0, 1, 0], [0, 0, 0, 0]], [-0.5, 0])
        result = study.execute(spec, _nominate("A"))
        self.assertEqual(result["verdict"], "inconclusive")
        self.assertEqual(result["transfer"]["sites"]["A"]["control_hits"]["restore"]["fixed"], 1)

    def test_unequal_widths_nonleading_indices_and_swapped_labels(self):
        spec = _fixture([[0] * 7, [-1, 0, 1, 1, 1, 0, 0]], [0, -1])
        spec["sites"] = dict(A=[3, 4], B=[2], control=[6, 5, 1])
        for i, row in enumerate(spec["cases"]):
            row.update(clean=[0, 1, 1, 1, 1, 2, 3 + i], corrupt=[0] * 7, target=1, foil=0)
        result = study.execute(spec, _nominate("AB"))
        row = result["transfer"]["rows"][0]
        self.assertEqual(row["effects"]["A"]["control_changed"], 2)
        self.assertEqual(row["effects"]["B"]["control_changed"], 1)
        self.assertEqual(row["effects"]["AB"]["control_changed"], 3)
        self.assertEqual(row["restore"]["A"]["logits"], [0, 1])
        self.assertEqual(row["noise"]["B"]["logits"], [0, 1])
        self.assertEqual(result["verdict"], "supported")

    def test_transfer_changes_cannot_change_observation_or_default(self):
        spec = study.sample()
        first, second = Context(), Context()
        study.execute(spec, first)
        case = spec["cases"][-1]
        case.update(id="reserved-ID", template="reserved-template", clean=[0, 0, 0, -99999.5],
                    target=1, foil=2)
        result = study.execute(spec, second)
        self.assertEqual(first.packets, second.packets)
        self.assertEqual(first.default, second.default)
        self.assertEqual(len(second.packets), 1)
        self.assertNotIn(b"reserved", second.packets[0])
        self.assertNotIn(b"default", second.packets[0])
        self.assertEqual(result["verdict"], "inconclusive")

    def test_abstention_or_bad_reply_never_dispatches_transfer(self):
        spec = study.sample()
        for reply in ({"op": "abstain"}, None, [], "A", {}, {"op": "abstain", "site": "B"},
                      {"op": "nominate", "site": []}, {"op": "nominate", "site": "control_A"},
                      {"op": "nominate", "site": "B", "retry": True}):
            with self.subTest(reply=reply):
                ctx = Context(reply)
                if reply == {"op": "abstain"}:
                    result = study.execute(spec, ctx)
                    self.assertEqual(result["verdict"], "abstained")
                    self.assertIsNone(result["transfer"])
                else:
                    with self.assertRaises(ValueError):
                        study.execute(spec, ctx)
                self.assertEqual(ctx.spent["turns"], 1)
                self.assertEqual(ctx.spent["multiply_adds"], 2 * 18 * 14)
        spec["cases"][0]["corrupt"] = spec["cases"][0]["clean"].copy()
        self.assertEqual(study.execute(spec, Context())["verdict"], "abstained")

    def test_broken_identity_aborts_reserved_batch(self):
        ctx = Context()
        with patch.object(study, "_patch", return_value=[0] * 4):
            with self.assertRaisesRegex(ValueError, "identity"):
                study.execute(study.sample(), ctx)
        self.assertEqual(ctx.spent["multiply_adds"], 2 * 18 * 14)
        self.assertEqual(ctx.spent["turns"], 0)

    def test_relabelled_or_reversed_discovery_pair_is_not_transfer_evidence(self):
        for reverse in (False, True):
            spec = study.sample()
            donor = spec["cases"][0]
            copy = dict(deepcopy(donor), id="t", template="new", split="transfer")
            if reverse:
                copy.update(clean=donor["corrupt"], corrupt=donor["clean"], target=1, foil=0)
            spec["cases"] = [donor, copy]
            ctx = Context()
            with self.subTest(reverse=reverse), self.assertRaisesRegex(ValueError, "across discovery"):
                study.execute(spec, ctx)
            self.assertEqual(ctx.spent, {})
            self.assertEqual(ctx.packets, [])

    def test_repetition_within_either_split_does_not_add_evidence(self):
        for index in (0, 2):
            spec = study.sample()
            row = spec["cases"][index]
            duplicate = dict(row, id="extra", template="other", target=2, foil=0,
                             clean=[float(v) for v in row["corrupt"]],
                             corrupt=[float(v) if v else -0.0 for v in row["clean"]])
            spec["cases"].append(duplicate)
            with self.subTest(split=row["split"]), self.assertRaisesRegex(ValueError, "within a split"):
                study.validate(spec)

    def test_single_shared_endpoint_and_zero_contrast_remain_diagnostic(self):
        spec = study.sample()
        shared = spec["cases"][0]["clean"].copy()
        spec["cases"][2].update(clean=shared, corrupt=shared.copy())
        result = study.execute(spec, Context())
        self.assertEqual(result["verdict"], "inconclusive")
        self.assertEqual(result["transfer"]["rows"][0]["contrast"], 0)
        self.assertEqual(result["transfer"]["sites"]["AB"]["n"], 2)

    def test_validation_boundaries_and_extra_keys(self):
        for path, value in (
            (("extra",), 1), (("suffix", "extra"), 1), (("suffix", "kind"), "tanh"),
            (("suffix", "kind"), "linear"), (("suffix", "hidden", "weight", 0), []),
            (("suffix", "output", "weight", 1, 0), True), (("suffix", "output", "bias"), [0]),
            (("suffix", "hidden", "weight"), [[0] * 4] * 129),
            (("suffix", "output", "weight"), [[0, 0]] * 65),
            (("sites", "A"), []), (("sites", "A"), [True]), (("sites", "A"), [4]),
            (("sites", "B"), [0]), (("sites", "control"), [2]), (("sites", "control"), [2, 2]),
            (("cases",), []), (("cases", 0, "id"), "d2"),
            (("cases", 0, "template"), "right"), (("cases", 0, "id"), "../secret"),
            (("cases", 0, "id"), "x" * 65), (("cases", 0, "clean"), [0] * 513),
            (("cases", 0, "split"), []), (("cases", 0, "target"), True),
            (("cases", 0, "foil"), 0), (("cases", 0, "target"), 3),
            (("cases", 0, "corrupt", 0), 10**500), (("cases", 1, "corrupt", 0), float("inf")),
            (("cases", 1, "clean", 0), float("nan")), (("cases", 1, "surprise"), []),
        ):
            spec = study.sample()
            obj = spec
            for part in path[:-1]:
                obj = obj[part]
            obj[path[-1]] = value
            with self.subTest(path=path, value=value), self.assertRaises(ValueError):
                study.validate(spec)

    def test_large_panel_is_bounded_and_stable_at_extreme_logits(self):
        spec = _fixture([[1_000_000, 0, 0, 0]] + [[0] * 4] * 63, [-500_000, 0] + [-1] * 62)
        original = spec["cases"][0]
        spec["cases"] = [dict(original, id=str(i).zfill(64), template=str(i).zfill(64),
                              clean=[1, 1, 1 + i, 1], split="transfer" if i == 63 else "discovery")
                         for i in range(64)]
        ctx = _nominate("A")
        result = study.execute(spec, ctx)
        self.assertLess(len(ctx.packets[0]), 256 * 1024)
        self.assertLess(len(canonical(result)), 8 * 1024 * 1024)
        self.assertEqual(result["transfer"]["rows"][0]["clean"]["p_target"], 1)
        self.assertEqual(result["transfer"]["rows"][0]["corrupt"]["p_target"], 0)
        extra = dict(original, id="extra", template="extra", clean=[1, 1, 65, 1])
        with self.assertRaises(ValueError):
            study.validate(dict(spec, cases=[*spec["cases"], extra]))
