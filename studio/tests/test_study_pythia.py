"""Offline readout tests with a four-token linear double and no checkpoint access."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from wsp_studio import study_pythia as study
from wsp_studio.record import canonical, parse


class Context:
    model_dir = Path("private-snapshot")

    def __init__(self, action=None):
        self.charges = Counter()
        self.limit = Counter(study.validate(study.sample()))
        self.action = action
        self.packet = None
        self.events = []
        self.saved = {}

    def charge(self, **deltas):
        self.charges.update(deltas)
        if not self.charges <= self.limit:
            raise AssertionError("budget exceeded")

    def ask(self, packet, *, default):
        self.charge(turns=1)
        self.packet = packet
        return default if self.action is None else self.action

    def event(self, title, note, *, metrics=None, pairs=None):
        self.events.append((title, note, metrics, pairs))

    def save(self, name, raw):
        self.saved[name] = raw


class Tiny:
    def __init__(self):
        self.weights = {
            "embed_out.weight": np.array([[0, 0, 0], [.5, 1, 1], [0, 0, -1], [-1, 0, 0]], np.float32),
            "gpt_neox.embed_in.weight": np.ones((4, 3), np.float32),
        }
        self.tokenizer = self
        self.keys = {v: k for k, v in study._prompts(study.sample()).items()}
        self.hidden = {"request": [1, 1, 0], "calibration-1": [0, 1, 0], "calibration-2": [0, 0, 1],
                       "transfer": [1, .5, 0], "neighbor": [0, .5, 0], "unrelated": [0, 0, 1.5]}
        self.calls = []
        self.fault = None
        self.ids = {prompt: [i + 1] for i, prompt in enumerate(self.keys)}

    def encode(self, prompt):
        if prompt == " blue":
            ids = [0]
        elif prompt in self.ids:
            ids = self.ids[prompt]
        elif prompt.endswith(" blue"):
            ids = self.ids[prompt[:-5]] + [0]
        else:
            ids = [2, 3]
        return SimpleNamespace(ids=ids)

    def decode(self, ids, *, skip_special_tokens):
        return [" blue", " red", " gold", " grey"][ids[0]]

    def trace(self, prompt, *, return_hidden):
        key = self.keys[prompt]
        self.calls.append(key)
        h = np.array(self.hidden[key], np.float32)
        logits = self.weights["embed_out.weight"] @ h
        if self.fault:
            self.fault(self, len(self.calls), logits)
        return logits, None, h


class ReadoutTest(TestCase):
    def setUp(self):
        self.enterContext(patch.object(study, "_SHAPE", (4, 3)))
        self.models = [Tiny(), Tiny()]
        self.load = self.enterContext(patch.object(study, "_load", side_effect=self.models))
        self.ctx = Context()
        self.spec = study.sample()

    def test_projected_rolls_back_replays_and_exports_only_one_row(self):
        frozen = deepcopy(self.spec)
        result = study.execute(self.spec, self.ctx)
        self.assertEqual(frozen, self.spec)
        self.assertEqual(parse(canonical(result)), result)
        self.assertEqual(result["decision"], {"op": "choose", "name": "projected"})
        self.assertEqual(result["verdict"], "supported")
        self.assertEqual(result["before"]["request"]["winner_token"], " red")
        self.assertEqual(result["after"]["request"]["target_margin"], 1)
        trials = result["public"]["trials"]
        self.assertLess(trials["minimum"]["l2"], trials["projected"]["l2"])
        self.assertAlmostEqual(trials["minimum"]["scores"]["request"]["target_margin"], 1)
        self.assertFalse(trials["minimum"]["scores"]["calibration-1"]["hit"])
        self.assertEqual(trials["projected"]["worst_erosion"], 0)
        self.assertEqual(result["constant_offset"]["verdict"], "refuted")
        self.assertFalse(result["offset_oracle"]["feasible"])
        self.assertEqual(set(result["controls"]), set(study._CONTROLS))
        self.assertEqual(self.ctx.charges, study.validate(self.spec))
        self.assertEqual(len(self.models[0].calls), 9)
        self.assertEqual(self.models[1].calls, list(study._ALL) * 3)
        self.assertEqual([study._digest(m) for m in self.models], [study._digest(Tiny())] * 2)
        self.assertEqual(self.load.call_count, 2)
        self.load.assert_called_with(self.ctx.model_dir)
        self.assertEqual(set(self.ctx.packet["public"]["before"]), set(study._PUBLIC))
        packet = canonical(self.ctx.packet)
        for key in ("transfer", "neighbor", "unrelated"):
            self.assertNotIn(self.spec[key].encode(), packet)
            self.assertNotIn(('"' + key + '"').encode(), packet)
        self.assertNotIn("scripted_choice", self.ctx.packet)
        self.assertLess(len(packet), 256 * 1024)
        raw = self.ctx.saved[result["artifact"]]
        self.assertEqual(sha256(raw).hexdigest(), result["artifact_sha256"])
        model = Tiny()
        self.load.side_effect = [model]
        with self.assertRaisesRegex(RuntimeError, "stop"):
            with study.applied_edit(raw, expected_sha256=result["artifact_sha256"]) as edited:
                np.testing.assert_array_equal(edited.weights[study._HEAD][0], [2.5, 0, 0])
                self.assertEqual(study._digest(edited), result["edited_sha256"])
                raise RuntimeError("stop")
        self.assertEqual(study._digest(model), result["parent_sha256"])

    def test_invalid_edit_or_parent(self):
        result = study.execute(self.spec, self.ctx)
        raw = self.ctx.saved[result["artifact"]]
        with self.assertRaises(ValueError), study.applied_edit(raw, expected_sha256="0" * 64):
            self.fail()
        for fields in ({"target_id": False}, {"parent_sha256": "0" * 64}, {"edited_sha256": "0" * 64},
                       {"extra": 1}, {"tensor": "elsewhere"}, {"row_f32le": "0000807f" * 3}):
            model = Tiny()
            self.load.side_effect = [model]
            bad = canonical({**parse(raw), **fields})
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                with study.applied_edit(bad, expected_sha256=sha256(bad).hexdigest()):
                    self.fail()
            self.assertEqual(study._digest(model), result["parent_sha256"])

    def test_same_public_output_different_unseen_result(self):
        first = study.execute(self.spec, self.ctx)
        changed = Tiny()
        changed.hidden["transfer"] = [0, 1, 0]
        self.load.side_effect = [Tiny(), changed]
        other = Context()
        second = study.execute(self.spec, other)
        self.assertEqual(self.ctx.packet, other.packet)
        self.assertEqual(first["decision"], second["decision"])
        self.assertEqual(second["verdict"], "refuted")
        self.assertIn("transfer", second["summary"])
        self.assertFalse(other.saved)

    def test_script_is_not_forced_and_ties_fail(self):
        self.ctx.action = {"op": "choose", "name": "minimum"}
        self.models[1].hidden["transfer"] = [1, 1, 1]
        result = study.execute(self.spec, self.ctx)
        self.assertEqual(result["scripted_choice"]["name"], "projected")
        self.assertEqual(result["decision"]["name"], "minimum")
        self.assertEqual(result["verdict"], "refuted")
        self.assertTrue(result["after"]["transfer"]["tied"])
        self.assertFalse(result["after"]["transfer"]["hit"])
        self.assertFalse(result["controls"]["calibration-1"]["preserved"])
        self.assertFalse(self.ctx.saved)

    def test_unmet_and_unambiguous_required_on_both_targets(self):
        for key in ("request", "transfer", "neighbor", "calibration-1"):
            for vector in ([[0, 0, 0], [1, -3, 1]] if key in study._TARGETS else [[0, 0, 0]]):
                first, second = Tiny(), Tiny()
                first.hidden[key] = second.hidden[key] = vector
                self.load.side_effect = [first, second]
                ctx = Context()
                with self.subTest(key=key, vector=vector):
                    result = study.execute(self.spec, ctx)
                    self.assertEqual(result["verdict"], "inconclusive")
                    self.assertFalse(ctx.saved)

    def test_constant_offset_and_open_oracle_bounds(self):
        for model in self.models:
            for key in study._CONTROLS:
                model.hidden[key] = np.multiply(model.hidden[key], 10)
        result = study.execute(self.spec, self.ctx)
        self.assertEqual(result["constant_offset"]["verdict"], "supported")
        self.assertIn("also passed", result["summary"])
        base = result["before"]
        self.assertTrue(study._oracle(base)["feasible"])
        base["neighbor"]["target_margin"] = -1.5
        self.assertFalse(study._oracle(base)["feasible"])
        for key in study._CONTROLS:
            base[key]["target_margin"] = 1
        self.assertIsNone(study._oracle(base)["upper_exclusive"])

    def test_abstention_and_singular_projection(self):
        for model in self.models:
            model.hidden["request"] = [0, 1, 1]
        result = study.execute(self.spec, self.ctx)
        self.assertEqual(result["verdict"], "abstained")
        self.assertEqual(set(result["public"]["trials"]), {"minimum"})
        self.assertEqual(self.ctx.charges, {"loads": 1, "forwards": 6, "row_writes": 2, "turns": 1})
        self.assertFalse(self.models[1].calls)
        self.assertFalse(self.ctx.saved)

    def test_invalid_action_no_retry(self):
        for action in ({"op": "choose", "name": "offset"}, {"op": "abstain", "extra": 1}, [], True):
            self.load.side_effect = [Tiny()]
            ctx = Context(action)
            with self.subTest(action=action), self.assertRaises(ValueError):
                study.execute(self.spec, ctx)
            self.assertEqual(ctx.charges["turns"], 1)
            self.assertEqual(ctx.charges["forwards"], 9)
            self.assertFalse(ctx.saved)

    def test_faults_are_charged_and_parent_is_restored(self):
        for which, at, message in ((0, 4, "non-target"), (1, 9, "non-target"), (1, 18, "restoration")):
            def fault(model, step, logits):
                if step == at:
                    logits[3] -= 0.125
            models = [Tiny(), Tiny()]
            models[which].fault = fault
            self.load.side_effect = models
            ctx = Context()
            with self.subTest(which=which, at=at), self.assertRaisesRegex(ValueError, message):
                study.execute(self.spec, ctx)
            self.assertFalse(ctx.saved)
            self.assertEqual(ctx.charges["forwards"], at + 9 * which)
            self.assertEqual(ctx.charges["row_writes"], 6 if which else 2)
            self.assertEqual(study._digest(models[which]), study._digest(Tiny()))

    def test_fresh_input_embedding_drift_is_detected(self):
        self.models[1].weights["gpt_neox.embed_in.weight"][1, 2] = 0
        with self.assertRaisesRegex(ValueError, "fresh parent"):
            study.execute(self.spec, self.ctx)
        self.assertFalse(self.ctx.saved)
        self.assertEqual(self.ctx.charges["loads"], 2)

    def test_strict_spec_and_token_checks(self):
        for change in ({"extra": 1}, {"slack": True}, {"slack": float("nan")}, {"slack": float("inf")},
                       {"calibration": ["a", "a"]}, {"request": "x" * 513}, {"target": ""},
                       {"neighbor": self.spec["unrelated"]}, {"checkpoint": {}}, {"slack": 0}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                study.execute({**self.spec, **change}, self.ctx)
        self.load.assert_not_called()
        for case in ("length", "target", "boundary", "disjoint"):
            model = Tiny()
            self.load.side_effect = [model]
            spec = study.sample()
            if case == "length":
                model.ids[spec["transfer"]] = [1] * 129
            elif case == "target":
                spec["target"] = "two tokens"
            elif case == "boundary":
                model.ids[spec["neighbor"] + spec["target"]] = [1]
            else:
                model.ids[spec["neighbor"]] = model.ids[spec["request"]]
            with self.subTest(case=case), self.assertRaises(ValueError):
                study.execute(spec, Context())
            self.assertFalse(model.calls)

    def test_snapshot_discovery_and_existing_trace_shape(self):
        try:
            import lightweight
        except ImportError:
            self.skipTest("sdk extra unavailable")
        with patch.object(lightweight, "_checked", side_effect=ValueError("stop")) as checked:
            with self.assertRaisesRegex(ValueError, "stop"):
                lightweight.Lightweight(snapshot=Path("only-this"))
            self.assertEqual(checked.call_args.args[0], Path("only-this/config.json"))
            self.assertEqual(checked.call_args.args[1], self.spec["checkpoint"]["config.json"])
            with self.assertRaisesRegex(ValueError, "stop"):
                lightweight.Lightweight()
            self.assertEqual(checked.call_args.args[0].parent.name, self.spec["checkpoint"]["revision"])
        model = lightweight.Lightweight.__new__(lightweight.Lightweight)
        model.tokenizer = Tiny()
        model.weights = {"gpt_neox.embed_in.weight": np.ones((2, 3), np.float32),
                         study._HEAD: np.eye(3, dtype=np.float32)}
        with patch.object(lightweight, "_linear", side_effect=lambda x, *a: x), \
             patch.object(lightweight, "_attention", side_effect=lambda x: x), \
             patch.object(lightweight, "_norm", side_effect=lambda x, *a: x * 0.5):
            logits, act = model.trace(self.spec["request"])
            newer, acts, hidden = model.trace(self.spec["request"], return_hidden=True)
        np.testing.assert_array_equal(logits, newer)
        np.testing.assert_array_equal(act, acts)
        np.testing.assert_array_equal(logits, hidden)
