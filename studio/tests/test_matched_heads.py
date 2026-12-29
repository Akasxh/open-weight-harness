"""Offline counterexamples for the matched substitution × ablation study."""

from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save_file

from wsp_studio import matched_heads as heads
from wsp_studio.record import canonical


class Context:
    model_dir = None

    def __init__(self, action=None):
        self.action = action
        self.cost, self.events, self.files = Counter(), [], {}

    def ask(self, packet, *, default):
        self.charge(turns=1)
        self.packet = packet
        return self.action if self.action is not None else default

    def event(self, title, note, *, metrics=None, pairs=None):
        self.events.append((title, note, metrics, pairs))

    def charge(self, **cost):
        self.cost.update(cost)

    def save(self, name, data):
        if name in self.files:
            raise AssertionError("duplicate artifact")
        self.files[name] = data


class Matched(unittest.TestCase):
    def setUp(self):
        self.plan = heads.sample()
        self.first = self.plan["cases"][0]

    def test_same_query_target_and_single_substitution(self):
        for case in self.plan["cases"]:
            base, source, control = heads._rows(case)
            self.assertEqual(base["tokens"], case["tokens"])
            for key, row in (("source", source), ("control", control)):
                self.assertEqual((row["source"], row["target"]), (case["source"], case["target"]))
                self.assertEqual(row["tokens"][-2:], case["tokens"][-2:])
                changed = [i for i, (a, b) in enumerate(zip(row["tokens"], case["tokens"], strict=True))
                           if a != b]
                self.assertEqual(changed, [case[key]])
                self.assertEqual(row["tokens"][case[key]], case["replacement"])

    def test_large_naive_effect_can_vanish_or_reverse(self):
        result = heads.run(self.plan)
        positive, equal, reverse = result["cases"]
        for case in result["cases"]:
            self.assertGreater(case["arms"]["original"]["drop"], 1.)
            self.assertGreater(case["source_interaction"], 0.)
            self.assertAlmostEqual(case["did"], case["source_interaction"] - case["control_interaction"])
        self.assertGreater(positive["did"], 1.)
        self.assertEqual(equal["did"], 0.)
        self.assertLess(reverse["did"], -.9)
        summary = result["summary"]
        self.assertEqual([summary[k] for k in ("positive", "zero", "negative")], [1, 1, 1])
        self.assertAlmostEqual(summary["mean_did"], sum(c["did"] for c in result["cases"]) / 3)
        self.assertTrue(result["restored"])
        self.assertNotEqual(result["patch"]["parent"], result["patch"]["result"])
        self.assertEqual(result["patch"]["parent"], result["identity"]["state_sha256"])
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))

    def test_interaction_subtracts_the_ablated_contrast(self):
        def scores(*values):
            return [dict(logp=v, top1=0) for v in values]
        row = heads._effect(self.first, scores(-.3, -2., -.5), scores(-1.3, -3., -3.5))
        self.assertEqual(row["did"], 2.)
        self.assertEqual(row["source_interaction"], 0.)
        self.assertEqual(row["control_interaction"], -2.)

    def test_full_panel_is_frozen_and_metered_before_each_batch(self):
        plan = deepcopy(self.plan)
        plan["cases"][1]["tokens"].insert(-2, 13)
        frozen = deepcopy(plan)
        charges = []

        def bill(phase, **delta):
            charges.append((phase, delta))
            plan["cases"].clear()

        result = heads.run(plan, charge=bill)
        self.assertEqual(result, heads.run(frozen))
        self.assertEqual(result["manifest_sha256"], sha256(canonical(frozen)).hexdigest())
        self.assertEqual(result["counts"], dict(forwards=27, tokens=279))
        self.assertEqual(result["counts"], heads.budget(frozen))
        self.assertEqual(result["work"], dict(ablations=1, toy_batches=9, toy_rows=27, toy_tokens=279))
        self.assertEqual(charges, [(phase, dict(forwards=3, tokens=size))
                                   for phase in ("present", "ablated", "restored") for size in (30, 33, 30)])

    def test_failed_batch_stays_charged_and_restores(self):
        before = heads._Uniform().identity()
        ctx = Context()
        interrupted = []

        class Interrupted(heads._Uniform):
            def probe(self, rows, work):
                if self.projection == 0:
                    interrupted.append(self)
                    raise RuntimeError("interrupted")
                return super().probe(rows, work)

        with patch.object(heads, "_Uniform", Interrupted), self.assertRaisesRegex(RuntimeError, "interrupted"):
            heads.execute(self.plan, ctx)
        self.assertEqual(interrupted[0].identity(), before)
        self.assertEqual(ctx.cost, dict(turns=1, forwards=12, tokens=120))
        self.assertFalse(ctx.files)

    def test_restoration_checks_winning_ids_and_state(self):
        for damage in ("top1", "state", "nan"):
            toy = heads._Uniform()
            original = toy.probe

            def probe(rows, work):
                result = original(rows, work)
                if work["toy_batches"] == 7:
                    if damage == "state":
                        toy.values = (0,) * 16
                    elif damage == "nan":
                        result[0]["logp"] = float("nan")
                    else:
                        result[0]["top1"] = 2
                return result
            with self.subTest(damage=damage), patch.object(heads, "_Uniform", return_value=toy), \
                    patch.object(toy, "probe", probe), self.assertRaises(ValueError):
                heads.run(self.plan)

    def test_rejects_invalid_panels_without_any_work(self):
        bad = [None, {}, dict(self.plan, extra=True), dict(self.plan, layer=False),
               dict(self.plan, head=1), dict(self.plan, backend="local"), dict(self.plan, cases=[]),
               dict(self.plan, cases=[self.first, dict(self.first, id="repeated-prefix")])]
        duplicate = deepcopy(self.plan)
        duplicate["cases"][2]["id"] = "c01"
        bad.append(duplicate)
        shared_control_prompt = deepcopy(self.plan)
        shared_control_prompt["cases"][1]["tokens"][0] = self.first["tokens"][0]
        bad.append(shared_control_prompt)
        for changes in (dict(id="../"), dict(source=True), dict(control=False), dict(control=2),
                        dict(control=4), dict(control=9), dict(control=0.0), dict(target=5),
                        dict(replacement=7), dict(replacement=1), dict(replacement=float("inf")),
                        dict(tokens=[2, 3, 7, 4, 2, 3, 1, 6, 2, 3], source=2),
                        dict(tokens=[10, 4, 2, 3, 7, 5, 1, 7, 2, 3]),
                        dict(tokens=[10, 4, 2, 3, 7, 5, 1, 6, 3, 2]),
                        dict(tokens=[10, 4, 2, 3, 7, 5, 1, 1, 2, 3]),
                        dict(tokens=self.first["tokens"] + [0] * 65), dict(extra="x")):
            bad.append(dict(self.plan, cases=[dict(self.first, **changes)]))
        for plan in bad:
            ctx = Context()
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                heads.execute(plan, ctx)
            self.assertFalse(ctx.cost)
        with self.assertRaises(ValueError):
            heads.run(self.plan, model_dir=Path("."))

    def test_study_forecast_and_replay(self):
        ctx = Context()
        result = heads.execute(self.plan, ctx)
        self.assertEqual(result["verdict"], "supported")
        self.assertEqual(result["default_prediction"], "positive")
        self.assertEqual(ctx.cost, heads.validate(self.plan))
        self.assertEqual(json.loads(ctx.files["matched-heads.json"]), result["report"])
        self.assertNotIn("logp", json.dumps(ctx.packet))
        self.assertEqual(ctx.packet["cases"][0], dict(self.first, query=9))
        self.assertNotIn("winning", json.dumps(ctx.packet))
        replay = Context(dict(op="predict", sign="positive"))
        self.assertEqual(heads.execute(json.loads(canonical(self.plan)), replay), result)
        self.assertEqual((replay.files, replay.events), (ctx.files, ctx.events))
        for case, sign in zip(self.plan["cases"], ("positive", "near-zero", "negative"), strict=True):
            plan = dict(self.plan, cases=[case])
            result = heads.execute(plan, Context(dict(op="predict", sign="negative")))
            self.assertEqual(result["observed"], sign)
            self.assertEqual(result["verdict"], "supported" if sign == "negative" else "refuted")
            self.assertIsNone(result["report"]["summary"]["paired_sd"])

    def test_three_forecasts_are_determined_by_the_synthetic_packet_alone(self):
        class Compute(Context):
            def ask(self, packet, *, default):
                super().ask(packet, default=default)
                model = packet["uniform_head"]
                case, = packet["cases"]

                def f(arm):
                    tokens = case["tokens"].copy()
                    tokens[case[arm]] = case["replacement"]
                    x = sum(model["values"][t] for t in tokens) / len(tokens)
                    z = model["vocab"] - 2 + math.exp(model["bias"]) + math.exp(x)
                    return (x if case["target"] == model["output"] else 0.) - math.log(z)

                self.estimate = f("control") - f("source")
                sign = "near-zero" if abs(self.estimate) <= 1e-6 else (
                    "positive" if self.estimate > 0 else "negative")
                return dict(op="predict", sign=sign)

        packets, outcomes = set(), []
        for case in self.plan["cases"]:
            ctx = Compute()
            row = dict(case, id="one")
            result = heads.execute(dict(self.plan, cases=[row]), ctx)
            self.assertEqual(ctx.packet["cases"], [dict(row, query=9)])
            self.assertEqual(result["verdict"], "supported")
            self.assertAlmostEqual(ctx.estimate, result["report"]["summary"]["mean_did"])
            self.assertNotIn("observed", ctx.packet)
            self.assertNotIn("default_prediction", ctx.packet)
            packets.add(canonical(ctx.packet))
            outcomes.append(result["observed"])
        self.assertEqual(len(packets), 3)
        self.assertEqual(outcomes, ["positive", "near-zero", "negative"])

    def test_maximum_panels_fit_packet_limit_and_disclose_no_scores(self):
        for local in (False, True):
            plan = heads.sample()
            cases = []
            for i in range(129):
                if local:
                    tokens = [100000+i] + [199999]*58 + [199998, 199997, 199996, 199999, 199999]
                else:
                    prefix = [10 + ((i >> shift) & 3) for shift in (6, 4, 2, 0)]
                    tokens = prefix + [14]*55 + [7, 10, 8, 14, 14]
                cases.append(dict(id=f"case{i:060}", tokens=tokens, target=tokens[59],
                                  source=59, control=61, replacement=199995 if local else 15))
            plan["cases"] = cases[:128]
            ctx = Context(dict(op="abstain"))
            if local:
                plan.update(backend="local", layer=47, head=63, checkpoint_sha256="a"*64)
                ctx.model_dir = Path(self.enterContext(TemporaryDirectory()))
            with patch.object(heads.swap_lab, "load_local", side_effect=AssertionError("load")):
                with self.assertRaises(ValueError):
                    heads.execute(dict(plan, cases=cases), ctx)
                self.assertFalse(ctx.cost)
                heads.execute(plan, ctx)
            self.assertEqual(ctx.cost, dict(turns=1))
            packet = ctx.packet
            self.assertEqual(packet["cases"], [dict(c, query=63) for c in plan["cases"]])
            self.assertLess(len(canonical(packet)), 4 << 20)
            self.assertEqual("uniform_head" in packet, not local)
            payload = json.dumps(packet)
            if local:
                self.assertEqual(packet["checkpoint_sha256"], plan["checkpoint_sha256"])
                self.assertNotIn(str(ctx.model_dir), payload)
            for hidden in ("logp", "scores_sha256", "mean_did", "observed", "top1"):
                self.assertNotIn(hidden, payload)

    def test_zero_can_mean_a_silent_head(self):
        case = deepcopy(self.first)
        case["target"] = case["tokens"][4] = 13
        ctx = Context(dict(op="predict", sign="near-zero"))
        result = heads.execute(dict(self.plan, cases=[case]), ctx)
        self.assertEqual(result["verdict"], "supported")
        self.assertEqual(result["report"]["summary"]["zero_drop_cases"], 1)
        self.assertIn("All target drops were zero", result["next"])
        # Equal nonzero source and control responses also cancel.
        equal = heads.execute(dict(self.plan, cases=[self.plan["cases"][1]]), Context())
        self.assertEqual(equal["observed"], "near-zero")
        self.assertEqual(equal["report"]["summary"]["zero_drop_cases"], 0)

    def test_first_index_hit_when_two_logits_tie(self):
        case = dict(id="tie", tokens=[10, 4, 2, 3, 0, 5, 8, 6, 1, 1, 1, 1, 1, 1, 2, 3],
                    target=0, source=4, control=6, replacement=15)
        ctx = Context()
        result = heads.execute(dict(self.plan, cases=[case]), ctx)
        model = ctx.packet["uniform_head"]
        self.assertEqual(sum(model["values"][t] for t in case["tokens"]) / 16, model["bias"])
        self.assertEqual((model["bias_token"], model["output"]), (0, 7))
        diagnostic = result["report"]["cases"][0]["arms"]["original"]
        self.assertTrue(diagnostic["present"]["hit"])
        self.assertLess(diagnostic["drop"], 0.)
        self.assertIn("first-index", result["report"]["top1_policy"])
        self.assertTrue(any("first-index" in note for _, note, _, _ in ctx.events))
        self.assertEqual(result["observed"], "positive")

    def test_abstain_and_invalid_answers_never_score(self):
        ctx = Context(dict(op="abstain"))
        self.assertEqual(heads.execute(self.plan, ctx)["verdict"], "abstained")
        self.assertEqual(ctx.cost, dict(turns=1))
        self.assertFalse(ctx.files)
        for answer in ({}, [], dict(op="predict", sign=True), dict(op="abstain", extra=0),
                       dict(op="predict", sign="positive", head=3)):
            ctx = Context(answer)
            with self.subTest(answer=answer), self.assertRaises(ValueError):
                heads.execute(self.plan, ctx)
            self.assertEqual(ctx.cost, dict(turns=1))


class LocalFixture(unittest.TestCase):
    """Exercise real file validation, with an entirely synthetic scoring backend."""

    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        config = dict(model_type="qwen2", vocab_size=16, hidden_size=8, num_hidden_layers=1,
                      intermediate_size=16, num_attention_heads=1, max_position_embeddings=64)
        (self.folder / "config.json").write_bytes(canonical(config))
        for name in ("tokenizer.json", "tokenizer_config.json"):
            (self.folder / name).write_bytes(b"{}")
        save_file({"toy": np.ones(8, dtype=np.float32)}, self.folder / "model.safetensors")
        self.plan = dict(heads.sample(), backend="local", checkpoint_sha256=heads.fingerprint(self.folder))

    def test_requires_bound_supported_files_before_loader(self):
        with patch.object(heads.swap_lab, "load_local") as loader:
            with self.assertRaises(ValueError):
                heads.run(self.plan)
            (self.folder / "tokenizer.json").write_bytes(b'{"changed":true}')
            with self.assertRaisesRegex(ValueError, "checkpoint differs"):
                heads.run(self.plan, model_dir=self.folder)
            (self.folder / "config.json").write_bytes(b'{"auto_map":{}}')
            with self.assertRaises(ValueError):
                heads.fingerprint(self.folder)
            loader.assert_not_called()

    def test_shard_commitment_covers_payload(self):
        name = "model-00001-of-00001.safetensors"
        (self.folder / "model.safetensors").rename(self.folder / name)
        (self.folder / "model.safetensors.index.json").write_bytes(canonical(dict(weight_map={"toy": name})))
        before = heads.fingerprint(self.folder)
        save_file({"toy": np.zeros(8, dtype=np.float32)}, self.folder / name)
        self.assertNotEqual(before, heads.fingerprint(self.folder))

    def test_reuses_one_local_probe_and_scores_every_arm(self):
        toy = heads._Uniform()
        spec = dict(parent=toy.identity()["state_sha256"])

        @contextmanager
        def ablate(model, layer, head, *, expected):
            self.assertEqual((model, layer, head, expected), (toy, 0, 0, spec))
            with model.ablated() as receipt:
                from types import SimpleNamespace
                yield SimpleNamespace(receipt=receipt)

        def probe(model, rows, *, charge):
            charge("backbone", len(rows), 64 * len(rows))
            charge("lm_head", len(rows), len(rows))
            return dict(rows=model.probe(rows, Counter()))

        layout = dict(layers=1, query_heads=1, vocab=16)
        with patch.object(heads.swap_lab, "load_local", return_value=(toy, None)) as load, \
                patch.object(heads.head_probe, "layout", return_value=layout), \
                patch.object(heads.head_probe, "probe", side_effect=probe), \
                patch.object(heads.head_edit, "spec", return_value=spec), \
                patch.object(heads.head_edit, "ablated", side_effect=ablate), \
                patch.object(heads.residual_model, "identity", side_effect=lambda model: model.identity()):
            result = heads.run(self.plan, model_dir=self.folder)
            load.assert_called_once_with(self.folder.resolve())
        self.assertEqual(result["identity"]["checkpoint_sha256"], self.plan["checkpoint_sha256"])
        self.assertEqual(result["cases"], heads.run(heads.sample())["cases"])
        self.assertEqual(result["work"], dict(loads=1, ablations=1, backbone_calls=9,
                                              backbone_rows=27, backbone_positions=1728,
                                              lm_head_calls=9, lm_head_rows=27, lm_head_positions=27))
