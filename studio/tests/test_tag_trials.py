"""End-to-end routing checks using only the fictional demo and a random CPU decoder."""

from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import weakref

from wsp_studio import tag_patch, tag_sample, tag_trials
from wsp_studio.record import Run, canonical, inspect_run, parse


def demo():
    c = tag_sample.sample()
    checks = [topic.pop("checks") for topic in c["topics"]]
    return [c], [dict(id=c["id"], examples=checks)]


class ScriptedTokenizer:
    """Opaque, variable-length prompts and literal tag appends. No topic labels."""

    all_special_ids = [0]
    bos_token_id = eos_token_id = None
    pad_token_id = 0

    def __init__(self, *, distinct_endings=False):
        self.distinct_endings = distinct_endings
        self.prompts = {}
        self.encodes = self.decodes = self.ids = 0

    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise ValueError("unexpected special-token request")
        self.encodes += 1
        suffix = [int(text[-1])] if text[-1] in "1234567" else []
        prompt = text[:-1] if suffix else text
        result = []
        if prompt:
            if not prompt.startswith("Customer request: ") or not prompt.endswith("\nService category:"):
                raise ValueError("unexpected routing prompt")
            i = self.prompts.setdefault(prompt, len(self.prompts))
            # All 24 prefixes are distinct. Repeated terminal tokens make
            # this a wiring exercise, with no claim about text generalization.
            end = i if self.distinct_endings else i % 16
            result = [40 + i] * (1 + i % 3) + [8 + end]
        self.ids += len(result) + len(suffix)
        return result + suffix

    def decode(self, tokens, *, clean_up_tokenization_spaces):
        if clean_up_tokenization_spaces or len(tokens) != 1:
            raise ValueError("unexpected label decoding")
        self.decodes += 1
        return str(tokens[0])


def tiny(*, force_tie=False):
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    cfg = Qwen2Config(hidden_size=32, intermediate_size=48, num_hidden_layers=1,
                       num_attention_heads=4, num_key_value_heads=2, vocab_size=64,
                       max_position_embeddings=16, attn_implementation="eager", tie_word_embeddings=True)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(812)
        model = Qwen2ForCausalLM(cfg).eval()
    if force_tie:
        # With both residual updates zero, a negative training embedding
        # produces its negative hidden vector. The three identical dormant
        # rows then outrank all other tokens on the eight distinct endings.
        with torch.no_grad():
            model.model.layers[0].mlp.down_proj.weight.zero_()
            model.model.layers[0].self_attn.o_proj.weight.zero_()
            w = model.model.embed_tokens.weight
            w[24:32].copy_(-w[8:16])
    return model, ScriptedTokenizer(distinct_endings=force_tie)


def view(root):
    return Run(root, task="tags", title="Synthetic tag versions", model="Tiny Qwen2",
               actor="Scripted fixture", kind="Instrumented", goal="Check replay and restoration.")


class TrialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
            from transformers import Qwen2ForCausalLM
        except ImportError as exc:
            raise unittest.SkipTest("optional torch and transformers required") from exc
        cls.torch = torch

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Path(tmp.name) / "operator"
        self.display = Path(tmp.name) / "display"
        self.catalogs, self.checks = demo()
        self.costs = defaultdict(Counter)
        self.models, self.tokenizers, self.freezes = [], [], []

    def charge(self, phase, **counts):
        self.costs[phase].update(counts)

    def load(self):
        self.assertTrue(all(ref() is None for ref in self.models))
        model, tokenizer = tiny()
        self.assertIs(model.get_input_embeddings().weight, model.get_output_embeddings().weight)
        self.models.append(weakref.ref(model))
        self.tokenizers.append(tokenizer)
        return model, tokenizer

    def fresh(self):
        self.assertEqual(len(self.models), 1)
        self.assertEqual(len(self.tokenizers[0].prompts), 16)
        self.assertEqual(self.costs["primary"]["rows"], 16)
        self.assertEqual(self.costs["archive"]["artifacts"], 8)
        self.assertNotIn("install", self.costs)
        frozen = (self.store / "commitment.json").read_bytes()
        pins = parse(frozen)
        self.assertEqual(pins["fit_sha256"], sha256(canonical(self.catalogs)).hexdigest())
        self.assertEqual(set(pins["patches"]["demo"]), set(tag_trials.STATES))
        for bits, digest in pins["patches"]["demo"].items():
            path = self.store / f"demo-{bits}.tag"
            self.assertEqual(sha256(path.read_bytes()).hexdigest(), digest)
        self.freezes.append(frozen)
        return self.checks

    def test_freeze_replay_restoration_and_charges(self):
        original = deepcopy(self.catalogs)
        with view(self.display) as stream:
            result = tag_trials.run(self.load, self.catalogs, self.fresh, self.store, stream,
                                    charge=self.charge)
        self.assertEqual(self.catalogs, original)
        self.assertEqual(self.freezes, [(self.store / "commitment.json").read_bytes()])
        self.assertEqual(len(self.models), 2)
        self.assertTrue(all(ref() is None for ref in self.models))
        self.assertEqual(self.tokenizers[0].prompts, self.tokenizers[1].prompts)
        self.assertEqual(len(self.tokenizers[1].prompts), 24)
        frozen = parse(self.freezes[0])
        parent = frozen["parent"]
        self.assertEqual(parent, result["parent"])
        self.assertTrue(parent["tied"] and parent["same_parameter"])
        self.assertEqual(frozen["ids"], list(range(1, 8)))
        report = result["trials"]["demo"]
        self.assertEqual(report["fit_info"]["rank"], 16)
        self.assertLessEqual(report["fit_info"]["max_abs_residual"], .05)
        self.assertEqual(set(report["branches"]), set(tag_trials.STATES))
        self.assertEqual(len(set(frozen["patches"]["demo"].values())), 8)
        catalog = result["display"]["catalogs"][0]
        output_states = set()
        for bits, item in report["branches"].items():
            digest = frozen["patches"]["demo"][bits]
            patch = tag_patch.load(self.store / f"demo-{bits}.tag", expected=digest)
            self.assertEqual(patch.parent_identity, parent)
            self.assertEqual(item["sha256"], digest)
            proof = item["proof"]
            self.assertEqual(proof["digest"], patch.digest)
            self.assertEqual(proof["source"], patch.source)
            self.assertEqual(proof["head"], patch.head)
            self.assertEqual(proof["parent_sha256"], parent["state_sha256"])
            self.assertEqual(proof["restored_sha256"], parent["state_sha256"])
            self.assertFalse(proof["branch_tied"])
            output_states.add(proof["branch_sha256"])
            self.assertEqual(len(item["winners"]), 24)
            tags = [1+i if b == "1" else 4+i for i, b in enumerate(bits)] + [7]
            self.assertEqual(item["winners"][:16], [t for t in tags for _ in range(4)])
            self.assertEqual(catalog["branches"][bits],
                             dict(sha256=digest, verified=True, winners=item["winners"]))
        self.assertEqual(len(output_states), 8)

        stream = inspect_run(self.display, stream.id)
        self.assertEqual(stream["status"], "completed")
        for action in ("edit", "restore"):
            selected = [e for e in stream["events"] if e["action"] == action]
            self.assertEqual(len(selected), 8)
            self.assertEqual({e["tags"]["Patch SHA256"] for e in selected},
                             set(frozen["patches"]["demo"].values()))
            self.assertTrue(all(e["tags"]["Parent SHA256"] == parent["state_sha256"] for e in selected))
        for pair in self.checks[0]["examples"]:
            for text in pair:
                self.assertNotIn(text.encode(), canonical([stream, result["display"]]))

        cost = self.costs
        self.assertEqual(cost["load"], dict(loads=2))
        self.assertEqual(cost["identity"], dict(model_identity_hashes=4))
        self.assertEqual(cost["train"], dict(fits=1))
        self.assertEqual(cost["archive"], dict(artifacts=8))
        self.assertEqual(cost["stored"], dict(patch_bytes=sum(p.stat().st_size for p in self.store.glob("*.tag"))))
        self.assertEqual(cost["load_patch"], dict(patch_reads=16))
        self.assertEqual(cost["encode"]["tokenizer_calls"], sum(t.encodes for t in self.tokenizers))
        self.assertEqual(cost["encode"]["decoder_calls"], sum(t.decodes for t in self.tokenizers))
        self.assertEqual(cost["tokens"]["tokenizer_ids"], sum(t.ids for t in self.tokenizers))
        self.assertEqual(cost["encode"]["strings"], 48)
        self.assertEqual(cost["encode"]["characters"], sum(sum(map(len, t.prompts)) for t in self.tokenizers))
        # Each loader observes 24 prompts for the baseline and each of eight
        # branches. Lengths cycle through 2, 3 and 4. Both batches pad to 4.
        for phase in ("primary", "cold"):
            self.assertEqual(cost[phase], dict(calls=18, rows=216, positions=864, real_tokens=648,
                                               lm_head_calls=18, lm_head_rows=216))
        self.assertEqual(cost["install"], dict(installations=16, model_identity_hashes=48,
                                              temporary_output_hashes=32, cloned_output_cells=16*64*32,
                                              assigned_output_cells=16*7*32, checked_source_cells=16*7*32,
                                              checked_output_cells=16*64*32))
        self.assertEqual(cost["ranks"], dict(argmax_rows=384, tie_rows=0))

    def test_mutated_archive_is_charged_then_rejected(self):
        def corrupt_after_freeze():
            checks = self.fresh()
            path = self.store / "demo-001.tag"
            raw = path.read_bytes()
            path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
            return checks

        with self.assertRaisesRegex(ValueError, "file digest mismatch"):
            with view(self.display) as stream:
                tag_trials.run(self.load, self.catalogs, corrupt_after_freeze, self.store, stream,
                               charge=self.charge)
        self.assertEqual(self.freezes, [(self.store / "commitment.json").read_bytes()])
        self.assertEqual(self.costs["load_patch"]["patch_reads"], 2)
        self.assertEqual(self.costs["install"]["installations"], 1)
        self.assertEqual(self.costs["primary"]["calls"], 4)
        self.assertNotIn("cold", self.costs)
        self.assertEqual(inspect_run(self.display, stream.id)["status"], "failed")

    def test_tied_dormant_winners_are_charged_and_stop_the_run(self):
        _, checks = demo()
        with self.assertRaisesRegex(ValueError, "full-vocabulary winner tie"):
            with view(self.display) as stream:
                tag_trials.run(lambda: tiny(force_tie=True), self.catalogs, lambda: checks,
                               self.store, stream, charge=self.charge)
        self.assertEqual(self.costs["ranks"], dict(argmax_rows=24, tie_rows=8))
        self.assertEqual(self.costs["install"]["installations"], 1)
        self.assertNotIn("cold", self.costs)
        self.assertEqual(inspect_run(self.display, stream.id)["status"], "failed")


class PublicChecks(unittest.TestCase):
    def test_catalog_and_distinct_checks_by_topic(self):
        catalogs, checks = demo()
        tag_trials.validate(catalogs)
        expected = [s for pair in checks[0]["examples"] for s in pair]
        self.assertEqual(tag_trials._planes(catalogs, checks), {"demo": expected})
        with self.assertRaises(ValueError):
            tag_trials.validate(catalogs + deepcopy(catalogs))
        c = deepcopy(catalogs)
        c[0]["topics"][0]["name"] = c[0]["topics"][1]["name"].upper()
        with self.assertRaises(ValueError):
            tag_trials.validate(c)
        for replacement in (expected[-1].upper(), catalogs[0]["topics"][1]["examples"][0].upper(),
                            " leading space", ""):
            altered = deepcopy(checks)
            altered[0]["examples"][0][0] = replacement
            with self.assertRaises(ValueError):
                tag_trials._planes(catalogs, altered)
        for wrong in ([], [dict(checks[0], id="wrong")], [dict(id="demo", examples=[[1]]*4)]):
            with self.assertRaises(ValueError):
                tag_trials._planes(catalogs, wrong)

    def test_review_requires_each_requested_repair_and_retains_other_errors(self):
        ids = list(range(1, 8))
        live = [4, 4, 5, 5, 6, 6, 7, 7]
        correct = [1, 1, 5, 5, 3, 3, 7, 7]
        self.assertEqual(tag_trials.review(live, correct, ids, "101"),
                         dict(requested=2, restored=[2, 0, 2], retained_changes=0, lost_old=0,
                              changed=4, correct=8, live_correct=8, intact=True, repair=True))
        unchanged = tag_trials.review(live, live, ids, "000")
        self.assertTrue(unchanged["intact"])
        self.assertFalse(unchanged["repair"])
        self.assertFalse(tag_trials.review(live, [1, 1] + live[2:], ids, "101")["repair"])
        prior, after = live.copy(), correct.copy()
        prior[2], after[2] = 40, 41
        verdict = tag_trials.review(prior, after, ids, "101")
        self.assertEqual(verdict["retained_changes"], 1)
        self.assertFalse(verdict["repair"])
        prior, after = live.copy(), correct.copy()
        prior[0], after[0] = 1, 4
        verdict = tag_trials.review(prior, after, ids, "101")
        self.assertEqual(verdict["lost_old"], 1)
        self.assertFalse(verdict["repair"])
        for bad in (live[:-1], live[:-1] + [True], live[:-1] + [200000]):
            with self.assertRaises(ValueError):
                tag_trials.review(bad, live, ids, "111")
        with self.assertRaises(ValueError):
            tag_trials.review(live, live, ids, "???")


if __name__ == "__main__":
    unittest.main()
