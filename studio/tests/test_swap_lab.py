"""No Transformers import, checkpoint or tokenizer needed. Fixtures run on one CPU thread."""

from contextlib import redirect_stderr, redirect_stdout
import importlib.util
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from wsp_studio import Run, inspect_run
from wsp_studio import swap_lab as lab
from wsp_studio.vocabulary import Swap, inspect


TOKENS = (" AmberPrivate", " TealPrivate")
PROMPTS = ["first-private-prefix", "second-private-prefix", "third-private-prefix"]


class TokenFixture:
    pad_token_id = 0  # Also a target, so counting padding would give a false warning.
    eos_token_id = 4
    all_special_ids = [4]
    is_fast = True
    labels = (*TOKENS, " GreenWinner", " PurpleWinner", " SpecialPrivate")

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        if text in self.labels:
            return [self.labels.index(text)]
        return {PROMPTS[0]: [0], PROMPTS[1]: [2, 4], PROMPTS[2]: [1, 4], "too long": [1] * 65,
                "empty": [], "outside": [5], "normalized": [0], "twin": [1]}.get(text, [2, 3])

    def decode(self, token_ids, *, clean_up_tokenization_spaces):
        assert not clean_up_tokenization_spaces
        return self.labels[token_ids[0]]


torch = None
if importlib.util.find_spec("torch") is not None:
    import torch

    class ModelFixture(torch.nn.Module):
        def __init__(self, tied=True, failure=None):
            super().__init__()
            self.config = SimpleNamespace(model_type="qwen2" if tied else "gpt_neox",
                                          max_position_embeddings=64)
            self.src = torch.nn.Embedding(5, 2)
            self.dst = torch.nn.Linear(2, 5, bias=False)
            with torch.no_grad():
                self.src.weight.copy_(torch.tensor([[1., 0], [0, 1], [2, 0], [0, 2], [0, 0]]))
                self.dst.weight.copy_(self.src.weight)
            if tied:
                self.dst.weight = self.src.weight
            self.calls = []
            self.failure = failure
            self.eval()

        def get_input_embeddings(self):
            return self.src

        def get_output_embeddings(self):
            return self.dst

        def forward(self, *, input_ids, attention_mask, position_ids, use_cache, logits_to_keep,
                    return_dict, output_attentions, output_hidden_states):
            assert not (torch.is_grad_enabled() or use_cache or output_attentions or output_hidden_states)
            assert logits_to_keep == 1 and return_dict
            assert torch.equal(position_ids, (attention_mask.cumsum(1) - 1).clamp_min(0))
            self.calls.append(self.src.weight is self.dst.weight)
            states = (self.src(input_ids) * attention_mask[..., None]).sum(dim=1, keepdim=True)
            y = self.dst(states)
            if self.failure and len(self.calls) == self.failure[0]:
                mode = self.failure[1]
                if mode == "raise":
                    raise RuntimeError("private-exception-text")
                if mode == "shape":
                    y = y[:, 0]
                if mode == "mutate":
                    input_ids.fill_(4)
                if mode == "nonfinite":
                    y[0, 0, 0] = float("inf")
                if mode == "signed-zero":
                    y[1, 0, 4] = -0.
                if mode == "bad-winner":
                    y[0, 0, 4] = 100.
                if mode == "drift":
                    self.dst.weight.add_(1.)
            return SimpleNamespace(logits=y)


@unittest.skipIf(torch is None, "optional PyTorch dependency absent")
class SwapLabTests(unittest.TestCase):
    def setUp(self):
        old = torch.get_num_threads()
        if old != 1:
            torch.set_num_threads(1)
            self.addCleanup(torch.set_num_threads, old)
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.root = self.folder / "display"
        self.model = ModelFixture()
        self.tok = TokenFixture()

    def run_case(self, **kwargs):
        settings = dict(tokens=TOKENS, prompts=PROMPTS, root=self.root, run_id="unit")
        return lab.run_lab(self.model, self.tok, **(settings | kwargs))

    def test_tied_risk_before_edit_and_private_report(self):
        with Run(self.root, task="other", title="Unrelated display text", actor="Actor",
                 model="Toy", kind="Fixture", goal="Other run"):
            pass
        report = self.folder / "standalone.html"
        original = self.model.src.weight
        version = original._version
        result = self.run_case(report=report)
        self.assertEqual(result["status"], "verified")
        self.assertEqual(self.model.calls, [True, False, True, True, True])
        self.assertIs(self.model.src.weight, original)
        self.assertIs(self.model.dst.weight, original)
        self.assertEqual(original._version, version)
        rows = result["summary"]["rows"]
        self.assertEqual([row["shared_risk"] for row in rows.values()], [True, False, True])
        self.assertEqual([row["shared"]["both_outside"] for row in rows.values()], [True, False, True])
        self.assertFalse(any(row["output_only"]["logit_mismatch"] for row in rows.values()))
        self.assertEqual(rows["row-01"]["original"], rows["row-01"]["forecast"])
        self.assertNotEqual(rows["row-01"]["original"], rows["row-01"]["shared"]["winner"])
        stream = inspect_run(self.root, result["id"])
        self.assertEqual(stream["head"], result["head"])
        events = stream["events"]
        self.assertEqual(events[0]["plots"][0]["z"], [[1, 0, 1], [0, 0, 0], [1, 0, 1]])
        self.assertEqual(sum(e["cost"].get("forwards_started", 0) for e in events), 15)
        self.assertEqual(sum(e["cost"].get("active_tokens", 0) for e in events), 25)
        self.assertEqual(sum(e["action"] == "restore" for e in events), 2)
        for scope, digest in result["recipes"].items():
            path = self.folder / "display.swap-recipes" / "unit" / (scope + ".json")
            self.assertEqual(Swap.load(path, expected_digest=digest).parent, inspect(self.model))
        public = json.dumps(result) + report.read_text() + json.dumps(stream)
        for forbidden in [*TokenFixture.labels, *PROMPTS, str(self.folder), "Unrelated display text",
                          "wsp.vocabulary.v1", "output_after"]:
            self.assertNotIn(forbidden.strip(), public)

    def test_untied_and_explicit_token_display(self):
        self.model = ModelFixture(tied=False)
        data = self.run_case(show_tokens=True)
        self.assertFalse(data["summary"]["tied"])
        for row in data["summary"]["rows"].values():
            self.assertFalse(row["shared_risk"])
            self.assertEqual(row["forecast"], row["shared"]["winner"])
        text = json.dumps(inspect_run(self.root, "unit"))
        self.assertIn("GreenWinner", text)
        self.assertNotIn(PROMPTS[0], text)

    def test_even_a_signed_zero_difference_holds_without_winner_loss(self):
        self.model = ModelFixture(failure=(2, "signed-zero"))
        result = self.run_case()
        self.assertEqual(result["status"], "held")
        obs = result["summary"]["rows"]["row-02"]["output_only"]
        self.assertTrue(obs["outside_pair_mismatch"] and obs["unflagged"])
        self.assertFalse(obs["winner_mismatch"])
        self.assertEqual(len(self.model.calls), 5)

    def test_failures_keep_attempts_and_restore_owners(self):
        for n, failure in ((2, "shape"), (2, "mutate"), (3, "signed-zero"),
                           (4, "raise"), (4, "nonfinite")):
            self.model = ModelFixture(failure=(n, failure))
            old = self.model.src.weight
            before = inspect(self.model)
            with self.subTest(failure=failure), self.assertRaises((lab.LabError, RuntimeError)):
                self.run_case(run_id=failure)
            self.assertIs(self.model.dst.weight, old)
            self.assertEqual(before, inspect(self.model))
            stream = inspect_run(self.root, failure)
            self.assertEqual(stream["status"], "failed")
            self.assertNotIn("private-exception-text", json.dumps(stream))
            self.assertEqual(sum(e["cost"].get("batches_started", 0) for e in stream["events"]), n)

    def test_final_forward_drift_is_reported_even_after_a_score_match(self):
        self.model = ModelFixture(failure=(5, "drift"))
        with self.assertRaisesRegex(lab.LabError, "Vocabulary drift"):
            self.run_case()
        self.assertEqual(inspect_run(self.root, "unit")["status"], "failed")


    def test_existing_twin_direct_and_missing_are_separate(self):
        result = self.run_case(prompts=[PROMPTS[0], "twin", PROMPTS[1], PROMPTS[2]])
        self.assertEqual(result["summary"]["twins"], dict(
            direct=1, exposed_donor=2, missing=1, exact_errors=0, winner_mismatches=0))
        self.assertEqual(len(self.model.calls), 5)
        events = inspect_run(self.root, "unit")["events"]
        self.assertEqual(events[0]["metrics"]["Exposed donors"], 2)
        self.assertEqual(result["status"], "verified")

    def test_twin_byte_mismatch_holds_after_restore(self):
        self.model = ModelFixture(failure=(4, "signed-zero"))
        result = self.run_case(prompts=[PROMPTS[0], "twin", PROMPTS[1]])
        self.assertEqual(result["status"], "held")
        self.assertEqual(result["summary"]["twins"]["exact_errors"], 1)
        self.assertEqual(result["summary"]["twins"]["winner_mismatches"], 0)
        self.assertEqual(self.model.calls, [True, False, True, True, True])

    def test_twin_winner_disagreement_is_counted_and_held(self):
        self.model = ModelFixture(failure=(4, "bad-winner"))
        result = self.run_case(prompts=[PROMPTS[0], "twin", PROMPTS[1]])
        self.assertEqual(result["status"], "held")
        self.assertEqual(result["summary"]["twins"]["winner_mismatches"], 1)
        self.assertEqual(result["summary"]["twins"]["exact_errors"], 1)

    def test_refuse_invalid_inputs_before_forward(self):
        for tokens in ([" AmberPrivate", " AmberPrivate"], ["unknown", TOKENS[0]],
                       ["normalized", TOKENS[1]], [TOKENS[0], TokenFixture.labels[4]]):
            with self.assertRaises(lab.LabError):
                self.run_case(tokens=tokens)
        for prompts in ([], [""], [f"valid-{i}" for i in range(33)], ["x" * 513], ["too long"], ["empty"], ["outside"]):
            with self.assertRaises(lab.LabError):
                self.run_case(prompts=prompts)
        with lab._dedicated(self.model), self.assertRaises(lab.LabError):
            self.run_case()
        with self.assertRaises(lab.LabError):
            self.model.half()
            self.run_case()
        self.assertFalse(self.model.calls)

    def test_cli_offline_flags_and_private_summary_without_transformers(self):
        source = self.folder / "private-local-snapshot"
        source.mkdir()
        config = dict(model_type="qwen2", hidden_size=2, intermediate_size=4,
                      vocab_size=5, num_attention_heads=1, num_hidden_layers=1,
                      max_position_embeddings=64)
        (source / "config.json").write_text(json.dumps(config))
        (source / "tokenizer_config.json").write_text("{}")
        (source / "tokenizer.json").write_text("{}")
        from safetensors.torch import save
        (source / "model.safetensors").write_bytes(save({"fixture": torch.zeros(1)}))
        seen = []

        def loader(result):
            def fake(path, **kwargs):
                self.assertEqual(path, str(source.resolve()))
                self.assertIs(kwargs["local_files_only"], True)
                self.assertIs(kwargs["trust_remote_code"], False)
                seen.append(kwargs)
                return result
            return SimpleNamespace(from_pretrained=fake)

        fake = SimpleNamespace(AutoTokenizer=loader(self.tok), AutoModelForCausalLM=loader((self.model, {})))
        args = ["--model-dir", str(source), "--root", str(self.root),
                "--token", TOKENS[0], "--token", TOKENS[1], "--prompt", PROMPTS[0]]
        output, error = StringIO(), StringIO()
        with patch.dict(sys.modules, transformers=fake), redirect_stdout(output), redirect_stderr(error):
            self.assertEqual(lab.main(args), 0)
            self.assertEqual(len(seen), 2)
            self.assertTrue(seen[1]["use_safetensors"])
            self.assertIs(seen[1]["dtype"], torch.float32)
            self.assertEqual(json.loads(output.getvalue())["status"], "verified")
            (source / "config.json").write_text(json.dumps(dict(config, auto_map={})))
            self.assertEqual(lab.main(args), 2)
            (source / "config.json").write_text(json.dumps(dict(config, hidden_size=10**6)))
            self.assertEqual(lab.main(args), 2)
            self.assertEqual(len(seen), 2)
        for private in [str(source), PROMPTS[0], *TOKENS]:
            self.assertNotIn(private, output.getvalue() + error.getvalue())
