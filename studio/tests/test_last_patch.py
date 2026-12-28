"""Small randomly initialized CPU Qwen2 blocks only. No checkpoint or task access."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from wsp_studio import last_patch, rank_patch
from wsp_studio.record import canonical, parse


def state(model):
    return {name: t.detach().numpy().tobytes() for name, t in model.state_dict().items()}


class LastPatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
            from transformers import Qwen2Config, Qwen2ForCausalLM
        except ImportError as exc:
            raise unittest.SkipTest("optional torch and transformers required") from exc
        cls.torch, cls.config, cls.decoder = torch, Qwen2Config, Qwen2ForCausalLM

    def tiny(self, layers=3):
        cfg = self.config(hidden_size=16, intermediate_size=32, num_hidden_layers=layers,
                          num_attention_heads=4, num_key_value_heads=2, vocab_size=41,
                          max_position_embeddings=64, attn_implementation="eager",
                          tie_word_embeddings=True)
        with self.torch.random.fork_rng(devices=[]):
            self.torch.manual_seed(317)
            return self.decoder(cfg).eval()

    def setUp(self):
        self.m = self.tiny()
        self.name = "model.layers.2.mlp.down_proj.weight"
        self.w = self.m.get_parameter(self.name)
        self.d = np.linspace(-.4, .2, 16, dtype=np.float32)
        self.k = np.linspace(-.2, .6, 32, dtype=np.float32)
        self.k[0] = 0

    def test_exact_last_only_cold_replay_and_inverse(self):
        fresh = self.tiny()
        with self.torch.no_grad():
            for m in (self.m, fresh):
                m.get_parameter(self.name)[0, 0] = -0.0
        before = state(self.m)
        receipt = last_patch.spec(self.m, self.d, self.k)
        self.assertEqual(receipt["layer"], 2)
        self.assertEqual(receipt["site"], self.name)
        self.assertEqual(receipt["change"]["name"], self.name)
        self.assertEqual(receipt["parent"], sha256(before[self.name]).hexdigest())
        expected = self.w.detach().numpy().copy()
        expected[:, 1:] += np.outer(self.d, self.k[1:])
        self.assertEqual(sha256(expected).hexdigest(), receipt["result"])
        self.assertEqual(before, state(self.m))
        with TemporaryDirectory() as root:
            path = Path(root) / "last.bin"
            with self.torch.inference_mode():
                with last_patch.installed(self.m, self.d, self.k, expected=receipt) as patch:
                    self.assertIs(type(patch), rank_patch.RankPatch)
                    self.assertIs(self.w, self.m.get_parameter(self.name))
                    after = state(self.m)
                    self.assertEqual({k for k in after if after[k] != before[k]}, {self.name})
                    self.assertEqual(after[self.name], expected.tobytes())
                    self.assertEqual(patch.save(path), receipt)
            self.assertEqual(before, state(self.m))
            self.assertIs(self.w, self.m.get_parameter(self.name))
            stored = rank_patch.RankPatch.load(path, expected=receipt)
            with last_patch.branch(fresh, stored) as replay:
                self.assertIs(replay, stored)
                self.assertEqual(after, state(fresh))
            self.assertEqual(before, state(fresh))

    def test_cross_layer_mismatch_even_when_weight_bytes_match(self):
        with self.torch.no_grad():
            self.m.model.layers[-2].mlp.down_proj.weight.copy_(self.w)
        with rank_patch.installed(self.m, self.d, self.k) as earlier:
            pass
        with last_patch.installed(self.m, self.d, self.k) as final:
            pass
        for field in ("parent", "result"):
            self.assertEqual(earlier.receipt[field], final.receipt[field])
        self.assertNotEqual(earlier.receipt["patch_sha256"], final.receipt["patch_sha256"])
        before = state(self.m)
        versions = [p._version for p in self.m.parameters()]
        for branch in (last_patch.branch(self.m, earlier), final.branch(self.m),
                       last_patch.installed(self.m, self.d, self.k, expected=earlier.receipt),
                       rank_patch.installed(self.m, self.d, self.k, expected=final.receipt)):
            with self.assertRaises(ValueError):
                with branch:
                    self.fail("cross-layer patch accepted")
        self.assertEqual(versions, [p._version for p in self.m.parameters()])
        self.assertEqual(before, state(self.m))

    def test_stale_unedited_column_and_forged_receipt(self):
        with last_patch.installed(self.m, self.d, self.k) as patch:
            pass
        header = parse(patch._header)
        header["change"]["changed"] = 1
        forged = rank_patch.RankPatch(canonical(header), patch._vectors)
        version = self.w._version
        with self.assertRaises(ValueError):
            with last_patch.branch(self.m, forged):
                self.fail("unverified metrics accepted")
        self.assertEqual(self.w._version, version)
        self.w.detach().numpy()[0, 0] += 1
        stale = state(self.m)
        with self.assertRaises(ValueError):
            with last_patch.branch(self.m, patch):
                self.fail("stale parent accepted")
        self.assertEqual(stale, state(self.m))
        self.assertEqual(self.w._version, version)

    def test_hooks_ties_and_malformed_site(self):
        def reject():
            with self.assertRaises(ValueError):
                last_patch.spec(self.m, self.d, self.k)

        hook = self.m.model.layers[-1].mlp.register_forward_pre_hook(lambda *args: None)
        reject()
        hook.remove()
        hook = self.w.register_hook(lambda grad: grad)
        reject()
        hook.remove()
        self.m.register_buffer("overlap", self.w.detach()[0, :])
        reject()
        self.m = self.tiny()
        self.m.model.layers[-1].mlp.down_proj = self.torch.nn.Linear(16, 32, bias=False)
        reject()
        self.m = self.tiny()
        self.m.config.num_hidden_layers = 2
        reject()
        self.m = self.tiny().train()
        reject()

    def test_rollback_on_exception_and_rejection_of_nested_edits(self):
        before = state(self.m)
        with self.assertRaisesRegex(LookupError, "body"):
            with last_patch.installed(self.m, self.d, self.k):
                with self.assertRaises(ValueError):
                    with rank_patch.installed(self.m, self.d, self.k):
                        self.fail("overlapping model scopes")
                raise LookupError("body")
        self.assertEqual(state(self.m), before)
        self.assertIs(self.w, self.m.get_parameter(self.name))

    def test_adversarial_mutation_invalidates_branch_but_restores_owned_bytes(self):
        before = state(self.m)
        with self.assertRaisesRegex(RuntimeError, "discard"):
            with last_patch.installed(self.m, self.d, self.k):
                self.w.detach().numpy()[1, 1] += 1
        self.assertEqual(state(self.m), before)
        replacement = self.torch.nn.Parameter(self.torch.zeros_like(self.w))
        with self.assertRaisesRegex(RuntimeError, "discard"):
            with last_patch.installed(self.m, self.d, self.k):
                self.m.model.layers[-1].mlp.down_proj.weight = replacement
        self.assertEqual(self.w.detach().numpy().tobytes(), before[self.name])
        self.assertIs(self.m.get_parameter(self.name), replacement)

    def test_checked_factors_and_one_layer_decoder(self):
        one = self.tiny(layers=1)
        valid = last_patch.spec(one, self.d, self.k)
        self.assertEqual(valid["layer"], 0)
        with last_patch.installed(one, self.d, self.k, expected=valid["patch_sha256"]):
            pass
        for d, k in ((self.k, self.d), (self.d.astype(float), self.k),
                     (self.d, self.k[:, None]), (self.d, self.k * np.nan)):
            with self.assertRaises(ValueError):
                last_patch.spec(self.m, d, k)


if __name__ == "__main__":
    unittest.main()
