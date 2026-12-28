"""Only random CPU Qwen2 fixtures. No pretrained weights, tokenizer or task inputs."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from wsp_studio import rank_patch
from wsp_studio.record import Run, canonical, parse


def _sha(raw):
    return sha256(raw).hexdigest()


def _state(model):
    return {k: v.detach().numpy().tobytes() for k, v in model.state_dict().items()}


def _repack(header, factors):
    body = canonical(header) + b"\n" + factors
    return body + sha256(body).digest()


class ArithmeticTests(unittest.TestCase):
    def test_row_blocks_and_actual_rounded_change(self):
        rng = np.random.default_rng(51)
        old = rng.normal(size=(1025, 257)).astype(np.float32)
        d = rng.normal(size=old.shape[0]).astype(np.float32)
        k = rng.normal(size=old.shape[1]).astype(np.float32)
        k[0] = 0
        old[:, 0] = -0.0
        expected = old.copy()
        expected[:, 1:] += np.outer(d, k[1:])
        delta = expected.astype(float) - old
        for materialize in (False, True):
            result, digest, metrics = rank_patch._measure(old, d, k, materialize=materialize)
            self.assertEqual(digest, _sha(expected))
            if materialize:
                self.assertEqual(result.tobytes(), expected.tobytes())
            else:
                self.assertIsNone(result)
            self.assertEqual(metrics["changed"], np.count_nonzero(delta))
            self.assertEqual(metrics["max_abs"], np.abs(delta).max())
            self.assertAlmostEqual(metrics["l2"], np.linalg.norm(delta), places=10)
            self.assertAlmostEqual(metrics["relative"], np.linalg.norm(delta) / np.linalg.norm(old.astype(float)))


class RankPatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
            from transformers import Qwen2Config, Qwen2ForCausalLM
        except ImportError as exc:
            raise unittest.SkipTest("optional torch and transformers required") from exc
        cls.torch, cls.config, cls.model_class = torch, Qwen2Config, Qwen2ForCausalLM

    def tiny(self, **kwargs):
        options = dict(vocab_size=41, hidden_size=16, intermediate_size=32, num_hidden_layers=3,
                       num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32,
                       attn_implementation="eager", tie_word_embeddings=True)
        with self.torch.random.fork_rng(devices=[]):
            self.torch.manual_seed(31)
            return self.model_class(self.config(**(options | kwargs))).eval()

    def setUp(self):
        self.model = self.tiny()
        self.d = np.linspace(-.3, .15, 16, dtype=np.float32)
        self.k = np.linspace(-.2, .45, 32, dtype=np.float32)
        self.k[0] = 0
        self.name = "model.layers.1.mlp.down_proj.weight"

    def test_checked_branch_and_studio_change(self):
        w = self.model.get_parameter(self.name)
        with self.torch.no_grad():
            w[0, 0] = -0.0
        original = _state(self.model)
        parent = w.detach().numpy().copy()
        candidate = parent.copy()
        candidate[:, 1:] += np.outer(self.d, self.k[1:])
        receipt = rank_patch.spec(self.model, self.d, self.k)
        self.assertEqual(_state(self.model), original)
        self.assertEqual(receipt["parent"], _sha(parent))
        self.assertEqual(receipt["result"], _sha(candidate))
        self.assertEqual(receipt["site"], self.name)
        self.assertEqual(receipt["change"]["name"], self.name)
        self.assertEqual(receipt["change"]["changed"], np.count_nonzero(candidate != parent))
        self.assertEqual(receipt["d_sha256"], _sha(self.d))
        self.assertEqual(receipt["k_sha256"], _sha(self.k))
        with self.torch.inference_mode():
            with rank_patch.installed(self.model, self.d, self.k, expected=receipt) as patch:
                self.assertIs(w, self.model.get_parameter(self.name))
                changed = _state(self.model)
                self.assertEqual({k for k in changed if changed[k] != original[k]}, {self.name})
                self.assertEqual(changed[self.name], candidate.tobytes())
                self.assertEqual(patch.receipt, receipt)
                with TemporaryDirectory() as root:
                    with Run(root, task="rank", title="Synthetic patch", model="Tiny",
                             actor="Script", kind="Instrumented", goal="Check the change schema") as view:
                        view.emit("edit", "Rank one", changes=[receipt["change"]])
        self.assertIs(w, self.model.get_parameter(self.name))
        self.assertEqual(_state(self.model), original)

    def test_durable_vectors_and_exact_recovery_after_roundoff(self):
        original = _state(self.model)
        fresh = self.tiny()
        with TemporaryDirectory() as root:
            path = Path(root) / "rank.bin"
            d = np.full(16, 2**24, dtype=np.float32)
            k = np.ones(32, dtype=np.float32)
            with rank_patch.installed(self.model, d, k) as patch:
                changed = _state(self.model)
                d.fill(0)
                k.fill(0)
                saved = patch.save(path)
                self.assertEqual(saved["patch_sha256"], _sha(path.read_bytes()))
                self.assertLess(path.stat().st_size, len(original[self.name]))
                with self.assertRaises(FileExistsError):
                    patch.save(path)
            self.assertEqual(_state(self.model), original)
            cold = rank_patch.RankPatch.load(path, expected=saved)
            self.assertEqual(cold, rank_patch.RankPatch.load(path, expected=saved["patch_sha256"]))
            with cold.branch(fresh) as live:
                self.assertEqual(live.receipt, saved)
                self.assertEqual(_state(fresh), changed)
                restored_by_subtraction = fresh.get_parameter(self.name).detach().numpy() - np.float32(2**24)
                self.assertNotEqual(restored_by_subtraction.tobytes(), original[self.name])
            self.assertEqual(_state(fresh), original)

    def test_stale_bindings_never_install(self):
        receipt = rank_patch.spec(self.model, self.d, self.k)
        original = _state(self.model)
        with self.assertRaises(ValueError):
            with rank_patch.installed(self.model, -self.d, self.k, expected=receipt):
                self.fail("stale vector accepted")
        self.assertEqual(original, _state(self.model))
        with rank_patch.installed(self.model, self.d, self.k) as patch:
            pass
        with self.torch.no_grad():
            self.model.get_parameter(self.name)[0, 0] += .5
        stale = _state(self.model)
        with self.assertRaises(ValueError):
            with patch.branch(self.model):
                self.fail("stale model accepted")
        self.assertEqual(stale, _state(self.model))

    def test_reject_corruption_even_with_recomputed_archive_checksum(self):
        with TemporaryDirectory() as root:
            source = Path(root) / "rank.bin"
            with rank_patch.installed(self.model, self.d, self.k) as patch:
                receipt = patch.save(source)
            raw = source.read_bytes()
            manifest, data = raw[:-32].split(b"\n", 1)
            fields = parse(manifest)
            for i, bad in enumerate((raw[:-1], raw + b"\0", _repack(fields, data[:-4]),
                                     _repack(fields, data + b"\0" * 4),
                                     _repack(fields, bytes([data[0] ^ 1]) + data[1:]),
                                     _repack(dict(fields, shape=[32, 16]), data),
                                     _repack(dict(fields, site="lm_head.weight"), data))):
                path = Path(root) / f"invalid-{i}"
                path.write_bytes(bad)
                with self.assertRaises(ValueError):
                    rank_patch.RankPatch.load(path)
            with self.assertRaises(ValueError):
                rank_patch.RankPatch.load(source, expected="0" * 64)
            fields["change"]["changed"] = 1
            fake = Path(root) / "bad-metrics"
            fake.write_bytes(_repack(fields, data))
            with self.assertRaises(ValueError):
                rank_patch.RankPatch.load(fake, expected=receipt)
            with self.assertRaises(ValueError):
                with rank_patch.RankPatch.load(fake).branch(self.model):
                    self.fail("forged metrics accepted")

    def test_caller_exceptions_nested_edits_and_dirty_branch(self):
        original = _state(self.model)
        with self.assertRaisesRegex(LookupError, "caller"):
            with rank_patch.installed(self.model, self.d, self.k) as patch:
                with self.assertRaises(ValueError):
                    with rank_patch.installed(self.model, self.d, self.k):
                        self.fail("nested installation accepted")
                raise LookupError("caller")
        self.assertEqual(original, _state(self.model))
        with self.assertRaisesRegex(RuntimeError, "discard"):
            with patch.branch(self.model):
                self.model.get_parameter(self.name).detach().numpy()[0, 0] += 1
        self.assertEqual(original, _state(self.model))

    def test_known_bad_sites_and_active_hooks(self):
        for model in (self.tiny(num_hidden_layers=1), self.tiny().train(),
                      self.tiny(attn_implementation="sdpa"), self.tiny().half()):
            with self.assertRaises(ValueError):
                rank_patch.spec(model, self.d, self.k)
        w = self.model.get_parameter(self.name)
        handle = w.register_hook(lambda grad: grad)
        with self.assertRaises(ValueError):
            rank_patch.spec(self.model, self.d, self.k)
        handle.remove()
        handle = self.model.model.layers[0].register_forward_hook(lambda *args: None)
        with self.assertRaises(ValueError):
            rank_patch.spec(self.model, self.d, self.k)
        handle.remove()
        self.model.register_buffer("overlap", w.detach()[:, 0])
        with self.assertRaises(ValueError):
            rank_patch.spec(self.model, self.d, self.k)
        malformed = self.tiny()
        malformed.model.layers[1].mlp.down_proj = self.torch.nn.Linear(32, 8, bias=False)
        with self.assertRaises(ValueError):
            rank_patch.spec(malformed, self.d, self.k)

    def test_invalid_factors_nonfinite_weights_and_no_op(self):
        original = _state(self.model)
        for d, k in ((self.d[:-1], self.k), (self.d[:, None], self.k), (self.d, self.k.astype(float)),
                     (self.d.tolist(), self.k), (self.d * np.nan, self.k),
                     (self.d, np.zeros_like(self.k)), (self.d * 1e30, self.k * 1e30),
                     (self.d * 1e-30, self.k * 1e-30)):
            with self.assertRaises(ValueError):
                rank_patch.spec(self.model, d, k)
        self.assertEqual(original, _state(self.model))
        with self.torch.no_grad():
            self.model.get_parameter(self.name)[0, 0] = float("inf")
        with self.assertRaises(ValueError):
            rank_patch.spec(self.model, self.d, self.k)


if __name__ == "__main__":
    unittest.main()
