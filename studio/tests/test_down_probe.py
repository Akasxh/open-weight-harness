"""Only tiny randomly initialized local Qwen2 configs and synthetic integer prefixes."""

from contextlib import ExitStack
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from wsp_studio.down_probe import observe


AVAILABLE = all(importlib.util.find_spec(x) is not None for x in ("torch", "transformers"))
if AVAILABLE:
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM


PREFIXES = [[0], [5, 9], [4, 0, 8], [11] * 6, [1, 20, 11, 13], [17], [8, 12] * 32, [3] * 63]


def tiny(tied=True):
    cfg = Qwen2Config(vocab_size=31, hidden_size=32, num_hidden_layers=3, num_attention_heads=4,
                      num_key_value_heads=2, intermediate_size=40, max_position_embeddings=64,
                      attn_implementation="eager", tie_word_embeddings=tied, bos_token_id=1, eos_token_id=2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(115)
        return Qwen2ForCausalLM(cfg).eval()


def snapshot(model):
    def value(t):
        return None if t is None else (id(t), t._version, t.detach().numpy().tobytes())

    return (
        [(p.requires_grad, value(p), value(p.grad)) for p in model.parameters()],
        [value(b) for b in model.buffers()],
        [(m.training, tuple(m._forward_hooks), tuple(m._forward_pre_hooks)) for m in model.modules()],
    )


def unpadded(model):
    """Independent one-row, full-sequence reference for a three-layer toy."""
    inputs, residuals, scores = [], [], []
    with torch.no_grad(), ExitStack() as stack:
        down = model.model.layers[1].mlp.down_proj
        for module, bucket in ((down, inputs), (model.model.norm, residuals)):
            def output_hook(m, args, out, destination=bucket):
                destination.append(args[0][0, -1].detach().numpy().copy())
            stack.callback(module.register_forward_hook(output_hook).remove)
        for prefix in PREFIXES:
            ids = torch.tensor([prefix], dtype=torch.long)
            result = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                           return_dict=True, logits_to_keep=0)
            scores.append(result.logits[0, -1].numpy().copy())
    return dict(inputs=np.stack(inputs), residuals=np.stack(residuals), logits=np.stack(scores))


@unittest.skipUnless(AVAILABLE, "optional torch and transformers dependencies absent")
class DownProbe(unittest.TestCase):
    def setUp(self):
        previous = torch.get_num_threads()
        if previous != 1:
            torch.set_num_threads(1)
            self.addCleanup(torch.set_num_threads, previous)

    def test_reference_and_zero_copy_unembedding(self):
        for tied in (False, True):
            with self.subTest(tied=tied):
                m = tiny(tied)
                m.lm_head.weight.grad = torch.ones_like(m.lm_head.weight)
                m.model.layers[1].mlp.down_proj.weight.requires_grad_(False)
                before = snapshot(m)
                expected = unpadded(m)
                observed = observe(m, PREFIXES, capture=True)
                self.assertEqual(set(observed), {"inputs", "residuals", "logits", "gain",
                                                 "epsilon", "unembedding"})
                for name, values in expected.items():
                    self.assertEqual(observed[name].dtype, np.float32)
                    np.testing.assert_allclose(observed[name], values, atol=1.e-6, rtol=1.e-5)
                self.assertEqual(observed["epsilon"], m.model.norm.variance_epsilon)
                np.testing.assert_array_equal(observed["gain"], m.model.norm.weight.detach().numpy())
                view = observed["unembedding"]
                self.assertEqual(view.ctypes.data, m.lm_head.weight.data_ptr())
                self.assertEqual(view.shape, (31, 32))
                self.assertFalse(view.flags.writeable)
                with self.assertRaises(ValueError):
                    view.setflags(write=True)
                with self.assertRaises(ValueError):
                    view[0, 1] = 2.
                r = observed["residuals"]
                hidden = r * observed["gain"] / np.sqrt((r*r).mean(1, keepdims=True) + observed["epsilon"])
                np.testing.assert_allclose(hidden @ view.T, observed["logits"], atol=1.e-6)
                plain = observe(m, PREFIXES)
                self.assertEqual(set(plain), {"logits"})
                np.testing.assert_array_equal(plain["logits"].view(np.int32), observed["logits"].view(np.int32))
                for key in ("gain", "residuals", "inputs", "logits"):
                    observed[key].fill(1)
                self.assertEqual(snapshot(m), before)

    def test_dispatch_shapes_charges_and_padding(self):
        m = tiny()
        events = []
        original, linear = m.model.forward, torch.nn.Linear.forward

        def backbone(**kwargs):
            self.assertFalse(torch.is_grad_enabled())
            self.assertFalse(kwargs["use_cache"] or kwargs["output_attentions"] or kwargs["output_hidden_states"])
            self.assertTrue(kwargs["return_dict"])
            self.assertEqual(kwargs["input_ids"].shape, (8, 64))
            for i, prefix in enumerate(PREFIXES):
                k = len(prefix)
                self.assertEqual(kwargs["input_ids"][i].tolist(), prefix + [0]*(64-k))
                self.assertEqual(kwargs["attention_mask"][i].tolist(), [1]*k + [0]*(64-k))
                self.assertEqual(kwargs["position_ids"][i].tolist(), list(range(k)) + [0]*(64-k))
            events.append("backbone")
            return original(**kwargs)

        def projection(module, x):
            if module is m.lm_head:
                self.assertFalse(torch.is_grad_enabled())
                self.assertEqual(x.shape, (8, 1, 32))
                self.assertFalse(m.model.layers[1].mlp.down_proj._forward_pre_hooks)
                self.assertFalse(m.model.norm._forward_pre_hooks)
                events.append("lm_head")
            return linear(module, x)

        with patch.object(m.model, "forward", backbone), patch.object(torch.nn.Linear, "forward", projection):
            observe(m, PREFIXES, capture=True, charge=lambda *receipt: events.append(receipt))
        self.assertEqual(events, [("backbone", 8, 512), "backbone", ("lm_head", 8, 8), "lm_head"])

    def test_existing_rank_one_edit_and_restoration(self):
        m = tiny()
        old = observe(m, PREFIXES, capture=True)
        weight = m.model.layers[1].mlp.down_proj.weight
        original = weight.detach().clone()
        try:
            with torch.no_grad():
                weight.add_(torch.outer(torch.linspace(0, 1, 32), torch.linspace(-1, 1, 40)))
            before = snapshot(m)
            with torch.inference_mode():
                now = observe(m, PREFIXES)
            self.assertFalse(np.array_equal(old["logits"], now["logits"]))
            measured = observe(m, PREFIXES, capture=True)
            np.testing.assert_array_equal(measured["inputs"], old["inputs"])
            np.testing.assert_array_equal(measured["logits"], now["logits"])
            self.assertEqual(snapshot(m), before)
        finally:
            with torch.no_grad():
                weight.copy_(original)
        np.testing.assert_array_equal(observe(m, PREFIXES)["logits"], old["logits"])

    def test_cleanup_on_errors_and_repeated_calls(self):
        m = tiny()
        before = snapshot(m)
        for stage in ("backbone", "lm_head"):
            def debit(name, rows, positions):
                if name == stage:
                    raise RuntimeError("declined")
            with self.assertRaisesRegex(RuntimeError, "declined"):
                observe(m, PREFIXES, capture=True, charge=debit)
            self.assertEqual(snapshot(m), before)
        mlp = m.model.layers[1].mlp
        original = mlp.forward

        def twice(x):
            original(x)
            return original(x)

        with patch.object(mlp, "forward", twice), self.assertRaisesRegex(ValueError, "repeated"):
            observe(m, PREFIXES, capture=True)
        with patch.object(m.model, "forward", return_value=SimpleNamespace()), \
                self.assertRaisesRegex(ValueError, "incomplete"):
            observe(m, PREFIXES, capture=True)
        with patch.object(m.model.layers[2].mlp, "forward", side_effect=RuntimeError("broken")), \
                self.assertRaisesRegex(RuntimeError, "broken"):
            observe(m, PREFIXES, capture=True)
        self.assertEqual(snapshot(m), before)

    def test_invalid_inputs_and_configuration_rejected_before_use(self):
        m = tiny()
        charge = Mock()
        for rows in (PREFIXES[:7], PREFIXES + [[4]], tuple(PREFIXES),
                     *([item] + PREFIXES[1:] for item in ([], [1]*65, [True], [31], [-1], [0.]))):
            with self.assertRaises(ValueError):
                observe(m, rows, charge=charge)
        with self.assertRaises(ValueError):
            observe(m, PREFIXES, capture=1, charge=charge)
        handle = m.model.norm.register_forward_hook(lambda *args: None)
        try:
            with self.assertRaises(ValueError):
                observe(m, PREFIXES, charge=charge)
            self.assertIn(handle.id, m.model.norm._forward_hooks)
        finally:
            handle.remove()
        with self.assertRaises(ValueError):
            observe(m.train(), PREFIXES, charge=charge)
        m.eval().config._attn_implementation = "sdpa"
        with self.assertRaises(ValueError):
            observe(m, PREFIXES, charge=charge)
        charge.assert_not_called()

    def test_state_and_input_drift(self):
        m = tiny()
        original = m.model.forward

        def mutate(**kwargs):
            kwargs["input_ids"].zero_()
            return original(**kwargs)

        with patch.object(m.model, "forward", mutate), self.assertRaisesRegex(ValueError, "mutated"):
            observe(m, PREFIXES, capture=True)

        def touch(stage, n, slots):
            if stage == "lm_head":
                m.model.norm.weight.add_(0.)

        with self.assertRaisesRegex(RuntimeError, "state changed"):
            observe(m, PREFIXES, capture=True, charge=touch)
        self.assertFalse(m.model.norm._forward_pre_hooks)
        with torch.no_grad():
            m.model.norm.weight[0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            observe(m, PREFIXES, capture=True)


if __name__ == "__main__":
    unittest.main()
