"""Synthetic tiny eager decoder configs only. Never load checkpoints, text or a tokenizer."""

from contextlib import ExitStack
import importlib.util
import json
import unittest
from unittest.mock import patch

import numpy as np

from wsp_studio.head_probe import layout, probe, projection_path


AVAILABLE = all(importlib.util.find_spec(x) is not None for x in ("torch", "transformers"))
if AVAILABLE:
    import torch
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, Qwen2Config, Qwen2ForCausalLM


ROWS = [
    {"tokens": [4, 7, 3, 9, 6, 11], "target": 3, "source": 2},
    {"tokens": [17], "target": 7, "source": None},
    {"tokens": [0, 11, 3], "target": 0, "source": 0},
    {"tokens": [5, 9] * 32, "target": 9, "source": 61},
]


def tiny(architecture):
    cfg = dict(vocab_size=31, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
               intermediate_size=40, max_position_embeddings=64, attn_implementation="eager",
               bos_token_id=1, eos_token_id=2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(501)
        if architecture == "gpt_neox":
            return GPTNeoXForCausalLM(GPTNeoXConfig(**cfg)).eval()
        return Qwen2ForCausalLM(Qwen2Config(**cfg, num_key_value_heads=2,
                                           tie_word_embeddings=True)).eval()


def snapshot(model):
    def tensor(t):
        return None if t is None else (id(t), t._version, t.detach().numpy().tobytes())

    return (
        [(key, p.requires_grad, tensor(p), tensor(p.grad)) for key, p in model.named_parameters()],
        [(key, tensor(b)) for key, b in model.named_buffers()],
        [(m.training, tuple(m._forward_hooks), tuple(m._forward_pre_hooks), "forward" in vars(m))
         for m in model.modules()],
    )


def reference(model, row):
    """Unpadded single row with all weights trainable and full-sequence LM output."""
    acts, attns, norms = [], [], []
    with ExitStack() as stack:
        for layer in range(2):
            if model.config.model_type == "gpt_neox":
                attn = model.gpt_neox.layers[layer].attention
                proj = attn.dense
            else:
                attn = model.model.layers[layer].self_attn
                proj = attn.o_proj
            stack.callback(proj.register_forward_pre_hook(lambda m, args: acts.append(args[0])).remove)
            stack.callback(attn.register_forward_hook(lambda m, args, out: attns.append(out[1])).remove)
            w = proj.weight.detach().numpy().astype(np.float64)
            norms.append([np.linalg.norm(w[:, h:h+8]) for h in range(0, 32, 8)])
        ids = torch.tensor([row["tokens"]], dtype=torch.long)
        output = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                       output_attentions=False, return_dict=True)
    logits = output.logits[0, -1].double()
    score = logits.log_softmax(0)[row["target"]]
    grads = torch.autograd.grad(score, acts)
    per_time = np.stack([
        (a.detach().numpy().astype(float) * g.detach().numpy()).reshape(-1, 4, 8).sum(-1)
        for a, g in zip(acts, grads, strict=True)
    ])
    energy = np.stack([np.linalg.norm(x.detach().numpy().astype(float).reshape(-1, 4, 8), axis=(0, 2))
                       for x in acts])
    source = row["source"]
    attention = None if source is None else np.stack(
        [a[0, :, -1, source].detach().numpy() for a in attns])
    return (score.item(), logits.argmax().item(), per_time, energy, attention, norms)


class Paths(unittest.TestCase):
    def test_projection_modules(self):
        self.assertEqual(projection_path("gpt_neox", 1), "gpt_neox.layers.1.attention.dense")
        self.assertEqual(projection_path("qwen2", 2), "model.layers.2.self_attn.o_proj")
        for args in (("other", 1), ("qwen2", True), ("gpt_neox", -1)):
            with self.assertRaises(ValueError):
                projection_path(*args)


@unittest.skipUnless(AVAILABLE, "optional PyTorch and Transformers dependencies absent")
class Probe(unittest.TestCase):
    def setUp(self):
        previous = torch.get_num_threads()
        if previous != 1:
            torch.set_num_threads(1)
            self.addCleanup(torch.set_num_threads, previous)

    def test_unpadded_autograd_reference_and_gqa(self):
        for arch in ("gpt_neox", "qwen2"):
            m = tiny(arch)
            self.assertEqual(layout(m), dict(architecture=arch, layers=2, query_heads=4, head_dim=8, vocab=31))
            report = probe(m, ROWS, gradients=True)
            self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
            for i, (row, actual) in enumerate(zip(ROWS, report["rows"], strict=True)):
                with self.subTest(architecture=arch, row=i):
                    expected, top, per_time, norm, source, weights = reference(m, row)
                    self.assertAlmostEqual(actual["logp"], expected, delta=1e-6)
                    self.assertEqual(actual["top1"], top)
                    np.testing.assert_allclose(actual["activation_norm"], norm, rtol=1e-5, atol=1e-7)
                    np.testing.assert_allclose(actual["grad_activation"], per_time.sum(axis=1),
                                               rtol=2e-5, atol=1e-7)
                    np.testing.assert_allclose(report["weight_norm"], weights, rtol=1e-12)
                    if source is None:
                        self.assertIsNone(actual["source_attention"])
                    else:
                        np.testing.assert_allclose(actual["source_attention"], source, rtol=1e-5)
                    if i == 0:
                        # Earlier tokens matter through later attention blocks.
                        self.assertGreater(abs(per_time[0, :-1].sum(axis=0)).max(), 1e-5)

    def test_signed_derivative_against_output_columns(self):
        eps = 1 / 256
        for arch in ("gpt_neox", "qwen2"):
            m = tiny(arch)
            baseline = probe(m, ROWS[:2], gradients=True)
            for layer, h in ((0, 1), (1, 3)):
                weight = m.get_submodule(projection_path(arch, layer)).weight
                block = weight[:, 8*h:8*h+8]
                original = block.detach().clone()
                try:
                    scores = []
                    with torch.no_grad():
                        for gain in (1 + eps, 1 - eps):
                            block.copy_(original * gain)
                            scores.append(np.array([r["logp"] for r in probe(m, ROWS[:2])["rows"]]))
                finally:
                    with torch.no_grad():
                        block.copy_(original)
                local = [r["grad_activation"][layer][h] for r in baseline["rows"]]
                np.testing.assert_allclose((scores[0] - scores[1]) / (2 * eps), local,
                                           atol=1.5e-5, rtol=1.e-3)

    def test_single_pass_charging_exact_layout_and_prior_gradients(self):
        m = tiny("qwen2")
        params = list(m.parameters())
        params[0].grad = torch.ones_like(params[0])
        params[2].requires_grad_(False)
        before = snapshot(m)
        events, dispatch = [], []
        old_linear, old_backbone = torch.nn.Linear.forward, m.model.forward

        def linear(module, x):
            if module is m.lm_head:
                dispatch.append(("lm_head", tuple(x.shape)))
            return old_linear(module, x)

        def backbone(**kw):
            self.assertIs(kw["use_cache"], False)
            self.assertIs(kw["output_attentions"], False)
            self.assertEqual(kw["input_ids"].shape, (4, 64))
            for i, row in enumerate(ROWS):
                k = len(row["tokens"])
                self.assertEqual(kw["input_ids"][i].tolist(), row["tokens"] + [0] * (64-k))
                self.assertEqual(kw["attention_mask"][i].tolist(), [1]*k + [0]*(64-k))
                self.assertEqual(kw["position_ids"][i].tolist(), list(range(k)) + [0]*(64-k))
            dispatch.append(("backbone", tuple(kw["input_ids"].shape)))
            return old_backbone(**kw)

        def charge(*event):
            self.assertFalse(any(p.requires_grad for p in params))
            events.append(event)

        with torch.inference_mode(), patch.object(torch.nn.Linear, "forward", linear), \
                patch.object(m.model, "forward", backbone), \
                patch.object(torch.autograd, "grad", wraps=torch.autograd.grad) as reverse:
            result = probe(m, ROWS, gradients=True, charge=charge)
            reverse.assert_called_once()
        self.assertEqual(events, [("backbone", 4, 256), ("lm_head", 4, 4), ("reverse", 4, 256)])
        self.assertEqual(dispatch, [("backbone", (4, 64)), ("lm_head", (4, 1, 32))])
        self.assertEqual(snapshot(m), before)
        events.clear()
        plain = probe(m, ROWS, charge=charge)
        self.assertEqual(events, [("backbone", 4, 256), ("lm_head", 4, 4)])
        self.assertEqual(plain, dict(rows=[dict(logp=r["logp"], top1=r["top1"]) for r in result["rows"]]))
        self.assertEqual(snapshot(m), before)

    def test_exceptions_remove_hooks_and_restore_flags(self):
        for arch in ("gpt_neox", "qwen2"):
            m = tiny(arch)
            params = list(m.parameters())
            params[0].requires_grad_(False)
            params[1].grad = torch.ones_like(params[1])
            before = snapshot(m)
            for stage in ("backbone", "lm_head", "reverse"):
                events = []

                def reject(which, n, slots):
                    events.append(which)
                    if which == stage:
                        raise RuntimeError("declined")

                with self.assertRaisesRegex(RuntimeError, "declined"):
                    probe(m, ROWS[:1], gradients=True, charge=reject)
                self.assertEqual(events[-1], stage)
                self.assertEqual(snapshot(m), before)
            with patch.object(torch.autograd, "grad", side_effect=RuntimeError("reverse failed")):
                with self.assertRaisesRegex(RuntimeError, "reverse failed"):
                    probe(m, ROWS[:1], gradients=True)
            self.assertEqual(snapshot(m), before)
            attention = m.get_submodule(projection_path(arch, 1).rsplit(".", 1)[0])
            with patch.object(attention, "forward", side_effect=RuntimeError("attention failed")):
                with self.assertRaisesRegex(RuntimeError, "attention failed"):
                    probe(m, ROWS[:1], gradients=True)
            self.assertEqual(snapshot(m), before)
            probe(m, ROWS[:1], gradients=True)
            self.assertEqual(snapshot(m), before)

    def test_reject_repeated_projection_and_malformed_attention(self):
        m = tiny("qwen2")
        attn = m.model.layers[0].self_attn
        original = attn.forward
        before = snapshot(m)

        def repeat(*a, **kw):
            original(*a, **kw)
            return original(*a, **kw)

        def missing(*a, **kw):
            output, weights = original(*a, **kw)
            return output, weights[:, :2]

        for bad in (repeat, missing):
            with patch.object(attn, "forward", bad):
                with self.assertRaises(ValueError):
                    probe(m, ROWS[:1], gradients=True)
            self.assertEqual(snapshot(m), before)

    def test_invalid_requests_dispatch_nothing(self):
        m = tiny("gpt_neox")
        events = []
        before = snapshot(m)
        invalid = [[], ROWS * 2, [{}], [dict(ROWS[0], extra=1)]]
        for field, values in {"tokens": ([], [9]*65, [True], [-1], [31]), "source": (-1, 5, True),
                              "target": (31, -1, 0., False)}.items():
            invalid.extend([[{**ROWS[0], field: item}] for item in values])
        for rows in invalid:
            with self.assertRaises(ValueError):
                probe(m, rows, gradients=True, charge=lambda *x: events.append(x))
        with self.assertRaises(ValueError):
            probe(m, ROWS, gradients=1)
        self.assertFalse(events)
        self.assertEqual(snapshot(m), before)
        with self.assertRaises(ValueError):
            layout(m.train())
        m.eval()
        handle = m.register_forward_hook(lambda *args: None)
        try:
            with self.assertRaises(ValueError):
                probe(m, ROWS)
        finally:
            handle.remove()
        m.config._attn_implementation = "sdpa"
        with self.assertRaises(ValueError):
            layout(m)


if __name__ == "__main__":
    unittest.main()
