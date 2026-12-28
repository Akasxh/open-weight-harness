"""Random miniature Hugging Face modules only. No pretrained data or model downloads."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from wsp_studio.head_edit import HeadPatch, ablated, spec

try:
    import torch
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, Qwen2Config, Qwen2ForCausalLM
except ImportError:
    torch = None


def tiny(architecture="qwen2", **overrides):
    options = dict(num_hidden_layers=2, vocab_size=37, intermediate_size=48, max_position_embeddings=32,
                   attn_implementation="eager", tie_word_embeddings=True)
    if architecture == "qwen2":
        # Qwen2.5-style grouped query layout, reduced head width.
        options.update(hidden_size=56, num_attention_heads=14, num_key_value_heads=2)
        constructor, config = Qwen2ForCausalLM, Qwen2Config
    else:
        options.update(hidden_size=32, num_attention_heads=4, rotary_pct=0.5)
        constructor, config = GPTNeoXForCausalLM, GPTNeoXConfig
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(731)
        return constructor(config(**(options | overrides))).eval()


def state(model):
    return {name: value.detach().numpy().tobytes() for name, value in model.state_dict().items()}


@unittest.skipIf(torch is None, "optional torch and transformers required")
class HeadEditTests(unittest.TestCase):
    def test_two_architectures_match_zeroing_only_the_query_input(self):
        for arch, query, kv, width in (("gpt_neox", 4, 4, 8), ("qwen2", 14, 2, 4)):
            with self.subTest(arch=arch):
                m = tiny(arch)
                before = state(m)
                r = spec(m, 1, query - 1)
                self.assertEqual((r["query_heads"], r["kv_heads"], r["head_dim"]), (query, kv, width))
                self.assertEqual((r["start"], r["stop"]), ((query - 1) * width, query * width))
                self.assertEqual(r["parent"], sha256(before[r["site"]]).hexdigest())
                self.assertEqual(before, state(m))
                out = m.get_submodule(r["site"].removesuffix(".weight"))
                w = out.weight
                x = torch.arange(2 * query * width, dtype=torch.float32).reshape(2, -1) / 37
                masked = x.clone()
                masked[:, -width:] = 0
                expected = torch.nn.functional.linear(masked, w.detach(), out.bias)
                with ablated(m, 1, query - 1, expected=r) as patch:
                    self.assertEqual(patch.receipt, r)
                    self.assertIs(out.weight, w)
                    self.assertEqual(torch.count_nonzero(w[:, -width:]).item(), 0)
                    torch.testing.assert_close(out(x), expected, atol=0, rtol=0)
                    after = state(m)
                    self.assertEqual({k for k in after if after[k] != before[k]}, {r["site"]})
                    self.assertEqual(sha256(after[r["site"]]).hexdigest(), r["result"])
                self.assertEqual(before, state(m))
                self.assertIs(out.weight, w)

    def test_rectangular_qwen_and_tied_embeddings(self):
        model = tiny(head_dim=8)
        self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
        r = spec(model, 0, 11)
        self.assertEqual(r["shape"], [56, 112])
        self.assertEqual((r["start"], r["stop"]), (88, 96))
        original = model.get_parameter(r["site"]).detach().clone()
        with ablated(model, 0, 11, expected=r["parent"]):
            current = model.get_parameter(r["site"])
            expected = original.clone()
            expected[:, 88:96] = 0
            self.assertTrue(torch.equal(current, expected))

    def test_durable_replay_reversal_and_signed_zero(self):
        a, b = tiny(), tiny()
        for model in (a, b):
            with torch.no_grad():
                model.model.layers[0].self_attn.o_proj.weight[0, 4] = -0.0
        original = state(a)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "one.head"
            with ablated(a, 0, 1) as patch:
                receipt = patch.save(path)
                changed = state(a)
                self.assertEqual(receipt["changed"], 56 * 4 - 1)
                self.assertEqual(receipt["patch_sha256"], sha256(path.read_bytes()).hexdigest())
                self.assertLess(path.stat().st_size, len(original[receipt["site"]]))
                with self.assertRaises(FileExistsError):
                    patch.save(path)
            self.assertEqual(state(a), original)
            loaded = HeadPatch.load(path, expected=receipt["patch_sha256"])
            self.assertEqual(HeadPatch.load(path, expected=receipt), loaded)
            self.assertEqual(loaded.apply(b), receipt["result"])
            self.assertEqual(state(b), changed)
            with self.assertRaises(ValueError):
                loaded.apply(b)
            self.assertEqual(loaded.revert(b), receipt["parent"])
            self.assertEqual(state(b), original)
            with self.assertRaises(ValueError):
                loaded.revert(b)
            with loaded.branch(b):
                self.assertEqual(state(b), changed)
            self.assertEqual(state(b), original)
            with self.assertRaises(ValueError):
                HeadPatch.load(path, expected="0" * 64)
            corrupt = Path(temp) / "corrupt.head"
            corrupt.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                HeadPatch.load(corrupt)

    def test_nested_same_projection_and_failed_body_restore_exactly(self):
        model = tiny()
        original = state(model)
        stale = spec(model, 0, 2)
        with self.assertRaisesRegex(LookupError, "outer failure"):
            with ablated(model, 0, 1):
                outer = state(model)
                with self.assertRaises(ValueError):
                    with ablated(model, 0, 2, expected=stale):
                        self.fail("stale precondition accepted")
                with self.assertRaises(ValueError):
                    with ablated(model, 0, 1):
                        self.fail("already zero")
                with self.assertRaisesRegex(LookupError, "inner failure"):
                    with ablated(model, 0, 2):
                        self.assertNotEqual(state(model), outer)
                        raise LookupError("inner failure")
                self.assertEqual(state(model), outer)
                raise LookupError("outer failure")
        self.assertEqual(state(model), original)

    def test_reject_stale_unselected_columns_and_damaged_child(self):
        model = tiny()
        with ablated(model, 0, 1) as patch:
            pass
        weight = model.model.layers[0].self_attn.o_proj.weight
        with torch.no_grad():
            weight[1, 0] += 1
        stale = state(model)
        with self.assertRaises(ValueError):
            patch.apply(model)
        self.assertEqual(state(model), stale)
        model = tiny()
        patch.apply(model)
        with torch.no_grad():
            model.model.layers[0].self_attn.o_proj.weight[1, 0] += 1
        damaged = state(model)
        with self.assertRaises(ValueError):
            patch.revert(model)
        self.assertEqual(state(model), damaged)

    def test_dirty_scope_raises_even_after_restoration(self):
        model = tiny()
        original = state(model)
        with self.assertRaises(RuntimeError):
            with ablated(model, 0, 3):
                model.model.layers[0].self_attn.o_proj.weight[0, 0] += 1
        self.assertEqual(state(model), original)
        out = model.model.layers[0].self_attn.o_proj
        owned = out.weight
        other = torch.nn.Parameter(torch.ones_like(owned))
        with self.assertRaises(RuntimeError):
            with ablated(model, 0, 3):
                out.weight = other
        self.assertIs(out.weight, other)
        self.assertTrue(torch.equal(out.weight, torch.ones_like(other)))
        self.assertEqual(owned.detach().numpy().tobytes(), original["model.layers.0.self_attn.o_proj.weight"])

    def test_tied_parameters_and_buffers_are_rejected_before_writing(self):
        for kind in ("parameter", "view", "buffer"):
            model = tiny()
            attn = model.model.layers[0].self_attn
            weight = attn.o_proj.weight
            if kind == "parameter":
                attn.q_proj.weight = weight
            elif kind == "view":
                attn.q_proj.weight = torch.nn.Parameter(weight.detach().T)
            else:
                model.register_buffer("alias", weight.detach()[1:, 1:])
            original = state(model)
            with self.assertRaisesRegex(ValueError, "storage owner"):
                with ablated(model, 0, 1):
                    self.fail("shared projection edited")
            self.assertEqual(state(model), original)

    def test_malformed_site_or_execution_mode(self):
        model = tiny()
        for layer, head in ((-1, 0), (2, 1), (0, 14), (False, 1), (1, True)):
            with self.assertRaises(ValueError):
                spec(model, layer, head)
        model.train()
        with self.assertRaises(ValueError):
            spec(model, 0, 1)
        model.eval()
        hook = model.register_forward_hook(lambda *args: None)
        with self.assertRaises(ValueError):
            spec(model, 0, 1)
        hook.remove()
        with self.assertRaises(ValueError):
            spec(model.half(), 0, 1)
        model = tiny()
        model.config._attn_implementation = "sdpa"
        with self.assertRaises(ValueError):
            spec(model, 0, 1)
        model = tiny()
        model.model.layers[0].self_attn.k_proj = torch.nn.Linear(56, 12)
        with self.assertRaises(ValueError):
            spec(model, 0, 1)
        model = tiny("gpt_neox")
        model.gpt_neox.layers[0].attention.head_size = 4
        with self.assertRaises(ValueError):
            spec(model, 0, 1)
        model = tiny()
        with torch.no_grad():
            model.model.layers[0].self_attn.o_proj.weight[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            spec(model, 0, 1)


if __name__ == "__main__":
    unittest.main()
