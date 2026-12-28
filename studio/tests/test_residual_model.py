"""Offline residual edits on two tiny tables and a synthetic text interface only."""

from hashlib import sha256
import importlib.util
from itertools import chain
import json
from types import SimpleNamespace
import unittest

import numpy as np

from wsp_studio import residual_model as rm


class Pieces:
    all_special_ids = [8]
    all_special_tokens = ["<reserved>"]
    bos_token_id = 9
    words = {" A": 4, " B": 2, " C": 3}

    def __init__(self, overrides=None):
        self.overrides = overrides or {}

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        if text in self.overrides:
            return self.overrides[text]
        for label, code in self.words.items():
            if text.endswith(label):
                return [0] * (len(text) - len(label)) + [code]
        return [0] * len(text)

    def decode(self, ids, *, clean_up_tokenization_spaces):
        assert clean_up_tokenization_spaces is False
        return {i: label for label, i in self.words.items()}.get(ids[0], "other")


class Inputs(unittest.TestCase):
    def test_check_each_append_and_boundary_sizes(self):
        self.assertEqual(rm.inputs(Pieces(), [" B", " C", " A"], ("x", "yy"), 10),
                         ([2, 3, 4], [[0], [0, 0]]))
        self.assertEqual(rm.inputs(Pieces(), [" A", " B"], ["x" * 64] * 128, 10)[1],
                         [[0] * 64] * 128)
        bad = Pieces({"yy B": [0, 2]})
        with self.assertRaisesRegex(ValueError, "boundary"):
            rm.inputs(bad, [" A", " B"], ["x", "yy"], 10)

    def test_invalid_literals_aliases_and_special_ids(self):
        labels = [" A", " B"]
        for invalid in ([" A"], [" A", " A"], [" A", "bad"], [" A"] * 9):
            with self.assertRaises(ValueError):
                rm.inputs(Pieces(), invalid, ["x"], 10)
        for prompts in ([], [" "], ["x"] * 129, ["x" * 65], ["x<reserved>"]):
            with self.assertRaises(ValueError):
                rm.inputs(Pieces(), labels, prompts, 10)
        for override in ({"x": [8]}, {"x": [9, 0]}, {"x": [10]}, {"x": [True]}, {"x": []},
                         {" A": [2]}, {" A": [3]}, {" A": [9]}, {" A": [4, 2]}):
            with self.assertRaises(ValueError):
                rm.inputs(Pieces(override), labels, ["x"], 10)


torch = None
if importlib.util.find_spec("torch") is not None:
    import torch

    class Tiny(torch.nn.Module):
        def __init__(self, relation):
            super().__init__()
            self.config = SimpleNamespace(model_type="gpt_neox" if relation == "separate" else "qwen2",
                                          max_position_embeddings=64, vocab_size=10, hidden_size=3)
            self.src = torch.nn.Embedding(10, 3)
            self.dst = torch.nn.Linear(3, 10, bias=False)
            with torch.no_grad():
                self.src.weight.copy_(torch.arange(30).view(10, 3) / 4)
                self.dst.weight.copy_(self.src.weight + 1)
            if relation == "tied":
                self.dst.weight = self.src.weight
            if relation == "storage":
                self.dst.weight = torch.nn.Parameter(self.src.weight.detach())
            self.register_buffer("factor", torch.tensor(1.), persistent=False)
            self.calls = []
            self.fail = None
            self.eval()

        def get_input_embeddings(self):
            return self.src

        def get_output_embeddings(self):
            return self.dst

        def forward(self, *, input_ids, attention_mask, position_ids, use_cache, logits_to_keep,
                    return_dict, output_attentions, output_hidden_states):
            assert not (torch.is_grad_enabled() or use_cache or output_attentions or output_hidden_states)
            assert logits_to_keep == 1 and return_dict
            self.calls.append((input_ids.tolist(), attention_mask.tolist(), position_ids.tolist()))
            x = self.src(input_ids) * attention_mask[..., None] * self.factor
            state = x.sum(dim=1, keepdim=True)
            if self.fail == "miss":
                return SimpleNamespace(logits=torch.zeros(len(x), 1, 10))
            if self.fail == "bad_shape":
                state = x
            if self.fail == "nan":
                state[0, 0, 0] = float("nan")
            y = self.dst(state)
            if self.fail == "repeat":
                self.dst(state)
            if self.fail == "raise":
                raise RuntimeError("synthetic failure")
            if self.fail == "input":
                input_ids.fill_(7)
            if self.fail == "weight":
                self.dst.weight.add_(0)
            if self.fail == "scores":
                y[:, :, 9] += 1
            if self.fail == "negative_zero":
                y[0, 0, 0] = -0.
            return SimpleNamespace(logits=y)


ROWS = [4, 2]
COLS = np.array([2, 0], dtype=np.int64)
VALUES = np.array([[-0., 11.], [-2., -3.]], dtype=np.float32)
SEQS = [[3, 2, 4], [0], [2, 1]]


@unittest.skipIf(torch is None, "optional PyTorch dependency absent")
class Edits(unittest.TestCase):
    def setUp(self):
        previous = torch.get_num_threads()
        if previous != 1:
            torch.set_num_threads(1)
            self.addCleanup(torch.set_num_threads, previous)

    def test_identity_full_order_and_detached_rows(self):
        m = Tiny("tied")
        parent = rm.identity(m)
        h = sha256()
        for name, t in chain(m.named_parameters(), m.named_buffers()):
            h.update(f"{name} {t.dtype} {tuple(t.shape)}\n".encode())
            h.update(t.detach().numpy().tobytes())
        self.assertEqual(parent["state_sha256"], h.hexdigest())
        self.assertEqual(json.loads(json.dumps(parent)), parent)
        rows = rm.parent_rows(m, ROWS)
        np.testing.assert_array_equal(rows, m.dst.weight.detach()[ROWS].numpy())
        self.assertEqual(rows.dtype, np.float32)
        rows.fill(-999)
        self.assertEqual(rm.identity(m), parent)
        m.factor.fill_(2.)
        self.assertNotEqual(rm.identity(m)["state_sha256"], parent["state_sha256"])
        with self.assertRaisesRegex(ValueError, "stale"):
            with rm.installed(m, ROWS, COLS, VALUES, parent=parent):
                self.fail("stale nonpersistent buffer reached branch")

    def test_fixed_padding_and_exact_output(self):
        m = Tiny("separate")
        hidden, logits = rm.forward(m, SEQS, batch_size=2)
        self.assertEqual(m.calls, [
            ([[3, 2, 4], [0, 0, 0]], [[1, 1, 1], [0, 0, 1]], [[0, 1, 2], [0, 0, 0]]),
            ([[0, 2, 1]], [[0, 1, 1]], [[0, 0, 1]]),
        ])
        self.assertEqual((hidden.shape, logits.shape), ((3, 3), (3, 10)))
        self.assertEqual((hidden.dtype, logits.dtype), (np.float32, np.float32))
        expected = np.stack([m.src.weight.detach()[row].numpy().sum(0) for row in SEQS])
        np.testing.assert_array_equal(hidden, expected)
        np.testing.assert_array_equal(logits, expected @ m.dst.weight.detach().numpy().T)
        self.assertFalse(m.dst._forward_hooks)

    def test_absolute_cells_and_original_parameter_versions(self):
        for relation in ("tied", "storage", "separate"):
            with self.subTest(relation=relation), torch.inference_mode(False):
                m = Tiny(relation)
                parent = rm.identity(m)
                self.assertEqual(parent["tied"], relation != "separate")
                self.assertEqual(parent["same_parameter"], relation == "tied")
                src, dst = m.src.weight, m.dst.weight
                versions = src._version, dst._version
                expected = dst.detach().numpy().copy()
                expected[np.ix_(ROWS, COLS)] = VALUES
                baseline, base_scores = rm.forward(m, SEQS)
                with torch.inference_mode(), rm.installed(m, ROWS, COLS, VALUES, parent=parent) as proof:
                    self.assertIs(m.src.weight, src)
                    self.assertIsNot(m.dst.weight, dst)
                    self.assertNotEqual(m.dst.weight.data_ptr(), dst.data_ptr())
                    self.assertFalse(m.dst.weight.requires_grad)
                    self.assertEqual(proof["cells"], 4)
                    self.assertEqual(proof["branch_sha256"], rm.identity(m)["state_sha256"])
                    self.assertFalse(proof["branch_tied"])
                    np.testing.assert_array_equal(m.dst.weight.numpy().view(np.int32), expected.view(np.int32))
                    hidden, scores = rm.forward(m, SEQS)
                    np.testing.assert_array_equal(hidden, baseline)
                    np.testing.assert_array_equal(scores, baseline @ expected.T)
                    self.assertTrue(np.any(base_scores[:, ROWS] != scores[:, ROWS]))
                self.assertEqual(proof["restored_sha256"], proof["parent_sha256"])
                self.assertEqual(json.loads(json.dumps(proof)), proof)
                self.assertIs(m.src.weight, src)
                self.assertIs(m.dst.weight, dst)
                self.assertEqual((src._version, dst._version), versions)
                self.assertEqual(rm.identity(m), parent)
                np.testing.assert_array_equal(rm.forward(m, SEQS)[1], base_scores)

    def test_cleanup_after_failed_forward_or_tampering(self):
        m = Tiny("tied")
        old = m.dst.weight
        parent = rm.identity(m)
        m.fail = "raise"
        with self.assertRaisesRegex(RuntimeError, "synthetic"):
            with rm.installed(m, ROWS, COLS, VALUES, parent=parent) as proof:
                rm.forward(m, SEQS)
        self.assertEqual(proof["restored_sha256"], parent["state_sha256"])
        self.assertFalse(m.dst._forward_hooks)
        self.assertIs(m.dst.weight, old)
        for mode in ("replace", "data", "version"):
            with self.assertRaisesRegex(RuntimeError, "temporary"):
                with rm.installed(m, ROWS, COLS, VALUES, parent=parent):
                    if mode == "replace":
                        m.dst.weight = old
                    elif mode == "data":
                        m.dst.weight.data[0, 1] += 1
                    else:
                        m.dst.weight.add_(0.)
            self.assertIs(m.dst.weight, old)
            self.assertEqual(rm.identity(m), parent)

    def test_rejected_head_observations_leave_no_hooks(self):
        for mode in ("miss", "repeat", "bad_shape", "nan", "scores", "input", "weight", "negative_zero"):
            m = Tiny("separate")
            m.fail = mode
            if mode == "negative_zero":
                with torch.no_grad():
                    m.dst.weight[0].zero_()
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                rm.forward(m, SEQS)
            self.assertFalse(m.dst._forward_hooks)
            m.fail = None
            rm.forward(m, SEQS)

    def test_invalid_edits_and_shapes_rejected_before_use(self):
        m = Tiny("tied")
        parent = rm.identity(m)
        for ids in ([4, 4], [-1, 2], [True, 2], [4], [0, 10]):
            with self.assertRaises(ValueError):
                rm.parent_rows(m, ids)
        for columns, values in (
            (COLS.astype(np.int32), VALUES), (COLS, VALUES.astype(np.float64)),
            (COLS[:, None], VALUES), (COLS, VALUES[:1]), (COLS, VALUES[:, :1]),
            (np.array([1, 1]), VALUES), (np.array([-1, 2]), VALUES), (np.array([0, 3]), VALUES),
            (COLS, np.full_like(VALUES, np.nan)), (COLS[:0], VALUES[:, :0]),
        ):
            with self.assertRaises(ValueError):
                with rm.installed(m, ROWS, columns, values, parent=parent):
                    self.fail("malformed edit installed")
        for rows, batch in (([], 1), ([[]], 1), ([[10]], 1), ([[True]], 1), ([[1] * 65], 1),
                            ([[0]] * 129, 1), (SEQS, 0), (SEQS, True)):
            with self.assertRaises(ValueError):
                rm.forward(m, rows, batch_size=batch)
        self.assertFalse(m.calls)
        self.assertEqual(rm.identity(m), parent)
        with self.assertRaises(ValueError):
            with rm.installed(m, ROWS, COLS, VALUES, parent={**parent, "tied": 1}):
                self.fail("integer passed as Boolean")

    def test_unsupported_models_and_nested_edits(self):
        m = Tiny("tied")
        parent = rm.identity(m)
        with rm.installed(m, ROWS, COLS, VALUES, parent=parent):
            with self.assertRaises(ValueError):
                with rm.installed(m, ROWS, COLS, VALUES, parent=rm.identity(m)):
                    self.fail("nested edit accepted")
        self.assertEqual(parent, rm.identity(m))
        handle = m.src.register_forward_hook(lambda *args: None)
        try:
            with self.assertRaises(ValueError):
                rm.identity(m)
        finally:
            handle.remove()
        with self.assertRaises(ValueError):
            rm.identity(m.train())
        with self.assertRaises(ValueError):
            rm.identity(m.eval().half())
        m = Tiny("tied")
        m.register_buffer("alias", m.src.weight.detach())
        with self.assertRaises(ValueError):
            rm.identity(m)
        m = Tiny("separate")
        m.factor.fill_(float("inf"))
        with self.assertRaises(ValueError):
            rm.identity(m)


if __name__ == "__main__":
    unittest.main()
