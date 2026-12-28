"""Synthetic CPU checks for row swaps and alias-sensitive prefix hazards."""

from dataclasses import replace
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from wsp_studio.vocabulary import Swap, branch, forecast, inspect, predict, propose


torch = None
if importlib.util.find_spec("torch") is not None:
    import torch

    class Fixture(torch.nn.Module):
        def __init__(self, relation="identity", dtype=torch.float32):
            super().__init__()
            self.src = torch.nn.Embedding(5, 2, dtype=dtype)
            self.dst = torch.nn.Linear(2, 5, bias=False, dtype=dtype)
            self.calls = 0
            with torch.no_grad():
                self.src.weight.copy_(torch.tensor([[1., 0], [0, 1], [2, 0], [0, 2], [0, 0]]))
                self.dst.weight.copy_(self.src.weight)
            if relation == "identity":
                self.dst.weight = self.src.weight
            elif relation == "storage":
                self.dst.weight = torch.nn.Parameter(self.src.weight.detach())
            self.eval()

        def get_input_embeddings(self):
            return self.src

        def get_output_embeddings(self):
            return self.dst

        def forward(self, ids, mask):
            self.calls += 1
            features = (self.src(ids) * mask[..., None]).sum(dim=1)
            return self.dst(features)


@unittest.skipIf(torch is None, "optional PyTorch dependency absent")
class VocabularyTests(unittest.TestCase):
    def setUp(self):
        previous = torch.get_num_threads()
        if previous != 1:
            torch.set_num_threads(1)
            self.addCleanup(torch.set_num_threads, previous)
        self.ids = torch.tensor([[0, 0, 4], [0, 2, 3], [4, 4, 1]])
        self.mask = torch.tensor([[1, 1, 0], [0, 1, 1], [1, 1, 1]])

    def test_scope_is_driven_by_storage_even_with_equal_values(self):
        for relation in ("identity", "storage", "independent"):
            model = Fixture(relation)
            layout = inspect(model)
            self.assertEqual(layout.input_digest, layout.output_digest)
            self.assertEqual(layout.tied, relation != "independent")
            self.assertEqual(layout.same_parameter, relation == "identity")
            x, y = model.src.weight, model.dst.weight
            self.assertEqual(sha256(x.detach().numpy().tobytes()).hexdigest(), layout.input_digest)
            versions = x._version, y._version
            original = model(self.ids, self.mask)
            for scope in ("shared", "output_only"):
                with self.subTest(relation=relation, scope=scope):
                    p = propose(model, 1, 0, scope=scope)
                    self.assertEqual(p.rows, (0, 1))
                    self.assertEqual(p.parent, layout)
                    changes_input = layout.tied and scope == "shared"
                    warning = forecast(p, self.ids, self.mask)
                    self.assertEqual(warning, dict(counts=[2, 0, 1], exposed=[True, False, True],
                                                   hazard=[changes_input, False, changes_input],
                                                   input_changes=changes_input))
                    expected = predict(p, original)
                    self.assertFalse(expected.requires_grad)
                    self.assertTrue(torch.equal(expected, original[:, [1, 0, 2, 3, 4]]))
                    with branch(model, p) as edited:
                        self.assertIs(edited, model)
                        self.assertFalse(torch.is_grad_enabled())
                        self.assertEqual(inspect(edited), p.result)
                        self.assertIsNot(edited.dst.weight, y)
                        self.assertEqual(edited.src.weight is x, not changes_input)
                        self.assertEqual(edited.src.weight.data_ptr() == edited.dst.weight.data_ptr(),
                                         changes_input)
                        self.assertTrue(torch.equal(edited.dst.weight, y[[1, 0, 2, 3, 4]]))
                        result = edited(self.ids, self.mask)
                    self.assertEqual((result != expected).any(dim=-1).tolist(), warning["hazard"])
                    self.assertEqual(expected[0].argmax().item(), 2)
                    self.assertEqual(result[0].argmax().item(), 3 if changes_input else 2)
                    self.assertIs(model.src.weight, x)
                    self.assertIs(model.dst.weight, y)
                    self.assertEqual((x._version, y._version), versions)
                    self.assertEqual(inspect(model), layout)
            self.assertEqual(model.calls, 3)

    def test_ordinary_exception_and_temporary_tampering_restore_both_owners(self):
        for scope in ("output_only", "shared"):
            model = Fixture()
            original = model.src.weight
            p = propose(model, 0, 4, scope=scope)
            with self.assertRaisesRegex(RuntimeError, "deliberate failure"):
                with torch.inference_mode(), branch(model, p):
                    self.assertTrue(torch.is_inference_mode_enabled())
                    raise RuntimeError("deliberate failure")
            self.assertIs(model.src.weight, original)
            self.assertIs(model.dst.weight, original)
            self.assertEqual(inspect(model), p.parent)
            for mutate in ("values", "parameter"):
                with self.assertRaisesRegex(RuntimeError, "temporary vocabulary"):
                    with branch(model, p):
                        if mutate == "values":
                            model.dst.weight.add_(1)
                        else:
                            model.dst.weight = torch.nn.Parameter(model.dst.weight.clone())
                self.assertIs(model.src.weight, original)
                self.assertIs(model.dst.weight, original)
                self.assertEqual(inspect(model), p.parent)

    def test_portable_recipe_and_stale_sources(self):
        first = Fixture("independent")
        p = propose(first, 0, 1, scope="shared")
        with TemporaryDirectory() as root:
            path = Path(root) / "exchange.json"
            p.save(path)
            with self.assertRaises(FileExistsError):
                p.save(path)
            raw = path.read_bytes()
            public = json.loads(raw)
            self.assertEqual(set(public), {"format", "digest", "parent", "rows", "scope", "output_after"})
            self.assertLess(len(raw), 1024)
            loaded = Swap.load(path, expected_digest=p.digest)
            self.assertEqual(loaded, p)
            with self.assertRaises(ValueError):
                Swap.load(path, expected_digest="1" * 64)
            path.write_bytes(raw.replace(b'"shared"', b'"output_only"'))
            with self.assertRaises(ValueError):
                Swap.load(path)
        other = Fixture("independent")
        with branch(other, loaded):
            self.assertEqual(inspect(other), p.result)
            with self.assertRaises(ValueError), branch(other, loaded):
                self.fail("reused stale recipe")
        for side in ("src", "dst"):
            model = Fixture("independent")
            with torch.no_grad():
                getattr(model, side).weight[4, 1] = 11.
            with self.assertRaises(ValueError), branch(model, loaded):
                self.fail("accepted changed parent")
        with self.assertRaises(ValueError), branch(Fixture(), loaded):
            self.fail("accepted a change in tie relation")
        with self.assertRaises(ValueError), branch(first, replace(p, output_after="0" * 64)):
            self.fail("accepted a different proposed result")
        self.assertEqual(inspect(first), p.parent)

    def test_ambiguous_storage_and_other_registered_aliases(self):
        for start in (1, 5):
            pool = torch.arange(20.).reshape(10, 2)
            model = Fixture()
            model.src.weight = torch.nn.Parameter(pool[:5])
            model.dst.weight = torch.nn.Parameter(pool[start:start + 5])
            with self.assertRaisesRegex(ValueError, "overlap"):
                inspect(model)
        for kind in ("buffer", "parameter", "module"):
            model = Fixture()
            if kind == "buffer":
                model.register_buffer("extra", model.src.weight.detach()[1:])
            elif kind == "parameter":
                model.extra = torch.nn.Parameter(model.src.weight[:1])
            else:
                model.extra = model.dst
            with self.assertRaises(ValueError):
                inspect(model)

    def test_unsupported_modules_hooks_and_nonfinite_parameters(self):
        model = Fixture()
        for module in (model, model.src, model.dst):
            with module.register_forward_hook(lambda *_: None), self.assertRaises(ValueError):
                inspect(model)
        with model.dst.register_forward_pre_hook(lambda *_: None), self.assertRaises(ValueError):
            inspect(model)
        with self.assertRaises(ValueError):
            inspect(model.train())
        model.eval()
        model.src.max_norm = 2
        with self.assertRaises(ValueError):
            inspect(model)
        model.src.max_norm = None
        model.dst.bias = torch.nn.Parameter(torch.zeros(5))
        with self.assertRaises(ValueError):
            inspect(model)
        model = Fixture()
        with torch.no_grad():
            model.dst.weight[4, 0] = float("nan")
        with self.assertRaises(ValueError):
            propose(model, 0, 1, scope="shared")

    def test_validation_no_broadcasts_and_dtype_round_trip(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            model = Fixture(dtype=dtype)
            p = propose(model, 3, 4, scope="shared")
            with branch(model, p):
                self.assertEqual(inspect(model), p.result)
                self.assertEqual(model.dst.weight.dtype, dtype)
            self.assertEqual(inspect(model), p.parent)
            self.assertEqual(model.calls, 0)
        for a, b, scope in ((0, 0, "shared"), (True, 0, "shared"), (-1, 1, "shared"),
                            (1, 5, "shared"), (0, 1, "output")):
            with self.assertRaises(ValueError):
                propose(model, a, b, scope=scope)
        for wrong in (self.mask[:1], self.mask * 2, self.mask * 0):
            with self.assertRaises(ValueError):
                forecast(p, self.ids, wrong)
        for ids in (self.ids.long() - 1, self.ids + 1, self.ids.float(), self.ids[0]):
            with self.assertRaises(ValueError):
                forecast(p, ids)
        for bad in (torch.zeros(2, 3), torch.ones(5, dtype=torch.long), torch.full((5,), float("inf"))):
            with self.assertRaises(ValueError):
                predict(p, bad)
        logits = torch.arange(30.).reshape(2, 3, 5)[:, -1:, :]
        self.assertTrue(torch.equal(predict(p, logits), logits[..., [0, 1, 2, 4, 3]]))
