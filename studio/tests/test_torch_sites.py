"""Pure tensor fixtures, no weights, tokenizers or model dependencies."""

import importlib.util
from tempfile import TemporaryDirectory
import unittest

from wsp_studio import Run
from wsp_studio.torch_sites import Edit, Site, trace


if importlib.util.find_spec("torch") is not None:
    import torch

    class Pair(torch.nn.Module):
        def forward(self, hidden_states, scale, marker):
            return hidden_states * scale, marker

    class Fixture(torch.nn.Module):
        def __init__(self, scale=2, *, mode="", keyword=True):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(float(scale)))
            self.tap = Pair()
            self.following = torch.nn.Identity()
            self.mode = mode
            self.keyword = keyword
            self.marker = object()
            self.calls = 0
            self.eval()

        def forward(self, input_ids, attention_mask=None, use_cache=False):
            self.calls += 1
            self.grad = torch.is_grad_enabled()
            ids = input_ids.float()
            z = torch.stack([ids, ids + 10, ids - 1], dim=-1)
            if self.mode == "skip":
                return z
            if self.mode == "batch":
                z = z[:1]
            if self.mode == "time":
                z = z[:, :1]
            if self.mode == "rank":
                z = z[..., 0]
            if self.mode == "nonfinite":
                z[0] = float("inf")
            if self.mode == "width":
                z = z[..., :1]
            if self.mode == "double":
                z = z.double()
            if self.keyword:
                y, marker = self.tap(hidden_states=z, scale=self.scale, marker=self.marker)
            else:
                y, marker = self.tap(z, self.scale, self.marker)
            if self.mode == "repeat":
                self.tap(z, self.scale, self.marker)
            if self.mode == "raise":
                raise RuntimeError("internal failure body")
            return self.following(z + y), marker

else:
    torch = None


@unittest.skipIf(torch is None, "optional PyTorch dependency absent")
class TorchSites(unittest.TestCase):
    def setUp(self):
        n_threads = torch.get_num_threads()
        if n_threads != 1:
            torch.set_num_threads(1)
            self.addCleanup(torch.set_num_threads, n_threads)
        self.inputs = {"input_ids": torch.tensor([[1, 2, 3], [4, 5, 6]]), "use_cache": False}
        self.rows = ["private-row-A", "private-row-B"]
        self.sites = {"incoming": Site("tap", "input"), "branch": Site("tap"),
                      "next": Site("following", "input")}

    def observe(self, model, edit=None, **kwargs):
        args = dict(inputs=self.inputs, row_ids=self.rows, sites=self.sites)
        return trace(model, **(args | kwargs), edit=edit)

    def assert_clean(self, model):
        for module in model.modules():
            self.assertFalse(module._forward_hooks)
            self.assertFalse(module._forward_pre_hooks)

    def test_row_specific_patch_and_propagation(self):
        recipient = Fixture()
        old = self.observe(recipient)
        new = self.observe(Fixture(3))
        select = torch.tensor([[False, True, True], [False, False, True]])
        with torch.enable_grad():
            mixed = self.observe(recipient, Edit("branch", donor=new, positions=select))
            self.assertTrue(torch.is_grad_enabled())
        self.assertFalse(recipient.grad)
        self.assertFalse(mixed.output[0].requires_grad)
        self.assertIs(mixed.output[1], recipient.marker)
        for key in ("incoming", "branch"):
            self.assertTrue(torch.equal(mixed.states[key], old.states[key]))
        expected = torch.where(select[..., None], new.states["next"], old.states["next"])
        self.assertTrue(torch.equal(mixed.states["next"], expected))
        self.assertTrue(torch.equal(mixed.output[0], expected))
        self.assertEqual(mixed.metrics["Changed positions"], 3)
        self.assertEqual(mixed.peak.tolist(), [[0., 12., 13.], [0., 0., 16.]])
        self.assertTrue(all(not x.requires_grad for x in mixed.states.values()))
        mixed.output[0].zero_()
        self.assertTrue(torch.equal(mixed.states["next"], expected))
        self.assertTrue(torch.equal(self.observe(recipient).output[0], old.output[0]))
        self.assertEqual(recipient.calls, 3)
        self.assert_clean(recipient)

    def test_cartesian_selection_and_input_alias_safety(self):
        for keyword in (False, True):
            model = Fixture(keyword=keyword)
            baseline = self.observe(model)
            result = self.observe(model, Edit("incoming", ablate=True, positions=[2, 0], features=[2, 0]))
            expected = baseline.states["incoming"].clone()
            for t in (0, 2):
                expected[:, t, 0] = expected[:, t, 2] = 0.
            self.assertTrue(torch.equal(result.states["branch"], expected * 2))
            # The residual still references the unmodified input.
            self.assertTrue(torch.equal(result.output[0], baseline.states["incoming"] + expected * 2))
            self.assertEqual(result.metrics["Changed values"], 7)
            self.assertEqual(result.metrics["Selected positions"], 4)
            self.assert_clean(model)

    def test_padding_and_same_valued_donor(self):
        model = Fixture()
        batch = {**self.inputs, "attention_mask": torch.tensor([[0, 1, 1], [1, 1, 1]])}
        d = self.observe(model, inputs=batch)
        x = self.observe(model, Edit("branch", donor=d), inputs=batch)
        self.assertEqual(x.metrics["Selected positions"], 5)
        self.assertEqual(x.metrics["Changed positions"], 0)
        z = self.observe(model, Edit("branch", ablate=True), inputs=batch)
        self.assertEqual(z.peak[0, 0].item(), 0.)
        with self.assertRaises(ValueError):
            self.observe(model, Edit("branch", ablate=True, positions=[0]), inputs=batch)
        with self.assertRaises(ValueError):
            self.observe(model, Edit("branch", donor=d))
        self.assertEqual(model.calls, 3)

    def test_alignment_and_no_broadcasting(self):
        model = Fixture()
        d = self.observe(Fixture(3))
        edit = Edit("branch", donor=d)
        other = {"input_ids": self.inputs["input_ids"] + 1}
        for kwargs in [dict(row_ids=self.rows[::-1]), dict(inputs=other),
                       dict(sites={"branch": Site("tap", "input")}),
                       dict(sites={"branch": Site("following")})]:
            with self.assertRaises(ValueError):
                self.observe(model, edit, **kwargs)
        self.assertEqual(model.calls, 0)
        paired = self.observe(model, Edit("branch", donor=d, allow_token_changes=True), inputs=other)
        self.assertTrue(torch.equal(paired.output[0], paired.states["incoming"] + d.states["branch"]))
        for mode in ("width", "double"):
            incompatible = self.observe(Fixture(mode=mode))
            with self.assertRaises(ValueError):
                self.observe(model, Edit("branch", donor=incompatible))
            self.assert_clean(model)
        d.states["branch"][0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            self.observe(model, edit)
        self.assert_clean(model)

    def test_bad_selection_or_input(self):
        model = Fixture()
        for wrong in ([], [1, 1], [True], [-1], [1.5], [3]):
            for name in ("positions", "features"):
                with self.subTest(name=name, ids=wrong), self.assertRaises(ValueError):
                    self.observe(model, Edit("branch", ablate=True, **{name: wrong}))
                self.assert_clean(model)
        for mask in (torch.ones(1, 3, dtype=torch.bool), torch.eye(2, 3),
                     torch.zeros(2, 3, dtype=torch.bool)):
            with self.assertRaises(ValueError):
                self.observe(model, Edit("branch", ablate=True, positions=mask))
        for bad in (Edit("branch"), Edit("unknown", ablate=True),
                    Edit("branch", donor=self.observe(model), ablate=True)):
            with self.assertRaises(ValueError):
                self.observe(model, bad)
        for kwargs in (dict(row_ids=["a", "a"]), dict(row_ids=["a"]), dict(sites={}),
                       dict(sites={"a": Site("tap"), "b": Site("tap")}),
                       dict(inputs={**self.inputs, "use_cache": True}),
                       dict(inputs={**self.inputs, "attention_mask": torch.ones(1, 3)}),
                       dict(inputs={"input_ids": torch.ones(2, 3)})):
            with self.assertRaises(ValueError):
                self.observe(model, **kwargs)
        with self.assertRaises(ValueError):
            self.observe(model.train())
        self.assertTrue(model.training)
        self.assert_clean(model)

    def test_failed_coverage_and_preexisting_hook(self):
        for mode in ("repeat", "skip", "batch", "time", "rank", "nonfinite"):
            model = Fixture(mode=mode)
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self.observe(model)
            self.assert_clean(model)
        model = Fixture(mode="raise")
        called = []
        handle = model.tap.register_forward_hook(lambda *_: called.append(1))
        with self.assertRaisesRegex(RuntimeError, "internal failure"):
            self.observe(model, Edit("branch", ablate=True))
        model.mode = ""
        model(**self.inputs)
        self.assertEqual(called, [1, 1])
        handle.remove()
        self.assert_clean(model)

    def test_tensor_output_and_pooling_preserve_sparse_changes(self):
        with TemporaryDirectory() as root, Run(
            root, task="sites", title="Pool", model="Fixture", actor="Test",
            kind="Fixture", goal="Preserve sparse peaks",
        ) as run:
            batch = {"input_ids": torch.arange(98).reshape(2, 49)}
            mask = torch.zeros((2, 49), dtype=torch.bool)
            mask[1, 48] = True
            observed = self.observe(Fixture(), Edit("tail", ablate=True, positions=mask, features=[1]),
                                    run=run, inputs=batch, sites={"tail": Site("following")})
            self.assertEqual(observed.states["tail"][1, 48, 1], 321.)
            self.assertEqual(observed.output[0][1, 48, 1], 0.)
            end = run.data()["events"][-1]
        self.assertEqual(end["metrics"]["Changed values"], 1)
        self.assertEqual(end["plots"][0]["x"][-1], "46–48")
        self.assertEqual(end["plots"][0]["z"], [[0.] * 24, [0.] * 23 + [321.]])

    def test_studio_accounting_and_no_raw_output(self):
        with TemporaryDirectory() as root:
            fields = dict(task="sites", title="Instrument", model="Fixture", actor="Test",
                          kind="Fixture", goal="Check coverage")
            with Run(root, **fields) as run:
                self.observe(Fixture(), Edit("branch", ablate=True, positions=[1]), run=run)
            start, end = run.data()["events"]
            self.assertEqual(start["cost"], {"forwards_started": 2, "token_slots": 6})
            self.assertEqual(end["metrics"]["Changed positions"], 2)
            self.assertEqual(end["plots"][0]["z"], [[0., 24., 0.], [0., 30., 0.]])
            self.assertNotIn("private-row", run.path.read_text())
            model = Fixture(mode="raise")
            with self.assertRaises(RuntimeError), Run(root, **fields) as failed:
                self.observe(model, run=failed)
            self.assertEqual(failed.data()["status"], "failed")
            self.assertEqual(failed.data()["events"][0]["cost"]["forwards_started"], 2)
            self.assertEqual(failed.data()["events"][-1]["action"], "fail")
            self.assertNotIn("internal failure", failed.path.read_text())
            self.assert_clean(model)
