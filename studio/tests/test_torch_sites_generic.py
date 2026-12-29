"""Generic (non-token) torch_sites support: no input_ids, 2D [B,H] activations."""

import importlib.util
import unittest


if importlib.util.find_spec("torch") is not None:
    import torch
    from wsp_studio.torch_sites import Edit, Site, trace

    class Tab(torch.nn.Module):
        def __init__(self, scale=1.0):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(float(scale)))
            self.tap = torch.nn.Linear(3, 3, bias=False)
            with torch.no_grad():
                self.tap.weight.copy_(torch.eye(3))
            self.tail = torch.nn.Identity()
            self.eval()

        def forward(self, x):
            h = self.tap(x * self.scale)   # [B,3] 2D activation
            return self.tail(h)

    class TabNarrow(torch.nn.Module):
        def __init__(self, scale=1.0):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(float(scale)))
            self.tap = torch.nn.Linear(3, 2, bias=False)
            self.tail = torch.nn.Identity()
            self.eval()

        def forward(self, x):
            h = self.tap(x * self.scale)   # [B,2] wrong width
            return self.tail(h)

    class Tab3D(torch.nn.Module):
        def __init__(self, scale=1.0):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(float(scale)))
            self.tap = torch.nn.Identity()
            self.eval()

        def forward(self, x):
            # Return a [B,1,H] activation through a tapped module (generic mode).
            h = (x * self.scale).unsqueeze(1)  # [B,1,3]
            return self.tap(h)
else:
    torch = None


@unittest.skipIf(torch is None, "optional PyTorch dependency absent")
class TorchSitesGeneric(unittest.TestCase):
    def setUp(self):
        n_threads = torch.get_num_threads()
        if n_threads != 1:
            torch.set_num_threads(1)
            self.addCleanup(torch.set_num_threads, n_threads)
        self.inputs = {"x": torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])}
        self.rows = ["row-a", "row-b"]
        self.sites = {"h": Site("tap"), "out": Site("tail", "input")}

    def observe(self, model, edit=None, **kwargs):
        args = dict(inputs=self.inputs, row_ids=self.rows, sites=self.sites)
        return trace(model, **(args | kwargs), edit=edit)

    def assert_clean(self, model):
        for module in model.modules():
            self.assertFalse(module._forward_hooks)
            self.assertFalse(module._forward_pre_hooks)

    def test_capture_2d_generic_no_input_ids(self):
        model = Tab(scale=2.0)
        observed = self.observe(model)
        expected = self.inputs["x"] * 2.0
        self.assertEqual(observed.states["h"].shape, (2, 3))
        self.assertTrue(torch.equal(observed.states["h"], expected))
        self.assertTrue(torch.equal(observed.output, expected))
        self.assertIsNone(observed._tokens)
        self.assertEqual(observed.metrics["Rows"], 2)
        self.assertEqual(observed.metrics["Time steps"], 1)
        self.assertEqual(observed.metrics["Valid positions"], 2)
        self.assert_clean(model)

    def test_ablate_2d_activation(self):
        model = Tab(scale=2.0)
        base = self.observe(model)
        # Select only row 1 (second row). positions is a boolean [B,1] in generic mode.
        mask = torch.tensor([[False], [True]])
        edited = self.observe(model, Edit("h", ablate=True, positions=mask))
        expected = base.states["h"].clone()
        expected[1] = 0.0
        self.assertTrue(torch.equal(edited.states["h"], base.states["h"]))  # capture precedes edit
        self.assertTrue(torch.equal(edited.output, expected))
        self.assertEqual(edited.metrics["Selected positions"], 1)
        self.assertEqual(edited.metrics["Changed positions"], 1)
        self.assertEqual(edited.metrics["Changed values"], 3)
        self.assertEqual(edited.peak.tolist(), [[0.0], [12.0]])
        # Model remains clean/functional after edit.
        self.assertTrue(torch.equal(self.observe(model).output, base.output))
        self.assert_clean(model)

    def test_patch_2d_activation_from_donor(self):
        recipient = Tab(scale=1.0)
        donor_model = Tab(scale=3.0)
        base = self.observe(recipient)
        donor = self.observe(donor_model)
        mask = torch.tensor([[True], [False]])
        patched = self.observe(recipient, Edit("h", donor=donor, positions=mask))
        expected = base.states["h"].clone()
        expected[0] = donor.states["h"][0]
        self.assertTrue(torch.equal(patched.output, expected))
        self.assertEqual(patched.metrics["Changed positions"], 1)
        # row 0 went from [1,2,3] to [3,6,9], peak abs diff = 6
        self.assertEqual(patched.peak.tolist(), [[6.0], [0.0]])
        self.assert_clean(recipient)
        self.assert_clean(donor_model)

    def test_feature_selection_on_2d(self):
        model = Tab(scale=1.0)
        base = self.observe(model)
        edited = self.observe(model, Edit("h", ablate=True, features=[0, 2]))
        expected = base.states["h"].clone()
        expected[:, [0, 2]] = 0.0
        self.assertTrue(torch.equal(edited.output, expected))
        self.assertEqual(edited.metrics["Selected features"], 2)
        self.assertEqual(edited.metrics["Changed values"], 4)
        self.assert_clean(model)

    def test_donor_shape_and_row_validation_still_works(self):
        model = Tab(scale=1.0)
        donor = self.observe(Tab(scale=2.0))
        # Row order mismatch must fail.
        with self.assertRaises(ValueError):
            self.observe(model, Edit("h", donor=donor), row_ids=["row-b", "row-a"])
        # Shape mismatch donor must fail (different hidden width).
        bad = trace(TabNarrow(), inputs=self.inputs, row_ids=self.rows, sites={"h": Site("tap")})
        with self.assertRaises(ValueError):
            trace(model, inputs=self.inputs, row_ids=self.rows, sites={"h": Site("tap")},
                  edit=Edit("h", donor=bad))
        # Feature out of range must fail.
        with self.assertRaises(ValueError):
            self.observe(model, Edit("h", ablate=True, features=[3]))
        # Position out of range (only 1 time step in generic mode) must fail.
        with self.assertRaises(ValueError):
            self.observe(model, Edit("h", ablate=True, positions=[1]))
        self.assert_clean(model)

    def test_generic_accepts_3d_single_step_activation(self):
        # Generic mode allows [B,1,H] (T==valid.shape[1]==1) as well as [B,H].
        model = Tab3D(scale=2.0)
        sites = {"h": Site("tap")}
        observed = trace(model, inputs=self.inputs, row_ids=self.rows, sites=sites)
        self.assertEqual(observed.states["h"].shape, (2, 1, 3))
        edited = trace(model, inputs=self.inputs, row_ids=self.rows, sites=sites,
                       edit=Edit("h", ablate=True))
        self.assertTrue(torch.equal(edited.output, torch.zeros(2, 1, 3)))
        self.assertEqual(edited.metrics["Changed values"], 6)
        self.assert_clean(model)