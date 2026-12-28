"""Exact projection, selected-score arithmetic and stale-head failures on tiny tensors."""

import importlib.util
import unittest
from unittest.mock import patch

from wsp_studio.final_head import HeadReplay


torch = None
if importlib.util.find_spec("torch") is not None:
    import torch


@unittest.skipIf(torch is None, "optional PyTorch dependency absent")
class FinalHeadTests(unittest.TestCase):
    def setUp(self):
        previous = torch.get_num_threads()
        if previous != 1:
            torch.set_num_threads(1)
            self.addCleanup(torch.set_num_threads, previous)
        self.head = torch.nn.Linear(4, 5, bias=False).eval()
        with torch.no_grad():
            self.head.weight.copy_(torch.arange(-10., 10.).reshape(5, 4) / 4)
        # Last-position slice is noncontiguous and still has the time dimension.
        self.x = torch.arange(24.).reshape(3, 2, 4)[:, -1:, :].requires_grad_()
        self.y = self.head(self.x)
        self.ids = ["a", "b", "c"]

    def replay(self):
        return HeadReplay(self.head, self.x, self.y, row_ids=self.ids)

    def test_count_native_calls_and_retain_shape_under_autocast(self):
        original = torch.nn.functional.linear
        masked = self.x.detach().clone()
        masked[..., [3, 0]] = 0
        reference = self.head(masked)
        with patch.object(torch.nn.functional, "linear", wraps=original) as calls, torch.enable_grad():
            r = self.replay()
            with torch.autocast("cpu", dtype=torch.bfloat16):
                est = r.offset([3, 0], [4, 1, 3])
                self.assertEqual(calls.call_count, 0)
                actual = r.zero([3, 0])
            self.assertTrue(torch.is_grad_enabled())
            self.assertEqual(calls.call_count, 1)
            trial, weight, bias = calls.call_args.args
            self.assertEqual(tuple(trial.shape), (3, 1, 4))
            self.assertTrue(torch.equal(trial, masked))
            self.assertIs(weight, self.head.weight)
            self.assertIsNone(bias)
        self.assertEqual((actual.dtype, est.dtype), (torch.float32, torch.float64))
        self.assertFalse(actual.requires_grad or est.requires_grad)
        self.assertTrue(torch.equal(actual, reference))
        self.assertTrue(torch.equal(est, reference[..., [4, 1, 3]]))
        self.assertEqual(r.counts, dict(zero_attempts=1, zero_started=1, zero_rows=3,
                                        offset_attempts=1, offset_started=1, offset_rows=3))
        r.counts.clear()
        self.assertEqual(r.counts["offset_rows"], 3)

    def test_snapshots_survive_source_and_output_mutation(self):
        r = self.replay()
        original = self.x.detach().clone()
        baseline = self.y.detach().clone()
        with torch.no_grad():
            self.x.fill_(77)
            self.y.fill_(99)
        self.ids.reverse()
        first = r.zero([2])
        first.fill_(11)
        self.assertEqual(r.row_ids, ("a", "b", "c"))
        self.assertTrue(torch.equal(r.zero(range(4)), torch.zeros_like(baseline)))
        expected = baseline[..., [3, 0]].double()
        for j, token in enumerate([3, 0]):
            for i in (2, 1):
                expected[..., j] -= original[..., i].double() * self.head.weight[token, i].detach().double()
        self.assertTrue(torch.equal(r.offset((2, 1), (3, 0)), expected))
        original[..., 1] = 0
        self.assertTrue(torch.equal(r.zero([1]), self.head(original)))

    def test_subtracting_from_rounded_logits_can_flip_the_winner(self):
        head = torch.nn.Linear(2, 2, bias=False).eval()
        with torch.no_grad():
            head.weight.copy_(torch.tensor([[1., 1.], [0., .5]]))
        x = torch.tensor([[[2.**25, 1.]]])
        r = HeadReplay(head, x, head(x), row_ids=["round"])
        self.assertEqual(r.zero([0]).tolist(), [[[1., .5]]])
        self.assertEqual(r.offset([0], [0, 1]).tolist(), [[[0., .5]]])

    def test_invalid_selections_count_attempts_only(self):
        r = self.replay()
        bad = ([], [2, 2], [False], [-1], [5], [0.], "0")
        for x in bad:
            with self.assertRaises(ValueError):
                r.zero(x)
            with self.assertRaises(ValueError):
                r.offset(x, [0])
            with self.assertRaises(ValueError):
                r.offset([0], x)
        self.assertEqual(r.counts, dict(zero_attempts=len(bad), zero_started=0, zero_rows=0,
                                        offset_attempts=2*len(bad), offset_started=0, offset_rows=0))

    def test_reject_bad_batch_shape_dtype_ids_and_nonfinite(self):
        x, y, ids = self.x, self.y, self.ids
        for h, z, rows in ((x[:, 0], y, ids), (x, y[:, 0], ids), (x.expand(3, 2, 4), y, ids),
                           (x[:1], y, ids), (x, y[:1], ids), (x[..., :3], y, ids),
                           (x, y[..., :4], ids), (x.double(), y, ids), (x, y.half(), ids),
                           (x, y, ["a", "b", "b"]), (x, y, ["a", "", "c"]), (x, y, ids[:2]),
                           (x * float("nan"), y, ids), (x, y * float("inf"), ids)):
            with self.assertRaises(ValueError):
                HeadReplay(self.head, h, z, row_ids=rows)
        with torch.no_grad():
            self.head.weight[-1, -1] = float("nan")
        with self.assertRaises(ValueError):
            self.replay()

    def test_reject_unsupported_heads_and_hooks(self):
        with torch.inference_mode():
            inference_head = torch.nn.Linear(4, 5, bias=False).eval()
        for h in (inference_head, torch.nn.Linear(4, 5, bias=False),
                  torch.nn.Linear(4, 5).eval(), torch.nn.Identity().eval(),
                  torch.nn.Linear(4, 5, bias=False).double().eval()):
            with self.assertRaises(ValueError):
                HeadReplay(h, self.x, self.y, row_ids=self.ids)
        r = self.replay()
        handle = self.head.register_forward_hook(lambda *_: None)
        self.addCleanup(handle.remove)
        with self.assertRaises(ValueError):
            r.zero([0])
        with self.assertRaises(ValueError):
            self.replay()

    def test_reject_parameter_replacement_storage_swap_and_version_drift(self):
        with torch.no_grad():
            for change in ("parameter", "storage", "version"):
                r = self.replay()
                w = self.head.weight
                if change == "parameter":
                    self.head.weight = torch.nn.Parameter(w.clone())
                elif change == "storage":
                    w.data = w.clone()
                else:
                    w.add_(1)
                    w.sub_(1)
                with self.subTest(change=change), self.assertRaises(RuntimeError):
                    r.zero([0])
                with self.assertRaises(RuntimeError):
                    r.offset([0], [1])
                self.assertEqual(r.counts["zero_started"] + r.counts["offset_started"], 0)

    def test_head_drift_during_call_and_failed_output_stay_charged(self):
        original = torch.nn.functional.linear
        r = self.replay()

        def drift(x, weight, bias):
            result = original(x, weight, bias)
            weight.add_(1.)
            return result

        with patch.object(torch.nn.functional, "linear", side_effect=drift), self.assertRaises(RuntimeError):
            r.zero([1])
        self.assertEqual((r.counts["zero_started"], r.counts["zero_rows"]), (1, 0))
        r = self.replay()
        with patch.object(torch.nn.functional, "linear", return_value=self.y * float("inf")):
            with self.assertRaises(ValueError):
                r.zero([0])
        self.assertEqual((r.counts["zero_started"], r.counts["zero_rows"]), (1, 0))
