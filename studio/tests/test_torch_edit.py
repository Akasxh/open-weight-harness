"""Tiny CPU parameter fixtures only. No downloads or model execution."""

from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
import struct
import tempfile
import unittest

from wsp_studio.record import Run
from wsp_studio.torch_edit import TorchPatch, branch, propose


def fixture(dtype, values=None):
    m = torch.nn.Module()
    m.head = torch.nn.Module()
    if values is None:
        values = torch.tensor([[1., 2., 3.], [4., -0., 6.]], dtype=dtype, device="cpu")
    m.head.weight = torch.nn.Parameter(values)
    return m.eval()


def raw(p):
    return p.detach().view(-1).view(torch.uint8).numpy().tobytes()


@unittest.skipUnless(find_spec("torch"), "optional PyTorch unavailable")
class TorchEditing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global torch
        import torch
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.name = "head.weight"

    def test_exact_patch_on_fresh_copies_all_dtypes(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                original = fixture(dtype)
                start = raw(original.head.weight)
                p = propose(original, self.name, {5: 0.1, 0: -1.25, 4: 0.0})
                self.assertEqual(raw(original.head.weight), start)
                self.assertEqual(p.indices, (0, 4, 5))
                path = self.root / f"{dtype}.json"
                p.save(path)
                with self.assertRaises(FileExistsError):
                    p.save(path)
                loaded = TorchPatch.load(path, expected_digest=p.digest)
                self.assertEqual(loaded, p)
                target = fixture(dtype)
                untouched = target.head.weight
                expected = torch.tensor([[-1.25, 2., 3.], [4., 0., 0.1]], dtype=dtype, device="cpu")
                with branch(target, loaded) as receipt:
                    self.assertFalse(torch.is_grad_enabled())
                    self.assertIsNot(target.head.weight, untouched)
                    self.assertEqual(raw(target.head.weight), raw(expected))
                    self.assertEqual(loaded.replacements[5], float(expected[1, 2]))
                    self.assertEqual(raw(untouched), start)
                    self.assertEqual((receipt.before, receipt.after), (p.parent, p.result))
                    self.assertIsNone(receipt.restored)
                self.assertEqual(receipt.restored, p.parent)
                self.assertIs(target.head.weight, untouched)
                self.assertEqual(raw(untouched), start)

    def test_shared_file_is_unchanged_even_during_failure(self):
        path = self.root / "tiny.bin"
        contents = struct.pack("<6f", 1, 2, 3, 4, 5, 6)
        path.write_bytes(contents)
        mapped = torch.from_file(str(path), shared=True, size=6, dtype=torch.float32).view(2, 3)
        m = fixture(torch.float32, mapped)
        base = m.head.weight
        patch = propose(m, self.name, {0: 100.})
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with branch(m, patch) as receipt:
                self.assertEqual(m.head.weight[0, 0].item(), 100.)
                self.assertEqual(path.read_bytes(), contents)
                raise RuntimeError("interrupted")
        self.assertEqual(receipt.restored, patch.parent)
        self.assertIs(m.head.weight, base)
        self.assertEqual(path.read_bytes(), contents)

    def test_unchosen_cell_shape_dtype_and_result_are_bound(self):
        m = fixture(torch.float32)
        p = propose(m, self.name, {0: 0.25})
        sibling = fixture(torch.float32)
        with torch.no_grad():
            sibling.head.weight[-1, -1] = 100.
        reshaped = fixture(torch.float32, m.head.weight.detach().view(3, 2))
        for other in (sibling, reshaped, fixture(torch.bfloat16)):
            base = other.head.weight
            with self.assertRaisesRegex(ValueError, "parent"):
                with branch(other, p):
                    self.fail("entered a stale branch")
            self.assertIs(other.head.weight, base)
        with self.assertRaisesRegex(ValueError, "result"):
            with branch(m, replace(p, result="0" * 64)):
                self.fail("installed an invalid result")

    def test_reject_tied_weights_aliases_and_views_even_after_proposal(self):
        for mode in ("tied", "parameter", "buffer"):
            m = fixture(torch.float32)
            patch = propose(m, self.name, {1: 4.})
            view = m.head.weight.detach().view(-1)[3:]
            if mode == "tied":
                m.other = m.head.weight
            elif mode == "parameter":
                m.other = torch.nn.Parameter(view)
            else:
                m.register_buffer("other", view)
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "shares storage"):
                with branch(m, patch):
                    self.fail("installed an aliased parameter")
            with self.assertRaisesRegex(ValueError, "shares storage"):
                propose(m, self.name, {1: 4.})

    def test_bad_inputs_do_not_edit(self):
        m = fixture(torch.float16)
        start = raw(m.head.weight)
        for edits in (None, {}, {-1: 1.}, {6: 0.}, {True: 4.}, {0: True}, {0: float("inf")},
                      {0: float("nan")}, {0: 1.00001}, {0: 1e8}, {0: 2., 1: 2.}):
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                propose(m, self.name, edits)
        self.assertEqual(raw(m.head.weight), start)
        nonfinite = fixture(torch.float32)
        with torch.no_grad():
            nonfinite.head.weight[-1, -1] = float("nan")
        for invalid in (nonfinite, m.train(), fixture(torch.float64),
                        fixture(torch.float16, m.head.weight.detach().T)):
            with self.assertRaises(ValueError):
                propose(invalid, self.name, {0: 0.})

    def test_tampered_file_and_untrusted_digest(self):
        p = propose(fixture(torch.float32), self.name, {1: 7.})
        path = self.root / "edit.json"
        p.save(path)
        with self.assertRaisesRegex(ValueError, "digest"):
            TorchPatch.load(path, expected_digest="0" * 64)
        altered = json.loads(path.read_bytes())
        altered["patch"]["indices"][0] = 0
        bad = self.root / "other.json"
        bad.write_text(json.dumps(altered, sort_keys=True, separators=(",", ":")) + "\n")
        with self.assertRaisesRegex(ValueError, "digest"):
            TorchPatch.load(bad)

    def test_announced_edit_and_undo(self):
        m = fixture(torch.float32)
        p = propose(m, self.name, {0: 3., 2: 2.})
        with Run(self.root, task="torch", title="Sparse weight trial", model="tiny",
                 actor="fixture", kind="Fixture", goal="Verify receipt") as run:
            with branch(m, p, run=run):
                pass
        edit, undo = run.data()["events"]
        self.assertEqual([edit["action"], undo["action"]], ["edit", "restore"])
        self.assertEqual(edit["changes"][0]["before"], undo["changes"][0]["after"])
        self.assertEqual(edit["changes"][0]["changed"], 2)
        self.assertAlmostEqual(edit["changes"][0]["relative"], (5 / 66) ** .5)
        self.assertEqual(edit["plots"][0]["z"], [[2., -1.]])
        self.assertEqual(undo["plots"][0]["z"], [[-2., 1.]])

    def test_observer_failure_and_unexpected_writes_restore_identity(self):
        class BrokenObserver:
            def emit(self, *args, **kwargs):
                raise RuntimeError("observer failed")

        m = fixture(torch.float32)
        base = m.head.weight
        p = propose(m, self.name, {0: 2.})
        with self.assertRaisesRegex(RuntimeError, "observer failed"):
            with branch(m, p, run=BrokenObserver()):
                self.fail("entered despite observer failure")
        self.assertIs(m.head.weight, base)
        with self.assertRaisesRegex(RuntimeError, "changed unexpectedly"):
            with branch(m, p):
                m.head.weight[0, 2] = 99.
        self.assertIs(m.head.weight, base)
        self.assertEqual(m.head.weight[0, 2].item(), 3.)


if __name__ == "__main__":
    unittest.main()
