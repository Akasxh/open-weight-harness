"""Synthetic safetensors only. No model cache, network or executable checkpoint."""

import json
import math
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from wsp_studio.slices import MAX_HEADER_BYTES, compare_slices, inventory, read_slice

try:
    import numpy as np
    import safetensors
    from safetensors.numpy import save_file
except ImportError:
    safetensors = None


@unittest.skipIf(safetensors is None, "Install NumPy and safetensors for slice tests")
class SliceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.left = Path(folder.name) / "before.safetensors"
        self.right = Path(folder.name) / "after.safetensors"

    def raw_file(self, header, data):
        encoded = json.dumps(header).encode()
        self.left.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)

    def test_inventory_and_windows_preserve_file_and_omit_annotations(self):
        values = np.arange(20, dtype=np.float16).reshape(4, 5)
        save_file({"z": values, "a": np.arange(5, dtype=np.int8)}, self.left,
                  metadata={"ignored": "annotation"})
        original = self.left.read_bytes()
        self.assertEqual(inventory(self.left), [
            {"name": "a", "shape": [5], "dtype": "I8"},
            {"name": "z", "shape": [4, 5], "dtype": "F16"},
        ])
        self.assertEqual(read_slice(str(self.left), "z", row=2, col=3), {
            "name": "z", "shape": [4, 5], "dtype": "F16", "row": 2, "col": 3,
            "values": [[13.0, 14.0], [18.0, 19.0]],
        })
        vector = read_slice(self.left, "a", col=1, cols=2)
        self.assertEqual(vector["values"], [[1.0, 2.0]])
        self.assertEqual(self.left.read_bytes(), original)

    def test_comparison_uses_matching_coordinates_and_only_window_values(self):
        old = np.arange(12, dtype=np.float32).reshape(3, 4)
        new = old.astype(np.float64)
        new[0, 0] = 999
        new[1, 1] -= 3
        new[2, 2] += 4
        save_file({"old": old}, self.left)
        save_file({"new": new, "old": new[:, :3].copy()}, self.right)
        diff = compare_slices(self.left, self.right, "old", other_name="new",
                              row=1, col=1, rows=2, cols=2)
        self.assertEqual(diff["before"]["dtype"], "F32")
        self.assertEqual(diff["after"]["name"], "new")
        self.assertEqual(diff["delta"], [[-3.0, 0.0], [0.0, 4.0]])
        self.assertEqual((diff["l2"], diff["max_abs"], diff["changed"]), (5.0, 4.0, 2))
        json.dumps(diff, allow_nan=False)
        with self.assertRaisesRegex(ValueError, "shapes"):
            compare_slices(self.left, self.right, "old", rows=1, cols=1)

    def test_bfloat16_nonzero_byte_offset_stride_and_vector(self):
        self.raw_file({
            "prefix": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
            "m": {"dtype": "BF16", "shape": [3, 3], "data_offsets": [4, 22]},
            "v": {"dtype": "BF16", "shape": [2], "data_offsets": [22, 26]},
        }, struct.pack("<f11H", 42, 0, 0, 0, 0, 0x3F80, 0xC000, 0, 0x3F00, 0x4040,
                       0xBF00, 0x7F80))
        self.assertEqual(read_slice(self.left, "m", row=1, col=1)["values"],
                         [[1.0, -2.0], [0.5, 3.0]])
        self.assertEqual(read_slice(self.left, "v", cols=1)["values"], [[-0.5]])
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            read_slice(self.left, "v")

    def test_lazy_reads_are_bounded_even_with_huge_declared_shape(self):
        # A fake backend records indexing without allocating a large file or tensor.
        self.left.write_bytes(struct.pack("<Q", 2) + b"{}")
        with patch.object(safetensors, "safe_open") as opener:
            checkpoint = opener.return_value.__enter__.return_value
            checkpoint.keys.return_value = ["m"]
            view = checkpoint.get_slice.return_value
            view.get_shape.return_value = [1_000_000, 8192]
            view.get_dtype.return_value = "F32"
            view.__getitem__.return_value = np.zeros((2, 3), dtype=np.float32)
            self.assertEqual(inventory(self.left)[0]["shape"], [1_000_000, 8192])
            view.__getitem__.assert_not_called()
            read_slice(self.left, "m", row=999_998, col=8189, rows=64, cols=64)
            view.__getitem__.assert_called_once_with((slice(999_998, 1_000_000),
                                                      slice(8189, 8192)))
            checkpoint.get_tensor.assert_not_called()
            checkpoint.get_tensors.assert_not_called()

    def test_bad_files_and_oversized_headers(self):
        self.left.write_bytes(struct.pack("<Q", MAX_HEADER_BYTES + 1))
        with patch.object(safetensors, "safe_open") as opener:
            with self.assertRaisesRegex(ValueError, "header"):
                inventory(self.left)
            opener.assert_not_called()
        self.left.write_bytes(struct.pack("<Q", 2) + b"XX")
        with self.assertRaises(ValueError):
            inventory(self.left)
        with self.assertRaises(ValueError):
            inventory(self.left.parent)
        with self.assertRaises(FileNotFoundError):
            inventory(self.right)

    def test_invalid_indices_limits_names_and_ranks(self):
        save_file({"v": np.ones(3), "s": np.array(1.0), "d": np.zeros((1, 1, 1)),
                   "empty": np.empty((1, 0))}, self.left)
        for args in ({"row": 1}, {"row": -1}, {"row": False}, {"col": 3}, {"col": -1},
                     {"rows": 65}, {"cols": 0}, {"rows": 0}, {"cols": 65}, {"rows": 1.5}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                read_slice(self.left, "v", **args)
        self.assertEqual(len(inventory(self.left)), 4)
        for name in ("", "missing", "s", "d", "empty"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                read_slice(self.left, name)

    def test_unknown_display_format_can_still_be_listed(self):
        self.raw_file({"x": {"dtype": "F8_E4M3", "shape": [2], "data_offsets": [0, 2]}},
                      bytes(2))
        self.assertEqual(inventory(self.left)[0]["dtype"], "F8_E4M3")
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            read_slice(self.left, "x")

    def test_rejects_unsafe_integers_and_integer_differences(self):
        save_file({"x": np.array([2**53], dtype=np.uint64),
                   "y": np.array([-2**52], dtype=np.int64)}, self.left)
        save_file({"y": np.array([2**52], dtype=np.int64)}, self.right)
        with self.assertRaisesRegex(ValueError, "safe integer"):
            read_slice(self.left, "x")
        with self.assertRaisesRegex(ValueError, "safe integer"):
            compare_slices(self.left, self.right, "y")

    def test_nonfinite_values_overflow_and_stable_norm(self):
        save_file({"x": np.array([np.nan, -1e308, 0.0, 0.0])}, self.left)
        save_file({"x": np.array([0.0, 1e308, 3e200, -4e200])}, self.right)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            read_slice(self.left, "x", cols=1)
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            compare_slices(self.left, self.right, "x", col=1, cols=1)
        diff = compare_slices(self.left, self.right, "x", col=2)
        self.assertTrue(math.isclose(diff["l2"], 5e200))


if __name__ == "__main__":
    unittest.main()
