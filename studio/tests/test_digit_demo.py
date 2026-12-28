"""Synthetic regression tests only, with no UCI download or model service."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from wsp_studio import digit_demo as demo


def records(n):
    return [{"id":i, "pixels":[(i * (p+3) + i//5 + p) % 17 for p in range(64)],
             "label":i % 10} for i in range(n)]


class Demo(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(TemporaryDirectory())) / "exercise"
        self.enterContext(patch.object(demo.digit_data, "load", return_value=(records(384),records(160))))
        def fake(data):
            self.assertEqual(len(data["requests"]), 48)
            self.assertTrue(all(len(row["scores"]) == 160 for row in data["requests"]))
            return "<title>Synthetic</title>"
        module = SimpleNamespace(render=fake)
        self.enterContext(patch.dict(sys.modules, {"wsp_studio.digit_plot":module}))

    def test_workload_and_fail_closed(self):
        delivered = demo.produce(Path("stub"),self.out)
        self.assertEqual(delivered["work"],dict(source_rows=5620,statistics_rows=384,removed_rows=384,
            reference_rows=18432,gram_solves=49,serializations=49,reloads=49,reference_fits=49,
            saved_test_rows=7840, reference_test_rows=7840, parent_comparisons=7680))
        pin = delivered["receipt_sha256"]
        self.assertEqual(demo.check(self.out,pin),delivered)
        with self.assertRaises(ValueError):
            demo.check(self.out,"a"*64)
        with self.assertRaises(FileExistsError):
            demo.produce(Path("stub"),self.out)
        for name in ("heads/D48.npy","data.json","timeline.html","digits.html","receipt.json"):
            target = self.out/name
            pristine = target.read_bytes()
            with self.subTest(name=name), self.assertRaises(ValueError):
                target.write_bytes(b"!" + pristine[1:])
                demo.check(self.out,pin)
            target.write_bytes(pristine)
        self.assertEqual(demo.check(self.out,pin),delivered)
        (self.out/"heads"/"extra.npy").touch()
        with self.assertRaises(ValueError):
            demo.check(self.out,pin)

    def test_reference_failure_never_publishes_receipt(self):
        with patch.object(demo.unlearn,"ridge_fit",return_value=np.ones((65,10))):
            with self.assertRaises(ValueError):
                demo.produce(Path("stub"),self.out)
        self.assertFalse((self.out/"receipt.json").exists())
        self.assertFalse((self.out/"digits.html").exists())
        self.assertEqual(demo.inspect_run(self.out/"display","digits")["status"],"failed")

    def test_near_tie_without_winner_change_is_rejected(self):
        parent = np.asarray([[1., 1.]])
        other = parent.copy()
        other[0,0] += 1e-10
        with self.assertRaises(ValueError):
            demo._verify(parent,other,np.asarray([[1.]]),np.array([0]))

    def test_duplicated_removals_stop_before_fit(self):
        items = records(384)
        groups = demo.digit_data.groups(items)
        groups[4] = groups[2]
        with patch.object(demo.digit_data,"groups",return_value=groups), \
             patch.object(demo.unlearn,"ridge_fit",side_effect=AssertionError):
            with self.assertRaises(ValueError):
                demo.produce(Path("stub"), self.out)
        self.assertFalse((self.out/"receipt.json").exists())
