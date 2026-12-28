"""Synthetic FP32 matrices only. No checkpoint, tokenizer or model call."""

from collections import OrderedDict
from hashlib import sha256
import json
import unittest

import numpy as np

from wsp_studio.residual_scores import ARMS, summarize


def fixture():
    ids, labels = [4, 1], [0, 1, 0, 1, -1, 1]
    roles = ["early", "late", "forget", "probe", "control", "probe"]
    parent = np.array([[0, 1, 0, 3, 2, 0],
                       [0, 1, 0, 0, 2, 0],
                       [0, 4, 0, 0, 1, 0],
                       [0, 3, 0, 0, 3, 0],
                       [0, 1, 0, 0, 1, 4],
                       [0, 2, 2, 0, 1, 0]], dtype=np.float32)
    early = parent.copy()
    early[0, 4] = 5
    full = early.copy()
    full[1, 1], full[2, 4], full[3, 4], full[4, 1] = 6, 6, 4, 6
    refit = full.copy()
    refit[2, 4], refit[4, 1], refit[5, 1] = 1, 1, 4
    return (OrderedDict(parent=parent, early=early, full=full, removed=refit.copy(), refit=refit,
                        restored=parent.copy(), reload=refit.copy(), cold=parent.copy()),
            ids, labels, roles)


class ResidualScores(unittest.TestCase):
    def test_strict_ties_subset_competitors_control_and_greedy_drift(self):
        result = summarize(*fixture())
        self.assertTrue(result["verified"])
        self.assertEqual(result["reference_max_error"], 0.)
        self.assertEqual(result["exact"]["parent"], [False, False, False, False, None, False])
        self.assertEqual(result["among"]["parent"], [True, False, False, False, None, True])
        self.assertEqual(result["ties"]["parent"], [False, False, False, True, False, True])
        self.assertEqual(result["margin"]["parent"], [-1., -1., -3., 0., None, 0.])
        self.assertEqual(result["among_margin"]["parent"], [1., -1., -3., 0., None, 1.])
        self.assertEqual(result["changed"]["refit"], [True, True, False, True, False, False])
        self.assertTrue(result["changed"]["full"][4])
        self.assertEqual(result["counts"]["full"]["control"]["graded"], 0)
        self.assertEqual(result["counts"]["full"]["control"]["changed"], 1)
        self.assertEqual(result["counts"]["refit"]["all"]["exact"], 3)
        self.assertEqual(result["counts"]["parent"]["probe"]["ties"], 2)
        self.assertEqual(result["counts"]["parent"]["probe"]["among_ties"], 1)
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
        for private in ("logits", "labels", "class_ids", "winners", "token_ids", "prompts"):
            self.assertNotIn(private, result)

    def test_transitions_count_both_sides_and_keep_control_drift(self):
        result = summarize(*fixture())
        t = result["transitions"]
        self.assertEqual(t["full_to_refit"]["forget"]["exact"]["losses"], [2])
        self.assertEqual(t["full_to_refit"]["control"]["changed"], [4])
        self.assertEqual(t["full_to_refit"]["all"]["exact"],
                         dict(gains=[5], losses=[2], kept=2, missed=1, net=0))
        self.assertEqual(t["early_to_refit"]["late"]["among"]["gains"], [1])
        self.assertEqual(t["parent_to_refit"]["all"]["changed"], [0, 1, 3])
        self.assertEqual(t["parent_to_refit"]["all"]["exact"]["gains"], [0, 1, 5])
        for name, groups in t.items():
            src = name.split("_to_")[0]
            for role, pair in groups.items():
                b, a = (result["counts"][arm][role] for arm in (src, "refit"))
                for kind in ("exact", "among"):
                    p = pair[kind]
                    self.assertEqual(p["net"], a[kind]-b[kind])
                    self.assertEqual(p["kept"] + p["missed"] + len(p["gains"]) + len(p["losses"]),
                                     a["graded"])

    def test_all_four_references_fail_closed_on_signed_zero_or_small_drift(self):
        references = dict(removed="refit", reload="removed", restored="parent", cold="parent")
        for arm, reference in references.items():
            matrices, ids, labels, roles = fixture()
            matrices[arm][0, 4] = np.nextafter(matrices[arm][0, 4], np.float32(100))
            result = summarize(matrices, ids, labels, roles)
            check = result["checks"][arm]
            self.assertFalse(result["verified"])
            self.assertEqual(check["reference"], reference)
            self.assertFalse(check["equal"])
            self.assertEqual(check["differing_rows"], [0])
            self.assertGreater(check["max_error"], 0)
            self.assertNotEqual(result["hashes"][arm], result["hashes"][reference])
        matrices, ids, labels, roles = fixture()
        matrices["removed"][0, 4] = matrices["reload"][0, 4] = -0.
        matrices["refit"][0, 4] = 0.
        result = summarize(matrices, ids, labels, roles)
        self.assertFalse(result["verified"])
        self.assertEqual(result["reference_max_error"], 0.)
        self.assertNotEqual(result["hashes"]["refit"], result["hashes"]["removed"])
        self.assertTrue(result["checks"]["reload"]["equal"])

    def test_off_target_even_when_all_reference_pairs_and_greedy_agree(self):
        for edits in (["early"], ["full"], ["removed", "refit", "reload"]):
            matrices, ids, labels, roles = fixture()
            for arm in edits:
                matrices[arm][0, 5] = -0.
                matrices[arm][4, 2] = -10.
            result = summarize(matrices, ids, labels, roles)
            self.assertFalse(result["verified"])
            self.assertTrue(all(v["equal"] for v in result["checks"].values()))
            for arm in edits:
                self.assertEqual(result["off_target"][arm], [1, 0, 0, 0, 1, 0])
                self.assertEqual(result["counts"][arm]["all"]["off_target"], 2)

    def test_layout_hashes_and_float32_extremes(self):
        matrices, ids, labels, roles = fixture()
        for arm, original in matrices.items():
            layout = original[:, ::-1].copy()[:, ::-1]
            layout.setflags(write=False)
            matrices[arm] = layout
        result = summarize(matrices, ids, labels, roles)
        for arm in ARMS:
            self.assertEqual(result["hashes"][arm], sha256(matrices[arm].tobytes(order="C")).hexdigest())
            self.assertFalse(matrices[arm].flags.writeable)
        hi = float(np.finfo(np.float32).max)
        huge = {a: np.array([[hi, -hi]], np.float32) for a in ARMS}
        huge["refit"][0, 0] = -hi
        with np.errstate(all="raise"):
            report = summarize(huge, [0, 1], [0], ["late"])
            self.assertEqual(report["reference_max_error"], 2*hi)
            self.assertEqual(report["margin"]["parent"], [2*hi])

    def test_bounds_types_missing_extra_reordered_and_nonfinite(self):
        x, ids, labels, roles = fixture()
        for wrong in (dict(reversed(x.items())), dict(x, extra=x["cold"]),
                      {k:v for k,v in x.items() if k != "restored"}):
            with self.assertRaises(ValueError):
                summarize(wrong, ids, labels, roles)
        for bad in (np.zeros((6, 2), np.float32), np.zeros(6, np.float32), x["cold"].astype(float),
                    np.ma.array(x["cold"]), np.full((6, 6), np.nan, np.float32),
                    np.full((6, 6), np.inf, np.float32)):
            with self.assertRaises(ValueError):
                summarize(dict(x, cold=bad), ids, labels, roles)
        for bad in ([4, 4], [4, -1], [4, 6], [1], [True, 4], [4, 1.], (4, 1)):
            with self.assertRaises(ValueError):
                summarize(x, bad, labels, roles)
        for bad in (labels[:-1], [True, *labels[1:]], [-1, *labels[1:]], [2, *labels[1:]],
                    [0]*6, np.array(labels)):
            with self.assertRaises(ValueError):
                summarize(x, ids, bad, roles)
        for bad in (roles[:-1], ["train", *roles[1:]], ["control", *roles[1:]]):
            with self.assertRaises(ValueError):
                summarize(x, ids, labels, bad)
        for n, v in ((129, 2), (1, 200001), (0, 2)):
            with self.assertRaises(ValueError):
                summarize({a:np.broadcast_to(np.float32(1), (n, v)) for a in ARMS},
                          [0, 1], [0]*n, ["early"]*n)


if __name__ == "__main__":
    unittest.main()
