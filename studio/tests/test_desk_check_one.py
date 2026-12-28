"""Only synthetic tables and the offline Open Weight Harness sample."""

import io
import itertools
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from wsp_studio import impact, score_tables

from wsp_studio.desk import check_one


class OneCheckTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "private-fixture"
        score_tables.sample(self.root)
        self.before = self.root / "before.csv"
        self.after = self.root / "after.csv"

    def invoke(self, endpoint="strict", reply="blue\n", *, argv=None):
        if argv is None:
            argv = ["--endpoint", endpoint, str(self.before), str(self.after)]
        stdin, stdout, stderr = io.StringIO(reply), io.StringIO(), io.StringIO()
        with patch("sys.stdin", stdin), redirect_stdout(stdout), redirect_stderr(stderr):
            try:
                code = check_one.main(argv)
            except SystemExit as exc:
                code = exc.code
        self.assertNotIn(str(self.root), stdout.getvalue() + stderr.getvalue())
        events = [json.loads(line) for line in stdout.getvalue().splitlines()]
        return code, events, stderr.getvalue(), stdin.read()

    def test_sample_disproves_the_largest_gap_suspicion(self):
        classes, ids, a, b = check_one._load(score_tables._read, self.before, self.after)
        self.assertEqual(classes, ["red", "blue", "green"])
        for endpoint, expected in (("strict", ["1", "03", "01"]), ("winner", ["1", "03"])):
            possible, chosen = check_one._nominate(impact, a, b, endpoint)
            self.assertEqual([ids[i] for i in possible], expected)
            self.assertEqual(ids[chosen], "1")
            code, events, _, remaining = self.invoke(endpoint, "blue\nred\n")
            self.assertEqual(code, 0)
            self.assertEqual(remaining, "red\n")
            self.assertEqual(events[0], dict(state="selected", endpoint=endpoint,
                                              id="1", rows=4, eligible=len(expected)))
            checked = events[1]
            self.assertFalse(checked["loss"])
            self.assertEqual(checked["unresolved"], len(expected)-1)
            self.assertEqual(checked["before"], dict(winner="red", tie=False, hit=False, margin=-4))
            self.assertEqual(checked["after"], dict(winner="blue", tie=False, hit=True, margin=3))

    def test_new_top_tie_can_lose_a_strict_hit_with_identical_winners(self):
        self.before.write_text("id,red,blue\n01,3,2\n")
        self.after.write_text("id,blue,red\n01,3,3\n")
        code, events, _, _ = self.invoke("strict", "red\n")
        self.assertEqual(code, 1)
        self.assertTrue(events[1]["loss"])
        self.assertEqual(events[1]["after"], dict(winner="red", tie=True, hit=False, margin=0))
        code, events, prompt, remaining = self.invoke("winner", "red\n")
        self.assertEqual((code, prompt, remaining), (0, "", "red\n"))
        self.assertEqual(events, [dict(state="none_possible", endpoint="winner",
                                       rows=1, eligible=0, unresolved=0)])

    def test_old_tie_can_only_lose_a_greedy_hit(self):
        self.before.write_text("id,red,blue\n01,2,2\n")
        self.after.write_text("id,blue,red\n01,3,1\n")
        self.assertEqual(self.invoke("strict")[1][0]["state"], "none_possible")
        code, events, _, _ = self.invoke("winner", "red\n")
        self.assertEqual(code, 1)
        self.assertTrue(events[1]["loss"])
        self.assertEqual(events[1]["before"], dict(winner="red", tie=True, hit=True, margin=0))

    def test_all_three_class_score_pairs_against_all_possible_truths(self):
        vectors = list(itertools.product((-1, 0, 1), repeat=3))
        a, b = zip(*itertools.product(vectors, repeat=2))
        for endpoint in ("strict", "winner"):
            def hit(row, gold):
                if endpoint == "winner":
                    return row.index(max(row)) == gold
                return all(row[gold] > score for j, score in enumerate(row) if j != gold)

            expected = [i for i, (u, v) in enumerate(zip(a, b))
                        if any(hit(u, k) and not hit(v, k) for k in range(3))]
            result, best = check_one._nominate(impact, a, b, endpoint)
            self.assertEqual(result, expected)
            self.assertEqual(best, max(expected, key=lambda i: max(a[i])-sorted(a[i])[-2]))

    def test_tied_nomination_follows_before_order_and_skip_reveals_no_scores(self):
        self.before.write_text("id,red,blue\nzz,2,1\naa,1,2\n")
        self.after.write_text("id,blue,red\naa,1,2\nzz,2,1\n")
        for reply in ("", "\n", "\nblue\n"):
            code, events, prompt, remaining = self.invoke(reply=reply)
            self.assertEqual(code, 3)
            self.assertEqual(events[0]["id"], "zz")
            self.assertEqual(events[1]["state"], "skipped")
            self.assertEqual(events[1]["unresolved"], 2)
            self.assertEqual(remaining, reply[1:])
            for token in ("red", "blue", "aa", "margin", "winner"):
                self.assertNotIn(token, json.dumps(events)+prompt)

    def test_input_errors_reveal_no_private_values_or_extra_answers(self):
        for reply in ("PrivateReply", " blue", "x"*97):
            code, events, error, remaining = self.invoke(reply=reply+"\nblue\n")
            self.assertEqual((code, remaining), (2, "blue\n"))
            self.assertEqual(len(events), 1)
            self.assertNotIn(reply, error)
            self.assertNotIn("before", events[0])
        for argv in ([str(self.before), str(self.after)],
                     ["--endpoint", str(self.root), str(self.before), str(self.after)],
                     ["--endpoint", "strict", str(self.root), str(self.after)]):
            code, events, _, remaining = self.invoke(argv=argv)
            self.assertEqual((code, events, remaining), (2, [], "blue\n"))

    def test_exact_ids_duplicate_classes_bad_values_and_overflow_fail_before_prompt(self):
        self.before.write_text("id,a,b\n01,1,0\n")
        for bad in ("id,a,b\n1,2,0\n", "id,a,c\n01,1,2\n", "id,a,a\n01,2,0\n",
                    "id,a,b\n01,1,2\n01,2,1\n", "id,a,b\n01,nan,0\n",
                    "id,a,b\n01,1.00000000000000001,1\n", "id,a,b\n01,-1e308,1e308\n"):
            self.after.write_text(bad)
            code, events, _, remaining = self.invoke()
            self.assertEqual((code, events, remaining), (2, [], "blue\n"))

    def test_no_files_are_written_or_copied(self):
        files = {p.name: p.read_bytes() for p in self.root.iterdir()}
        self.invoke()
        self.assertEqual({p.name: p.read_bytes() for p in self.root.iterdir()}, files)


if __name__ == "__main__":
    unittest.main()
