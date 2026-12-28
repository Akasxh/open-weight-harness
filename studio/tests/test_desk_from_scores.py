"""Synthetic integration tests for the Open Weight Harness score-table bridge."""

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from wsp_studio import score_tables
from wsp_studio.desk import from_scores as bridge, panel


_LABELS = """id,group,label
01,target,red
1,target,blue
_keep/x,protected,green
hold:old,protected,red
"""
_PARENT = """id,red,green,blue
hold:old,3,2,1
1,0,1,2
_keep/x,0,1,2
01,1,1,0
"""
_A = """id,blue,red,green
01,0,3,1
1,3,1,2
_keep/x,0,0,2
hold:old,0,2,2
"""
_B = """id,green,red,blue
_keep/x,2,2,0
hold:old,1,3,2
1,0,0,2
01,0,3,0
"""


class FromScores(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.labels = self.write("sensitive-labels", _LABELS)
        self.before = self.write("sensitive-before", _PARENT)
        self.a = self.write("sensitive-a", _A)
        self.b = self.write("sensitive-b", _B)
        self.options = {"A": self.a, "B": self.b}
        self.out = self.root / "private.json"

    def write(self, name, text):
        path = self.root / name
        with path.open("x", encoding="utf-8") as stream:
            stream.write(text)
        return path

    def cli(self, *args):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = bridge.main([str(self.labels), str(self.before), *args, "--out", str(self.out)])
        for private in ("sensitive", str(self.root), "_keep/x", "hold:old", "red", "blue"):
            self.assertNotIn(private, out.getvalue() + err.getvalue())
        return code, out.getvalue(), err.getvalue()

    def test_exact_ids_permuted_rows_and_columns_strict_ties(self):
        result = bridge.job(self.labels, self.before, self.options)
        self.assertEqual(result, {
            "target": {"01": 0, "1": 1},
            "protected": {"_keep/x": 0, "hold:old": 1},
            "actions": {"A": {"01": 1, "1": 1, "_keep/x": 1, "hold:old": 0},
                        "B": {"01": 1, "1": 1, "_keep/x": 0, "hold:old": 1}},
        })
        for mask in (result["target"], result["protected"], *result["actions"].values()):
            self.assertTrue(all(type(hit) is int for hit in mask.values()))
        empty = bridge.job(self.labels, self.before, {})
        self.assertEqual(empty, result | {"actions": {}})

    def test_cli_output_digests_scope_and_no_overwrite(self):
        code, stdout, stderr = self.cli("A=" + str(self.a), "B=" + str(self.b), "--min-gain", "1")
        self.assertEqual((code, stderr), (0, ""))
        info = json.loads(stdout)
        expected = [sha256(x.read_bytes()).hexdigest() for x in (self.labels, self.before, self.a, self.b)]
        self.assertEqual(info["input_sha256"], dict(labels=expected[0], before=expected[1], candidates=expected[2:]))
        raw = self.out.read_bytes()
        self.assertEqual(self.out.stat().st_mode & 0o077, 0)
        task = panel.loads(raw)
        self.assertEqual(task["rivals"], {"hold": {"hits": [], "margin": 1}})
        self.assertFalse(task["sign_test"])
        report = panel.audit(task, details=True)
        self.assertEqual(report["verdict"], "OPEN")
        actions = report["details"]["demo"]["actions"]
        self.assertEqual(actions["A"]["protected_losses"], ["hold:old"])
        self.assertFalse(actions["A"]["qualifies"])
        self.assertTrue(actions["B"]["qualifies"])
        self.assertEqual(self.cli("B=" + str(self.b))[0], 2)
        self.assertEqual(self.out.read_bytes(), raw)

    def test_empty_menu_and_custom_job(self):
        self.assertEqual(self.cli("--job", "other:1", "--min-gain", "2")[0], 0)
        task = panel.loads(self.out.read_bytes())
        self.assertEqual(task["jobs"]["other:1"]["actions"], {})
        self.assertEqual(task["min_gain"], 2)
        self.assertEqual(panel.audit(task)["verdict"], "BLOCKED")

    def test_malformed_tables(self):
        for i, invalid in enumerate((
            _A + "01,1,0,0\n", _A.replace("01,0,3,1\n", ""), _A.replace("01,", "extra,"),
            _A.replace("red", "blue"), _A.replace("green", "purple"),
            _A.replace("0,3,1", "0,1.0000000000000000001,1"),
        )):
            with self.subTest(case=i), self.assertRaises(ValueError):
                bridge.job(self.labels, self.before, {"ok": self.a, "bad": self.write(str(i), invalid)})
        for i, bad in enumerate((_LABELS.replace("target", "other"),
                                 _LABELS.replace("protected", "target"), _LABELS + "01,target,red\n")):
            with self.assertRaises(ValueError):
                bridge.job(self.write(f"group{i}", bad), self.before, self.options)

    def test_reject_nonpanel_ids_and_duplicate_names(self):
        def remask(raw):
            return raw.replace("01,", "not anonymous,")

        with self.assertRaises(ValueError):
            bridge.job(self.write("badlabels", remask(_LABELS)), self.write("badparent", remask(_PARENT)),
                       {"A": self.write("badoption", remask(_A))})
        with self.assertRaises(ValueError):
            bridge.job(self.labels, self.before, {str(i): self.a for i in range(65)})
        for args in (("A=" + str(self.a), "A=" + str(self.b)), ("not valid=" + str(self.b),),
                     ("--job", "sensitive user"), ("--min-gain", "0"), ("--unknown=sensitive",)):
            with self.subTest(args=args):
                code, stdout, stderr = self.cli(*args)
                self.assertEqual((code, stdout), (2, ""))
                self.assertTrue(stderr)
                self.assertFalse(self.out.exists())

    def test_midflight_parent_change_preserving_winners_is_rejected(self):
        compare = score_tables.compare

        def change(*paths):
            result = compare(*paths)
            self.before.write_text(_PARENT.replace("3,2,1", "3,2,0"), encoding="utf-8")
            return result

        with patch.object(score_tables, "compare", side_effect=change):
            self.assertEqual(self.cli("A=" + str(self.a), "B=" + str(self.b))[0], 2)
        self.assertFalse(self.out.exists())

    def test_pin_every_input_before_first_option_and_recheck_after_audit(self):
        compare = score_tables.compare

        def change_next(*paths):
            result = compare(*paths)
            self.b.write_text(_B + " ", encoding="utf-8")
            return result

        with patch.object(score_tables, "compare", side_effect=change_next) as spy:
            with self.assertRaises(ValueError):
                bridge.job(self.labels, self.before, self.options)
            self.assertEqual(spy.call_count, 1)
        audit = panel.audit

        def change_labels(task):
            result = audit(task)
            self.labels.write_text(_LABELS.replace("target", "protected"), encoding="utf-8")
            return result

        with patch.object(panel, "audit", side_effect=change_labels):
            self.assertEqual(self.cli("A=" + str(self.a))[0], 2)
        self.assertFalse(self.out.exists())

    def test_report_parent_label_and_role_must_remain_identical(self):
        compare = score_tables.compare
        for key in ("label", "group", "before"):
            def inconsistent(*paths):
                report = compare(*paths)
                if paths[2] == self.b:
                    row = report["rows"][0]
                    if key == "before":
                        row[key]["margin"] = -1.0
                    else:
                        row[key] = "blue" if key == "label" else "protected"
                return report

            with patch.object(score_tables, "compare", side_effect=inconsistent), self.assertRaises(ValueError):
                bridge.job(self.labels, self.before, self.options)

    def test_symlinks_size_and_output_refusal(self):
        link = self.root / "alias"
        link.symlink_to(self.a)
        with self.assertRaises(ValueError):
            bridge.job(self.labels, self.before, {"A": link})
        large = self.root / "large"
        with large.open("xb") as stream:
            stream.seek(16 << 20)
            stream.write(b"x")
        with self.assertRaises(ValueError):
            bridge.job(self.labels, self.before, {"A": large})
        self.assertEqual(panel.MAX_BYTES, 8 << 20)
        with patch.object(panel, "MAX_BYTES", 128):
            self.assertEqual(self.cli("A=" + str(self.a))[0], 2)
        self.assertFalse(self.out.exists())
        self.out.symlink_to(self.before)
        self.assertEqual(self.cli("A=" + str(self.a))[0], 2)
        self.assertEqual(self.before.read_text(), _PARENT)


if __name__ == "__main__":
    unittest.main()
