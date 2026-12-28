"""Local synthetic CSVs, an independent scalar scorer and real offline exports."""

from contextlib import redirect_stderr, redirect_stdout
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

from wsp_studio import inspect_run, score_tables as scores


def scalar(values, gold, classes):
    best = max(values)
    return dict(winner=classes[values.index(best)], tie=values.count(best) > 1,
                hit=all(values[gold] > v for j, v in enumerate(values) if j != gold),
                margin=values[gold] - max(values[:gold] + values[gold+1:]))


class ScoreTables(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.data, self.out = self.root / "source", self.root / "review"
        self.paths = [self.data / (name + ".csv") for name in ("labels", "before", "after")]
        self.assertEqual(self.cli("sample", self.data)[0], 0)

    def cli(self, *args):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            code = scores.main(list(map(str, args)))
        return code, out.getvalue(), err.getvalue()

    def test_flat_sample_and_gate(self):
        before = [p.read_bytes() for p in self.paths]
        result = scores.compare(*self.paths)
        total = result["total"]
        self.assertEqual((total["before_correct"], total["after_correct"], total["net"]), (2, 2, 0))
        self.assertTrue(total["hidden"] and result["groups"]["protected"]["hidden"])
        self.assertEqual((total["losses"], total["gains"], total["wrong_to_wrong"]), (["01"], ["1"], ["03"]))
        self.assertEqual(total["ties_after"], ["01"])
        self.assertEqual(total["changed"], ["1", "03"])
        first = result["rows"][0]
        self.assertEqual(first["before"], dict(winner="red", hit=True, tie=False, margin=1))
        self.assertEqual(first["after"], dict(winner="red", hit=False, tie=True, margin=0))
        self.assertEqual(self.cli(*self.paths)[0], 0)
        code, out, err = self.cli(*self.paths, "--fail-on-loss")
        self.assertEqual((code, json.loads(out), err), (1, result, ""))
        self.assertEqual(self.cli(*self.paths[:2], self.paths[1], "--fail-on-loss")[0], 0)
        self.assertEqual(before, [p.read_bytes() for p in self.paths])

    def test_private_timeline_and_export_even_on_loss(self):
        code, out, err = self.cli(*self.paths, "--out", self.out, "--fail-on-loss")
        self.assertEqual((code, err), (1, ""))
        result = json.loads(out)
        self.assertEqual(result, json.loads((self.out / "report.json").read_bytes()))
        timeline = self.out / "display"
        self.assertEqual(len(list(timeline.iterdir())), 1)
        run = inspect_run(timeline, result["run"]["id"])
        self.assertEqual((run["status"], run["head"]), ("completed", result["run"]["head"]))
        pairs = [p for e in run["events"] for p in e["pairs"]]
        self.assertEqual(pairs, [dict(id=r["id"], group=r["group"], before=r["before"]["hit"],
                                      after=r["after"]["hit"]) for r in result["rows"]])
        html = (self.out / "report.html").read_bytes()
        self.assertEqual(sha256(html).hexdigest(), result["run"]["html_sha256"])
        self.assertIn(b"Content-Security-Policy", html)
        self.assertNotIn(b"__STUDIO_DATA__", html)
        self.assertIn(run["id"].encode(), html)
        self.assertNotIn(str(self.root).encode(), html)
        for path in [self.out, *self.out.rglob("*")]:
            self.assertEqual(path.stat().st_mode & 0o077, 0)
        for args in [("sample", self.data), (*self.paths, "--out", self.out)]:
            self.assertEqual(self.cli(*args)[0], 2)
        self.assertEqual((self.out / "report.html").read_bytes(), html)

    def test_permutations_against_scalar(self):
        rng = random.Random(47)
        names = ["01", "1", "blue, gray", 'quoted "name"', "α"]
        rows = [(f"k{i:03d}", f"group,{i%3}", rng.randrange(len(names))) for i in range(75)]
        matrix = [{k: [rng.randrange(-3, 3) for _ in names] for k, _, _ in rows} for _ in range(2)]

        def write(path, entries):
            with path.open("w", newline="", encoding="utf-8-sig") as fp:
                csv.writer(fp).writerows(entries)

        for _ in range(6):
            rng.shuffle(rows)
            write(self.paths[0], [["id", "group", "label"], *[[k, g, names[y]] for k, g, y in rows]])
            for side, values in enumerate(matrix):
                order = list(range(len(names)))
                if side:
                    rng.shuffle(order)
                content = [[k] + [vector[j] for j in order] for k, vector in values.items()]
                rng.shuffle(content)
                write(self.paths[side+1], [["id"] + [names[j] for j in order], *content])
            result = scores.compare(*self.paths)
            truth = [dict(id=k, group=g, label=names[y], before=scalar(matrix[0][k], y, names),
                          after=scalar(matrix[1][k], y, names)) for k, g, y in rows]
            self.assertEqual(result["rows"], truth)
            for group, stats in [(None, result["total"]), *result["groups"].items()]:
                subset = [r for r in truth if group is None or r["group"] == group]
                losses = [r["id"] for r in subset if r["before"]["hit"] and not r["after"]["hit"]]
                gains = [r["id"] for r in subset if r["after"]["hit"] and not r["before"]["hit"]]
                self.assertEqual((stats["losses"], stats["gains"]), (losses, gains))
                self.assertEqual(stats["hidden"], bool(losses and len(gains) >= len(losses)))
                self.assertEqual(stats["net"], len(gains) - len(losses))

    def invalid(self):
        before = [p.read_bytes() for p in self.paths]
        code, out, err = self.cli(*self.paths, "--out", self.out)
        self.assertEqual((code, out), (2, ""))
        self.assertTrue(err)
        self.assertFalse(self.out.exists())
        self.assertEqual([p.read_bytes() for p in self.paths], before)

    def test_manifest_and_score_populations_must_match_exactly(self):
        for path in self.paths:
            lines = path.read_bytes().splitlines(keepends=True)
            for change in (lines[:1], lines[:-1], [*lines, lines[1]],
                           [*lines[:-1], b"unknown," + lines[-1].split(b",", 1)[1]]):
                with self.subTest(path=path, last=change[-1]):
                    path.write_bytes(b"".join(change))
                    self.invalid()
            path.write_bytes(b"".join(lines))

    def test_strict_headers_labels_and_structure(self):
        for i, substitutions in enumerate((
            [(b"id,group,label", x) for x in (b"id,label,group", b"Id,group,label", b"id,group,y")] +
            [(b"protected", b""), (b"red", b"missing"), (b"01", b" 01"), (b"01", b"\xff")],
            [(b"id,red,blue,green", x) for x in (b"id,id,red,green", b"x,red,blue,green", b"id,red,red,green",
                                                 b"id,Red,blue,green", b"id,red,,green", b"id,red,blue, green")] +
            [(b"5,1,0", b"5,1"), (b"5,1,0", b"5,1,0,1"), (b"5,1,0", b'"open quote')],
        )):
            path = self.paths[i]
            original = path.read_bytes()
            for old, new in substitutions:
                with self.subTest(change=new):
                    path.write_bytes(original.replace(old, new, 1))
                    self.invalid()
            path.write_bytes(original)

    def test_decimal_precision_and_margin_range(self):
        path = self.paths[1]
        raw = path.read_text()
        for bad in ("", " NaN", "nan", "+inf", "1_0", "1e500", "1e-900", "1e+", "0x1", "0"*65,
                    "9007199254740993", "1.00000000000000001"):
            with self.subTest(value=bad):
                path.write_text(raw.replace("5,1,0", bad + ",1,0"))
                self.invalid()
        path.write_text(raw.replace("5,1,0", "1e308,-1e308,0"))
        self.invalid()
        path.write_text(raw.replace("5,1,0", ".5000,+1.50e1,-0"))
        self.assertEqual(scores.compare(*self.paths)["rows"][1]["before"]["margin"], 14.5)

    def test_bounded_regular_inputs(self):
        linked = self.root / "link.csv"
        linked.symlink_to(self.paths[0])
        huge = self.root / "huge.csv"
        with huge.open("xb") as output:
            output.seek(16 << 20)
            output.write(b"x")
        for bad in (self.root, linked, huge, self.root / "missing"):
            self.assertEqual(self.cli(bad, *self.paths[1:])[0], 2)
        self.paths[0].write_text("id,group,label\n" + "".join(f"{i},set,red\n" for i in range(4097)))
        with self.assertRaisesRegex(ValueError, "4096"):
            scores.compare(*self.paths)
        self.paths[0].write_text("id,group,label\n1,set,red\n")
        self.paths[1].write_text("id," + ",".join(map(str, range(129))) + "\n")
        with self.assertRaisesRegex(ValueError, "128"):
            scores.compare(*self.paths)

    def test_wrong_to_wrong_alone_never_trips_loss_gate(self):
        self.paths[0].write_text("id,group,label\n01,control,c\n")
        self.paths[1].write_text("id,a,b,c\n01,2,2,1\n")
        self.paths[2].write_text("id,c,b,a\n01,1,3,2\n")
        code, out, _ = self.cli(*self.paths, "--fail-on-loss")
        self.assertEqual(code, 0)
        results = json.loads(out)
        self.assertEqual(results["total"]["ties_before"], ["01"])
        self.assertEqual(results["total"]["wrong_to_wrong"], ["01"])
        self.assertEqual(results["rows"][0]["before"]["margin"], -1)

    def test_multievent_export_preserves_ids_at_the_page_boundary(self):
        ids = ["</script><x>"] + ["🚲"*92 + str(i) for i in range(384)]
        self.paths[0].write_text("id,group,label\n" + "".join(f"{i},set,z\n" for i in ids))
        for path in self.paths[1:]:
            path.write_text("id,a,z\n" + "".join(f"{i},0,1\n" for i in reversed(ids)))
        report = scores.compare(*self.paths, out=self.out)
        run = inspect_run(self.out / "display", report["run"]["id"])
        self.assertEqual([p["id"] for e in run["events"] for p in e["pairs"]], ids)
        self.assertNotIn(b"</script><x>", (self.out / "report.html").read_bytes())
