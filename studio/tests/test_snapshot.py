"""Synthetic display streams only. No model, actor, viewer or native process."""

from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from wsp_studio import record
from wsp_studio.snapshot import Snapshot


SECRET = "private-name-never-emit"


def new(root, key=SECRET):
    return record.Run(root, run_id=key, task=SECRET, actor=SECRET, title=SECRET,
                      kind=SECRET, model=SECRET, goal=SECRET)


def pair(i, before, after, group="target"):
    return dict(id=f"{SECRET}-{i}", group=group, before=before, after=after)


def change(**extra):
    data = dict(name=SECRET, before="a"*64, after="b"*64, shape=[10, 2], changed=3,
                max_abs=2., l2=2.5, relative=None)
    return dict(data, **extra)


def review(root):
    with new(root) as run:
        run.emit(SECRET, SECRET, note=SECRET, tags={SECRET: SECRET}, metrics={SECRET: 91919191},
                 plots=[dict(title=SECRET, x=[SECRET], y=[SECRET], z=[[81818181]])],
                 cost={SECRET: 71717171, "rows": 2})
        run.emit("verify", SECRET, changes=[change(), change(changed=4, max_abs=1., l2=3., relative=.1)],
                 cost={"rows": 3, "Actor calls": 1}, pairs=[
                     pair(11, True, False, "protected"), pair(22, False, True, "protected"),
                     pair(33, False, False, SECRET), pair(44, True, True), pair(55, None, True)])
        run.emit("compare", SECRET, pairs=[pair(33, True, None, SECRET), pair(11, False, True, "protected")])
    return Snapshot(root)


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.display = self.root/"display"

    def test_private_fields_never_forwarded_and_losses_stay_visible(self):
        s = review(self.display)
        catalog = s.catalog()
        item, = catalog["items"]
        self.assertEqual(item, dict(run="r000", status="completed", steps=3, cases=5, paired_steps=2,
                                    first_paired_step=2, last_paired_step=3, first_loss_step=2,
                                    cost={"rows": 5, "Actor calls": 1}, omitted_costs=1))
        first, second = s.trace("r000", 1), s.trace("r000", 2)
        self.assertEqual(first["action"], "other")
        self.assertEqual(first["counts"]["n"], 0)
        self.assertEqual(first["groups"], {})
        self.assertEqual(first["changes"]["tensors"], 0)
        self.assertEqual(second["action"], "verify")
        self.assertEqual(second["counts"], dict(n=5, fixed=1, lost=1, missed=1, kept=1, invalid=1,
                                                before_correct=2, after_correct=3))
        self.assertEqual(second["changes"], dict(tensors=2, changed_cells=7, max_abs=2., max_l2=3.,
                                                 max_relative=.1, missing_relative=1))
        protected = second["groups"]["protected"]
        self.assertEqual(protected["before_correct"], protected["after_correct"])
        self.assertEqual((protected["fixed"], protected["lost"]), (1, 1))
        self.assertEqual(second["groups"]["g0000"]["missed"], 1)
        items = s.pairs("r000", 2)
        history = s.history("r000", "c0000")
        for result in (catalog, first, second, items, history):
            self.assertEqual(result["digest"], s.digest)
            raw = json.dumps(result, allow_nan=False)
            for private in (SECRET, str(self.root), "a"*64, "b"*64, "71717171", "81818181", "91919191"):
                self.assertNotIn(private, raw)
        self.assertEqual([(row["step"], row["transition"]) for row in history["items"]],
                         [(2, "lost"), (3, "fixed")])
        self.assertEqual(s.pairs("r000", 3)["items"][0]["case_id"], "c0002")

    def test_cpu_costs_and_retention_groups_are_exact_names_only(self):
        costs = dict(fit_rows=21, deletion_rows=6, solves=3, probe_rows=80)
        more = dict(deletion_rows=0, probe_rows=40, relearn_rows=8, windows=2,
                    forwards=3, suffix_forwards=2, batches_started=1, branches_started=2,
                    active_tokens=16, padded_slots=24, token_slots=20, forecast_rows=3,
                    ablations=1, reverse_calls=1, reverse_rows=3, reverse_positions=24,
                    supports=4, systems=7, constraint_rows=2, projected_constraints=4,
                    physical_rows=8, cache_hits=1, host_replay_rows=4, recount_rows=4)
        with new(self.display) as run:
            run.emit("fit", SECRET, cost=dict(costs, deletion_rows_extra=999, Probe_rows=999))
            run.emit("verify", SECRET, cost=more, pairs=[
                pair(1, True, True, "retain"), pair(2, False, True, "forget-copy"),
                pair(3, False, False, "forget-unique"), pair(4, True, False, "retain-extra")])
        s = Snapshot(self.display)
        item, = s.catalog()["items"]
        self.assertEqual(item["cost"], dict(costs | more, deletion_rows=6, probe_rows=120))
        self.assertEqual(item["omitted_costs"], 2)
        self.assertEqual(s.trace("r000", 1)["cost"], costs)
        self.assertEqual(s.trace("r000", 2)["groups"]["retain"]["kept"], 1)
        self.assertEqual([r["group"] for r in s.pairs("r000", 2)["items"]],
                         ["retain", "forget-copy", "forget-unique", "g0000"])
        self.assertEqual(s.history("r000", "c0000")["items"][0]["group"], "retain")

    def test_filter_before_paging_and_case_history(self):
        s = review(self.display)
        for i, outcome in enumerate(("lost", "fixed", "missed", "kept", "invalid")):
            result = s.pairs("r000", 2, filter=outcome)
            self.assertEqual(result["total"], 1)
            self.assertEqual(result["counts"]["n"], 5)
            self.assertEqual(result["items"][0]["case_id"], f"c{i:04d}")
        self.assertEqual(s.pairs("r000", 1, filter="lost")["items"], [])
        first = s.pairs("r000", 2, limit=3)
        self.assertEqual(first["next_offset"], 3)
        last = s.pairs("r000", 2, offset=3, limit=3)
        self.assertIsNone(last["next_offset"])
        self.assertEqual(first["items"] + last["items"], s.pairs("r000", 2)["items"])
        self.assertEqual(s.pairs("r000", 2, offset=5)["items"], [])
        self.assertEqual(s.history("r000", "c0000", limit=1)["next_offset"], 1)
        self.assertEqual(s.history("r000", "c0000", offset=1)["items"][0]["step"], 3)

    def test_in_memory_freeze_and_result_mutation(self):
        with TemporaryDirectory() as scratch:
            s = review(scratch)
            prior = s.digest
            self.assertEqual(Snapshot(scratch, expected=prior).digest, prior)
            with new(scratch, "second"):
                pass
            with self.assertRaisesRegex(ValueError, "differs"):
                Snapshot(scratch, expected=prior)
        self.assertEqual(s.digest, prior)
        s.catalog()["items"][0]["cost"]["rows"] = -1
        s.trace("r000", 2)["changes"].clear()
        s.pairs("r000", 2)["items"][0]["before"] = False
        s.history("r000", "c0000")["items"][0]["action"] = "injected"
        self.assertEqual(s.catalog()["total"], 1)
        self.assertEqual(s.catalog()["items"][0]["cost"]["rows"], 5)
        self.assertEqual(s.trace("r000", 2)["changes"]["tensors"], 2)
        self.assertTrue(s.pairs("r000", 2)["items"][0]["before"])
        self.assertEqual(s.history("r000", "c0000")["items"][0]["action"], "verify")

    def test_digest_order_terminal_status_and_empty_run(self):
        new(self.display, "z").finish(failed=True)
        with new(self.display, "a") as run:
            run.emit("verify", "ok", pairs=[pair(1, True, True)])
        states = record.payload(self.display)["runs"]
        heads = [dict(id=r["id"], head=r["head"]) for r in states]
        digest = sha256(record.canonical(dict(format="wsp.snapshot.v1", heads=heads))).hexdigest()
        s = Snapshot(self.display, expected=digest)
        for i, row in enumerate(s.catalog()["items"]):
            self.assertEqual(row["status"], states[i]["status"])
            self.assertEqual(row["run"], f"r{i:03d}")
            if row["status"] == "failed":
                self.assertEqual(row["steps"], 0)
                with self.assertRaises(ValueError):
                    s.trace(row["run"], 1)
                with self.assertRaises(ValueError):
                    s.history(row["run"], "c0000")
        for bad in (digest.upper(), "0"*64, "z"*64, digest+" ", b"0"*64, True):
            with self.assertRaises(ValueError):
                Snapshot(self.display, expected=bad)

    def test_strict_tool_arguments_and_redacted_errors(self):
        s = review(self.display)
        for run in ("r0000", "r001", "r00", SECRET, "../"+SECRET, 0, {}, [], None):
            with self.assertRaises(ValueError) as caught:
                s.trace(run, 1)
            self.assertNotIn(SECRET, str(caught.exception))
        for step in (True, 1.0, 0, 4, -1, "2"):
            with self.assertRaises(ValueError):
                s.pairs("r000", step)
        for offset, limit in ((-1, 1), (True, 1), (0, True), (2, 1), (0, 0), (0, 17), (1.0, 1)):
            with self.assertRaises(ValueError):
                s.catalog(offset, limit)
        for case in ("c0005", SECRET, None, {}):
            with self.assertRaises(ValueError):
                s.history("r000", case)
        for choice in ("", "ALL", "unknown", 1, []):
            with self.assertRaises(ValueError):
                s.pairs("r000", 2, filter=choice)

    def test_mixed_incomplete_corrupt_and_unreadable_roots(self):
        with self.assertRaises(ValueError) as caught:
            Snapshot(self.root/SECRET)
        self.assertNotIn(SECRET, str(caught.exception))
        for mode in ("empty", "running", "hidden", "subdir", "bad-digest", "bad-line",
                     "wrong-name", "link", "linked-dir", "hard-link", "pipe", "huge"):
            with self.subTest(mode=mode):
                root = self.root/mode
                root.mkdir()
                if mode == "running":
                    new(root)
                elif mode != "empty":
                    run = new(root)
                    run.finish()
                    extra = root/"other.studio.jsonl"
                    if mode == "hidden":
                        (root/".DS_Store").write_bytes(b"x")
                    elif mode == "subdir":
                        extra.mkdir()
                    elif mode == "bad-digest":
                        run.path.write_bytes(run.path.read_bytes().replace(b"completed", b"failed"))
                    elif mode == "bad-line":
                        extra.write_bytes(b'{"path":"secret"}')
                    elif mode == "wrong-name":
                        extra.write_bytes(run.path.read_bytes())
                    elif mode == "link":
                        extra.symlink_to(run.path)
                    elif mode == "linked-dir":
                        link = self.root/"alias"
                        link.symlink_to(root, target_is_directory=True)
                        root = link
                    elif mode == "hard-link":
                        os.link(run.path, self.root/"linked")
                    elif mode == "pipe":
                        os.mkfifo(extra)
                    elif mode == "huge":
                        with extra.open("xb") as stream:
                            stream.truncate(record.MAX_RUN + 1)
                with self.assertRaises(ValueError) as caught:
                    Snapshot(root)
                self.assertNotIn(SECRET, str(caught.exception))
                self.assertNotIn(str(self.root), str(caught.exception))

    def test_catalog_64_stream_boundary(self):
        for i in range(64):
            new(self.display, f"sample-{i}").finish(failed=i % 2 == 1)
        s = Snapshot(self.display)
        self.assertEqual(s.catalog()["next_offset"], 10)
        self.assertEqual(s.catalog(offset=63)["items"][0]["run"], "r063")
        self.assertEqual(s.catalog(offset=64)["items"], [])
        new(self.display, "one-more").finish()
        with self.assertRaises(ValueError):
            Snapshot(self.display)

    def test_bounded_high_cardinality_report_and_numerical_totals(self):
        with new(self.display) as run:
            run.emit("inspect", "check", cost={"rows": 2**53-1, "Actor seconds": 1e308})
            run.emit("verify", "check", cost={"rows": 1, "Actor seconds": 1e308}, pairs=[
                pair(i, True, False, f"{SECRET}{i}") for i in range(4095)
            ]+[pair(4095, True, True, "protected")],
                changes=[change(shape=[2**53-1], changed=2**53-1), change()])
        s = Snapshot(self.display)
        totals = s.catalog()["items"][0]["cost"]
        self.assertIsNone(totals["Actor seconds"])
        self.assertIsNone(totals["rows"])
        report = s.trace("r000", 2)
        self.assertIsNone(report["changes"]["changed_cells"])
        self.assertEqual(len(report["groups"]), 16)
        self.assertEqual(report["omitted_groups"], 4080)
        self.assertEqual(report["groups"]["protected"]["kept"], 1)
        self.assertEqual(report["counts"]["lost"], 4095)
        self.assertLess(len(record.canonical(report)), 8192)
        page = s.pairs("r000", 2, offset=4094, filter="lost")
        self.assertEqual((page["items"][0]["case_id"], page["next_offset"]), ("c4094", None))
