"""Exercise the tag CLI with synthetic arrays and stubbed observations only."""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from wsp_studio import swap_lab, tag_lab as lab, tag_patch, tag_trials
from wsp_studio.record import canonical, parse


def call(*args):
    stdout, stderr = StringIO(), StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        try:
            code = lab.main([str(a) for a in args])
        except SystemExit as e:
            code = e.code
    return code, stdout.getvalue(), stderr.getvalue()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


_IDS = [12, 1, 10, 4, 3, 2, 7]
_PARENT = dict(state_sha256="d"*64, tied=True, same_parameter=True, model_type="qwen2",
               vocab_size=31, hidden_size=16, input_name="model.embed_tokens.weight",
               output_name="lm_head.weight")


class _Fixture:
    training = False
    rows = None
    config = type("Config", (), {"vocab_size": 31})


@contextmanager
def _branch(artifact, fixture):
    fixture.rows = artifact.values
    proof = dict(parent_sha256=_PARENT["state_sha256"], restored_sha256=_PARENT["state_sha256"],
                 branch_sha256=artifact.head, branch_tied=False, cells=7*16, tied=True,
                 digest=artifact.digest, source=artifact.source, head=artifact.head, cost=artifact.cost)
    try:
        yield proof
    finally:
        fixture.rows = None


def _observe(fixture, seq):
    # A one-hot table supplies deterministic traces, including an out-of-tag parent winner.
    row = [s[0] for s in seq]
    z = np.zeros((len(row), 31), dtype=np.float32)
    z[:, 30] = 1
    if fixture.rows is not None:
        z[:, _IDS] = fixture.rows[:, row].T
    return np.eye(16, dtype=np.float32)[row], z


class TagCli(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.case, self.out = self.root / "case.json", self.root / "session"
        self.snapshot = self.root / "snapshot"
        self.snapshot.mkdir()
        code, output, error = call("sample", self.case)
        self.assertEqual((code, error), (0, ""))
        self.assertEqual(parse(output), {"case_sha256": digest(self.case)})

    def run_fixture(self, *, protected_error=False, watch=False):
        loads, sides = [], []

        def load(folder):
            loads.append(folder)
            return _Fixture(), None

        def inputs(_tok, _labels, prompts, _vocab):
            sides.append(len(prompts))
            if len(prompts) == 16:
                indices = range(16)
            else:
                self.assertTrue((self.out / "private" / "commitment.json").is_file())
                self.assertEqual(len(list((self.out / "private").glob("*.tag"))), 8)
                indices = [0, 1, 4, 2 if protected_error else 5, 8, 9, 12, 13]
            return _IDS, [[i, 0] if i % 2 else [i] for i in indices]

        @contextmanager
        def observe(path, enabled):
            self.assertEqual(path, (self.out / "display").resolve())
            self.assertIs(enabled, watch)
            yield None

        with patch.dict(os.environ), patch.object(lab, "_cpu", new=lambda _: None), \
             patch("wsp_studio.editor._watch", new=observe), patch.object(swap_lab, "load_local", new=load), \
             patch.object(tag_trials.lm, "identity", new=lambda _: _PARENT.copy()), \
             patch.object(tag_trials.lm, "inputs", new=inputs), \
             patch.object(tag_trials.lm, "parent_rows", new=lambda *_: np.zeros((7, 16), dtype=np.float32)), \
             patch.object(tag_trials.lm, "forward", new=_observe), patch.object(tag_trials, "_direct", new=_observe), \
             patch.object(tag_patch.TagPatch, "branch", new=_branch):
            from studio.tests.test_entry import call as entry
            args = ["tags", "run", self.case, self.out, "--model-dir", self.snapshot]
            code, output, error = entry(*args, *(["--watch"] if watch else []))
            self.assertEqual((code, error), (0, ""))
            result = parse(output)
        self.assertEqual(sides, [16, 8, 16, 8])
        self.assertEqual(loads, [self.snapshot.resolve()] * 2)
        self.assertEqual(result["receipt_sha256"], digest(self.out / "receipt.json"))
        return result

    def test_help_and_sample_do_not_require_numeric_or_model_packages(self):
        for args in (["--help"], ["sample", str(self.root / "plain.json")]):
            run = subprocess.run([sys.executable, "-B", "-W", "error", "-S", "-m", "wsp_studio.tag_lab", *args],
                                 cwd=Path(lab.__file__).resolve().parents[1], capture_output=True, check=False)
            self.assertEqual((run.returncode, run.stderr), (0, b""))
        self.assertEqual(digest(self.case), digest(self.root / "plain.json"))
        self.assertEqual(self.case.stat().st_mode & 0o777, 0o600)
        before = digest(self.case)
        self.assertEqual(call("sample", self.case)[0], 2)
        self.assertEqual(before, digest(self.case))

    def test_private_replay_check_and_witnessed_resolution(self):
        result = self.run_fixture(watch=True)
        expected = result["receipt_sha256"]
        self.assertEqual(result["totals"]["eligible"], 7)
        self.assertEqual(result["work"]["rows"], 432)
        self.assertEqual(result["work"]["calls"], 36)
        self.assertEqual(result["work"]["argmax_rows"], 384)
        self.assertEqual(result["work"]["model_identity_hashes"], 52)
        self.assertEqual(result["work"]["tie_rows"], 0)
        self.assertEqual(call("run", self.case, self.out, "--model-dir", self.snapshot)[0], 2)
        for path in [self.out, *self.out.rglob("*")]:
            self.assertEqual(path.stat().st_mode & 0o077, 0)
        for file in ("tags.html", "timeline.html", "report.json", "receipt.json"):
            data = (self.out / file).read_text()
            self.assertNotIn(str(self.root), data)
            for topic in parse(self.case.read_bytes())["topics"]:
                for text in topic["examples"] + topic["checks"]:
                    self.assertNotIn(text, data)
        files = {p: digest(p) for p in self.out.rglob("*") if p.is_file()}
        with patch.object(swap_lab, "load_local", side_effect=AssertionError), \
             patch.object(tag_patch.TagPatch, "branch", side_effect=AssertionError):
            code, out, err = call("check", self.case, self.out, "--expected", expected)
            self.assertEqual((code, err, parse(out)), (0, "", result))
            original = tag_trials.route.resolve
            with patch.object(tag_trials.route, "resolve", wraps=original) as selector:
                code, out, err = call("resolve", self.out, "--expected", expected, "--roles", "101")
            witnessed, roles = selector.call_args.args
            self.assertEqual(roles, "101")
            self.assertEqual(set(witnessed), set(tag_trials.STATES))
            self.assertEqual(witnessed["101"], [_IDS[j] for j in (0, 4, 2, 6)])
            self.assertEqual((code, err), (0, ""))
            decision = parse(out)
            self.assertEqual(decision["decision"], "approved")
            self.assertEqual(decision["review"]["restored"], [2, 0, 2])
            self.assertEqual(decision["patch"], "private/demo-101.tag")
            self.assertEqual(decision["patch_sha256"], digest(self.out / decision["patch"]))
            self.assertNotIn(str(self.root), out)
            for roles, decision in (("000", "no_change"), ("?", "abstain"), ("1?1", "abstain")):
                item = lab.resolve(self.out, expected, roles)
                self.assertEqual(item["decision"], decision)
                self.assertNotIn("patch", item)
                self.assertNotIn("patch_sha256", item)
        self.assertEqual(files, {p: digest(p) for p in self.out.rglob("*") if p.is_file()})

    def test_protected_wrong_answer_is_still_protected(self):
        result = self.run_fixture(protected_error=True)
        self.assertGreater(result["totals"]["blocked"], 0)
        item = lab.resolve(self.out, result["receipt_sha256"], "100")
        self.assertEqual(item["decision"], "abstain")
        self.assertEqual(item["review"]["retained_changes"], 1)
        self.assertNotIn("patch", item)
        self.assertNotIn("patch_sha256", item)

    def test_every_artifact_is_bound_even_for_an_unselected_branch(self):
        pin = self.run_fixture()["receipt_sha256"]
        for path in self.out.rglob("*"):
            if path.is_file():
                with self.subTest(artifact=path.name):
                    raw = path.read_bytes()
                    path.write_bytes(raw + b" ")
                    self.assertEqual(call("resolve", self.out, "--expected", pin, "--roles", "101")[0], 2)
                    path.write_bytes(raw)
        self.case.write_bytes(self.case.read_bytes() + b" ")
        self.assertEqual(call("check", self.case, self.out, "--expected", pin)[0], 2)
        self.assertEqual(lab.resolve(self.out, pin, "101")["decision"], "approved")
        for bogus in ("a"*64, "", "wrong"):
            self.assertEqual(call("resolve", self.out, "--expected", bogus, "--roles", "101")[0], 2)
        self.assertEqual(call("resolve", self.out, "--expected", pin, "--roles", "1100")[0], 2)

    def test_recomputed_totals_and_consistency_even_if_rehashed(self):
        self.run_fixture()
        receipt = self.out / "receipt.json"
        report = self.out / "report.json"
        original, evidence = receipt.read_bytes(), report.read_bytes()
        for field in ("totals", "work", "display", "restoration", "winner"):
            with self.subTest(field=field):
                proof, data = parse(original), parse(evidence)
                row = data["trials"]["demo"]["branches"]["111"]
                if field == "totals":
                    proof["totals"]["eligible"] -= 1
                elif field == "work":
                    proof["work"]["rows"] = data["work"]["rows"] = 431
                elif field == "display":
                    data["display"]["catalogs"][0]["branches"]["111"]["verified"] = False
                elif field == "restoration":
                    row["proof"]["restored_sha256"] = "3"*64
                else:
                    row["winners"][-1] = data["display"]["catalogs"][0]["branches"]["111"]["winners"][-1] = 21
                report.write_bytes(canonical(data) + b"\n")
                proof["report_sha256"] = digest(report)
                receipt.write_bytes(canonical(proof) + b"\n")
                self.assertEqual(call("check", self.case, self.out, "--expected", digest(receipt))[0], 2)

    def test_invalid_input_and_cli_errors_do_not_leak_paths(self):
        alias = self.root / "link.json"
        alias.symlink_to(self.case)
        private = self.root / "DO-NOT-ECHO"
        private.symlink_to(self.root, target_is_directory=True)
        with patch.object(lab, "_cpu") as cpu:
            self.assertEqual(call("sample", alias)[0], 2)
            self.assertEqual(call("sample", private / "new.json")[0], 2)
            self.assertEqual(call("run", alias, self.out, "--model-dir", self.snapshot)[0], 2)
            self.assertEqual(call("run", self.case, self.snapshot/"run", "--model-dir", self.snapshot)[0], 2)
            for bad in (b'{"id":1,"id":2}', b'[]', b'{"id":NaN}', b"x"*(1 << 20) + b"x"):
                self.case.write_bytes(bad)
                self.assertEqual(call("run", self.case, self.out, "--model-dir", self.snapshot)[0], 2)
            cpu.assert_not_called()
        self.assertFalse(self.out.exists())
        for args in (("check", self.case, private, "--expected", "secret"), ("bogus", private)):
            code, out, err = call(*args)
            self.assertEqual((code, out), (2, ""))
            self.assertNotIn("DO-NOT-ECHO", err)
            self.assertNotIn("secret", err)

    def test_failed_loader_emits_no_receipt_or_private_output(self):
        def fail(path):
            print(path)
            print(path, file=sys.stderr)
            raise RuntimeError(str(path))

        args = ("run", self.case, self.out, "--model-dir", self.snapshot)
        with patch.dict(os.environ), patch.object(lab, "_cpu", new=lambda _: None), \
             patch.object(swap_lab, "load_local", new=fail):
            code, output, error = call(*args)
        self.assertEqual((code, output), (2, ""))
        self.assertNotIn(str(self.snapshot.resolve()), error)
        self.assertFalse((self.out / "receipt.json").exists())
        self.assertEqual(len(list((self.out / "display").glob("*.studio.jsonl"))), 1)

    def test_linked_or_public_artifacts_are_rejected(self):
        pin = self.run_fixture()["receipt_sha256"]
        page = self.out / "tags.html"
        page.chmod(0o644)
        self.assertEqual(call("check", self.case, self.out, "--expected", pin)[0], 2)
        page.chmod(0o600)
        folder = self.out / "private"
        saved = self.root / "saved"
        folder.rename(saved)
        folder.symlink_to(saved, target_is_directory=True)
        self.assertEqual(call("resolve", self.out, "--expected", pin, "--roles", "101")[0], 2)


if __name__ == "__main__":
    unittest.main()
