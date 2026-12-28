"""Exercise the exact public editor tutorial in a private scratch directory."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from wsp_studio import inspect_run


class EditorBrief(unittest.TestCase):
    def test_scripted_rollback_and_replay(self):
        studio = Path(__file__).resolve().parents[1]
        guide = (studio / "docs/editor-brief.md").read_text(encoding="utf-8")
        block, = (part.split("```", 1)[0] for part in guide.split("```sh\n")[1:])
        args = shlex.split(block)
        self.assertEqual(args[:3], [".venv/bin/python", "-B", "-c"])
        self.assertEqual(len(args), 4)

        with TemporaryDirectory() as tmp:
            scratch = Path(tmp).resolve()
            env = dict(os.environ, PYTHONPATH=str(studio.parent), TMPDIR=str(scratch),
                       OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", HF_HUB_OFFLINE="1")
            demo = subprocess.run([sys.executable, *args[1:]], input="\n\n", cwd=scratch,
                                  env=env, text=True, capture_output=True, timeout=30)
            self.assertEqual(demo.returncode, 0, demo.stderr)
            self.assertIn("http://127.0.0.1:", demo.stdout)
            self.assertIn("verified abstained", demo.stdout)
            self.assertIn("replay 8", demo.stdout)
            work, = scratch.glob("editor-brief-*")
            self.assertFalse(work.stat().st_mode & 0o077)
            out = work / "operator"
            self.assertEqual({p.name for p in out.iterdir()}, {"receipt.json"})
            receipt = json.loads((out / "receipt.json").read_text())
            self.assertTrue(receipt["scripted"])
            self.assertEqual(receipt["decision"], "abstained")
            self.assertEqual(receipt["base"], receipt["current"])
            self.assertEqual(receipt["cost"], dict(turns=5, tries=1, invalid_turns=0,
                             logical_rows=8, started_rows=8, completed_rows=8, failed_rows=0))
            run = inspect_run(work / "display", receipt["id"])
            self.assertEqual(run["head"], receipt["head"])
            self.assertIn(f"Terminal receipt {run['id']} {run['head']}", demo.stdout)
            baseline, trial = [ev["pairs"] for ev in run["events"] if ev["pairs"]]
            self.assertEqual([r["id"] for r in trial], [r["id"] for r in baseline])
            protected = [r for r in trial if r["group"] == "protected"]
            self.assertEqual([sum(r[k] for r in protected) for k in ("before", "after")], [2, 2])
            self.assertEqual([r["id"] for r in protected if r["before"] and not r["after"]],
                             ["row-002"])
