"""Focused tests for cross-platform fixes (record/Run on Windows, pyproject metadata)."""

from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib
import unittest

from wsp_studio import Run, inspect_run


REPO = Path(__file__).resolve().parents[2]


class TestPlatformFixes(unittest.TestCase):
    def test_pyproject_requires_python_includes_311(self):
        data = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
        req = data["project"]["requires-python"]
        # The fix loosened the floor to support Python 3.11 on Windows.
        self.assertIn(">=3.11", req)
        # Must not be pinned to 3.12-only anymore.
        self.assertNotIn(">=3.12,<3.13", req.replace(" ", ""))

    def test_run_create_emit_finish_roundtrip(self):
        # Exercises cross-platform file locking/read/write (msvcrt on Windows,
        # fcntl on POSIX) and the seek+read fallback (no os.pread dependency).
        fields = dict(task="platform", title="Record smoke", model="Fixture",
                      actor="Test", kind="Fixture", goal="Cross-platform Run().")
        with TemporaryDirectory() as root:
            with Run(root, **fields) as run:
                run.emit("inspect", "Started", "Cross-platform create/emit.",
                         metrics={"Rows": 2}, tags={"op": "smoke"})
                emit_head = run.emit("capture", "Finished step", metrics={"Sites": 1})
                state = run.data()
                self.assertEqual(state["status"], "running")
                self.assertEqual(len(state["events"]), 2)
                self.assertEqual(state["events"][-1]["metrics"]["Sites"], 1)

            # finish() ran via context manager; inspect/read path must also work.
            loaded = inspect_run(root, run.id)
            self.assertEqual(loaded["status"], "completed")
            self.assertEqual(loaded["head"], run.head)
            # finish() appends a terminal record, so head advances past last emit.
            self.assertNotEqual(loaded["head"], emit_head)
            self.assertEqual(len(loaded["events"]), 2)

            # Attach exercises the locked read+stale-head guard on this platform.
            reopened = Run(root, **{**fields, "run_id": "attached"})
            reopened.emit("inspect", "one")
            mid = reopened.head
            attached = Run.attach(root, "attached", expected=mid)
            attached.emit("inspect", "two")
            attached.finish()
            final = inspect_run(root, "attached")
            self.assertEqual(final["status"], "completed")
            self.assertEqual([e["title"] for e in final["events"]], ["one", "two"])