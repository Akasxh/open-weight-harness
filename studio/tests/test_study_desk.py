"""Public fixtures, one tiny offline readout double and real optional MCP pipes."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase, skipUnless
from unittest.mock import patch

from wsp_studio.record import canonical, parse
from wsp_studio.study import Study
from wsp_studio.study_desk import StudyDesk

try:
    MCP = version("mcp") == "2.4.1"
except PackageNotFoundError:
    MCP = False

TRY = {"op": "try", "edit": {"feature": 0, "class": 1, "value": 1.25}}
COMMIT = {"op": "commit", "trial": 1}
STOP = {"op": "abstain"}


class StudyDeskTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())) / "operator-only"

    def plan(self, name="repair", timeout=10):
        return Study.create(name, self.root, actor_id="test", stdio_timeout=timeout, transport="mcp")

    def open(self, job, **opts):
        return StudyDesk(job.root, expected_plan=job.plan_sha256, **opts)

    def progress(self, desk):
        with desk._condition:
            self.assertTrue(desk._condition.wait_for(lambda: desk.status()["state"] != "running", 5))
        return desk.status()

    def test_requires_a_fresh_pinned_mcp_plan(self):
        for mode in ("script", "python", "stdio"):
            job = Study.create("repair", self.root / mode, actor_id=None if mode == "script" else "external",
                               stdio_timeout=10 if mode == "stdio" else None)
            with self.assertRaises(ValueError):
                self.open(job)
            self.assertEqual(Study.status(job.root)["status"], "planned")
        job = Study.create("repair", self.root / "mcp", actor_id="x", stdio_timeout=10, transport="mcp")
        with self.assertRaises(ValueError):
            StudyDesk(job.root, expected_plan="0" * 64)
        with self.assertRaises(ValueError):
            self.open(job, model_dir=self.root)
        with self.open(job) as desk:
            self.assertEqual(desk.status()["state"], "ready")
            self.assertFalse(desk.act("0" * 64, STOP)["ok"])
        self.assertEqual(Study.status(job.root)["status"], "planned")

    def test_competing_actions_advance_once_and_reads_are_detached(self):
        job = self.plan()
        with self.open(job) as desk, ThreadPoolExecutor(2) as callers:
            desk.start()
            first = self.progress(desk)
            first["packet"].clear()
            self.assertIn("actions", desk.status()["packet"])
            self.assertFalse(desk.start()["ok"])
            replies = list(callers.map(lambda _: desk.act(first["parent"], TRY), range(2)))
            self.assertEqual(sum(r["ok"] for r in replies), 1)
            second = self.progress(desk)
            self.assertEqual(second["turn"], 2)
            self.assertNotEqual(second["parent"], first["parent"])
            self.assertFalse(desk.act(first["parent"], STOP)["ok"])
            self.assertEqual(desk.status(), second)
            desk.act(second["parent"], COMMIT)
            final = self.progress(desk)
            self.assertEqual(final["verdict"], "supported")
            self.assertFalse(desk.act(second["parent"], COMMIT)["ok"])
        check = Study.check(job.root, expected=final["receipt_sha256"])
        self.assertEqual(check["spent"]["turns"], 2)
        self.assertEqual(check["replay_actor_calls"], 0)
        with self.assertRaises(ValueError):
            self.open(job)

    def test_invalid_decision_is_final_and_charged(self):
        job = self.plan()
        with self.open(job) as desk:
            desk.start()
            parent = self.progress(desk)["parent"]
            desk.act(parent, {"op": "commit", "trial": 1, "path": "private-marker"})
            result = self.progress(desk)
            self.assertEqual(result["state"], "failed")
            self.assertFalse(desk.act(parent, STOP)["ok"])
        self.assertNotIn(b"private-marker", (self.root / "journal.jsonl").read_bytes() + canonical(result))
        self.assertEqual(Study.status(self.root)["reserved"]["turns"], 1)
        self.assertFalse((self.root / "receipt.json").exists())

    def test_timeout_and_disconnect_release_the_waiting_worker(self):
        for reason in ("timeout", "actor_disconnected"):
            job = Study.create("heads", self.root / reason, actor_id="x", stdio_timeout=1, transport="mcp")
            with self.open(job) as desk:
                desk.start()
                packet = self.progress(desk)
                self.assertEqual(desk.status(), packet)
                if reason == "timeout":
                    desk._worker.join(3)
                    self.assertFalse(desk.act(packet["parent"], STOP)["ok"])
            self.assertFalse(desk._worker.is_alive())
            self.assertEqual(desk.status()["state"], "failed")
            status = Study.status(job.root)
            self.assertEqual(status["reason"], reason)
            self.assertEqual(status["reserved"]["turns"], 1)
            self.assertFalse((job.root / "receipt.json").exists())

    def test_slow_start_and_mismatched_receipt_withhold_verdict(self):
        job = self.plan()
        release = Event()
        original = Study.run

        def delayed(instance, **kwargs):
            release.wait(3)
            return dict(original(instance, **kwargs), receipt_sha256="0" * 64)

        with patch.object(Study, "run", delayed), self.open(job) as desk:
            self.assertEqual(desk.start()["state"], "running")
            release.set()
            desk.act(self.progress(desk)["parent"], STOP)
            final = self.progress(desk)
        self.assertEqual(final["state"], "failed")
        self.assertFalse({"packet", "receipt_sha256", "verdict"} & final.keys())

    def test_verdict_must_agree_with_the_recorded_result(self):
        job = self.plan()
        original = Study.run

        def different(instance, **kwargs):
            return dict(original(instance, **kwargs), verdict="supported")

        with patch.object(Study, "run", different), self.open(job) as desk:
            desk.start()
            desk.act(self.progress(desk)["parent"], STOP)
            self.assertEqual(self.progress(desk)["state"], "failed")
            self.assertNotIn("verdict", desk.status())

    def test_one_turn_templates_use_only_their_listed_decision(self):
        from studio.tests.test_study_pythia import Tiny
        from wsp_studio import study_pythia
        for name, action in (("patch", dict(op="nominate", site="AB")),
                             ("heads", dict(op="predict", sign="positive")),
                             ("unlearn", dict(op="test", arm="stale")),
                             ("pythia", dict(op="choose", name="projected"))):
            with self.subTest(name=name), patch("wsp_studio.study.version", return_value="fixture"), \
                    patch.object(study_pythia, "_SHAPE", (4, 3)), \
                    patch.object(study_pythia, "_load", side_effect=lambda _: Tiny()):
                job = Study.create(name, self.root / name, actor_id="x", stdio_timeout=10, transport="mcp")
                model = self.root if name == "pythia" else None
                with self.open(job, model_dir=model) as desk:
                    desk.start()
                    state = self.progress(desk)
                    self.assertIn(action, state["packet"]["actions"])
                    desk.act(state["parent"], action)
                    final = self.progress(desk)
                self.assertEqual(final["state"], "recorded")
                self.assertFalse(final["verified"])
                check = Study.check(job.root, expected=final["receipt_sha256"], model_dir=model)
                self.assertEqual(check["verdict"], final["verdict"])
                self.assertEqual(check["spent"]["turns"], 1)

    @skipUnless(MCP, "install the pinned MCP extra for the stdio transport test")
    def test_real_client_discovery_decisions_and_disconnect(self):
        from mcp import Client
        from mcp.client.stdio import StdioServerParameters

        async def run(disconnect):
            spec = Study.sample("repair")
            spec["inputs"]["rows"][-1]["id"] = "withheld-id"
            job = Study.create(spec, self.root / str(disconnect), actor_id="private-actor",
                               stdio_timeout=10, transport="mcp")
            params = StdioServerParameters(command=sys.executable,
                args=["-B", "-m", "wsp_studio.entry", "mcp", "study", str(job.root),
                      "--expected-plan", job.plan_sha256])
            async with Client(params, read_timeout_seconds=15) as client:
                async def call(op, error=False, **args):
                    reply = await client.call_tool("owh_study_" + op, args)
                    self.assertEqual(bool(reply.is_error), error)
                    text = reply.content[0].text
                    for hidden in ("withheld-id", "private-actor", str(self.root), "journal.jsonl"):
                        self.assertNotIn(hidden, text)
                    if reply.structured_content is not None:
                        self.assertEqual(parse(text), reply.structured_content)
                        return reply.structured_content
                    self.assertTrue(error)

                async def progress(value):
                    for _ in range(100):
                        if value["state"] != "running":
                            return value
                        await asyncio.sleep(.02)
                        value = await call("status")
                    self.fail("study did not reach a decision")

                self.assertEqual([t.name for t in (await client.list_tools()).tools],
                                 ["owh_study_status", "owh_study_start", "owh_study_act"])
                self.assertEqual((await call("status"))["state"], "ready")
                await call("start", error=True, path="operator-only")
                self.assertEqual(Study.status(job.root)["status"], "planned")
                first = await progress(await call("start"))
                self.assertEqual(first, await call("status"))
                self.assertEqual(first["turn"], 1)
                if not disconnect:
                    second = await progress(await call("act", parent=first["parent"], action=TRY))
                    await call("act", error=True, parent=first["parent"], action=STOP)
                    self.assertEqual(second, await call("status"))
                    final = await progress(await call("act", parent=second["parent"], action=COMMIT))
                    self.assertEqual(set(final), {"ok", "state", "done", "verified", "verdict", "receipt_sha256"})
                    self.assertFalse(final["verified"])
                    self.assertEqual(final["verdict"], "supported")
                    self.assertEqual(final, await call("status"))
            if disconnect:
                self.assertEqual(Study.status(job.root)["reason"], "actor_disconnected")
            else:
                self.assertTrue(Study.check(job.root, expected=final["receipt_sha256"])["verified"])

        asyncio.run(run(False))
        asyncio.run(run(True))
