"""Round trips with the optional official MCP Python client over real stdio pipes."""
import asyncio
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from wsp_studio import host, mcp_bridge, scope_case
from wsp_studio.record import parse
from wsp_studio.version import VERSION

try:
    AVAILABLE = version("mcp") == "2.4.1"
except PackageNotFoundError:
    AVAILABLE = False


class Menus(unittest.TestCase):
    def test_only_explicit_profiles(self):
        with self.assertRaises(ValueError):
            mcp_bridge.menu("all")
        all_names = set()
        for mode, n in (("edit",6),("scope",2),("review",4)):
            menu = mcp_bridge.menu(mode)
            self.assertEqual(len(menu),n)
            for tool in menu:
                self.assertNotIn(tool.name,all_names)
                all_names.add(tool.name)
                self.assertFalse(tool.schema()["additionalProperties"])
                self.assertTrue(set(tool.needs).issubset(tool.args))
                self.assertFalse({"path","grant","python","file","expected","url"} & set(tool.args))
                if mode == "review":
                    self.assertTrue(tool.read_only)


@unittest.skipUnless(AVAILABLE,"Install the pinned mcp extra for stdio integration")
class Transport(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))

    @asynccontextmanager
    async def client(self, profile, *args, mode="auto"):
        from mcp import Client
        from mcp.client.stdio import StdioServerParameters

        config = StdioServerParameters(command=sys.executable,
                  args=["-B","-m","wsp_studio.mcp_bridge",profile,*map(str,args)])
        async with Client(config,mode=mode,read_timeout_seconds=30) as c:
            self.assertIsNotNone(c.server_info)
            self.assertEqual(c.server_info.name,"owh_mcp")
            self.assertEqual(c.server_info.version,VERSION)
            self.assertEqual([t.name for t in (await c.list_tools()).tools],
                             [t.name for t in mcp_bridge.menu(profile)])

            async def invoke(name, request=None, *, error=False):
                reply = await c.call_tool(name,request or {})
                self.assertEqual(bool(reply.is_error),error)
                msg = reply.content[0].text
                self.assertNotIn(str(self.folder),msg)
                if reply.structured_content is None:
                    self.assertTrue(error)
                    return msg
                result = parse(msg)
                self.assertEqual(reply.structured_content,result)
                return result
            yield invoke

    def test_frozen_view(self):
        from studio.evaluations.check_review import DIGEST, evaluate_async
        from studio.evaluations.review_fixture import generate
        display = self.folder / "observations"
        generate(display)

        async def run():
            for mode in ("auto","legacy"):
                async with self.client("review",display,"--expected",DIGEST,mode=mode) as invoke:
                    report = await evaluate_async(invoke)
                    self.assertEqual((report["matched"],report["tool_calls"]),(10,59))
                    await invoke("owh_trace",dict(step=0,run="r006"),error=True)
                    await invoke("owh_catalog",dict(path="no"),error=True)
                    await invoke("owh_trace",dict(step=2,run="r999"),error=True)
                    await invoke("owh_status",error=True)
        asyncio.run(run())

    def test_trial_and_rollback(self):
        task, out = self.folder/"host.json",self.folder/"out"
        host.sample(task)

        async def run():
            async with self.client("edit",task,out) as invoke:
                before = await invoke("owh_status")
                await invoke("owh_try_edit",dict(parent=before["parent"],edits=[]),error=True)
                self.assertEqual(await invoke("owh_status"),before)
                start = await invoke("owh_inspect",dict(what="rows",limit=2))
                rejected = await invoke("owh_retain",dict(parent=before["parent"]),error=True)
                self.assertNotEqual(start["parent"],rejected["parent"])
                bad = await invoke("owh_try_edit",dict(parent=rejected["parent"],edits=[[1,0,2]]))
                self.assertFalse(bad["eligible"])
                rollback = await invoke("owh_rollback",dict(parent=bad["parent"]))
                good = await invoke("owh_try_edit",dict(parent=rollback["parent"],edits=[[1,0,1.25]]))
                self.assertTrue(good["eligible"])
                kept = await invoke("owh_retain",dict(parent=good["parent"]))
                done = await invoke("owh_finish",dict(parent=kept["parent"]))
                self.assertTrue(done["saved"] and done["verified"] and done["inverse_verified"])
        asyncio.run(run())
        self.assertEqual(host.check(out/"task.json",out/"operator",out/"display")["replay_rows"],16)

    def test_named_edits_preserve_dispatch_costs_parent_and_legacy_history(self):
        task, out = self.folder / "task.json", self.folder / "out"
        host.sample(task)
        cell = {"feature": 0, "class": 1, "value": 1.25}

        async def run():
            async with self.client("edit", task, out, "--cells", "1") as invoke:
                start = await invoke("owh_status")
                for invalid in ([dict(cell, extra=0)], [dict(cell, feature=True)],
                                [dict(cell, feature=256)], [cell, [1, 0, 2]], [cell] * 65):
                    await invoke("owh_try_edit", dict(parent=start["parent"], edits=invalid), error=True)
                self.assertEqual(await invoke("owh_status"), start)
                # Dispatch spends a trial even for an over-budget edit or stale parent.
                over = await invoke("owh_try_edit", dict(parent=start["parent"],
                                    edits=[cell, dict(cell, feature=1)]), error=True)
                self.assertEqual(over["left"]["tries"], 3)
                stale = await invoke("owh_try_edit", dict(parent=start["parent"], edits=[cell]), error=True)
                self.assertIn("Stale", stale["error"])
                good = await invoke("owh_try_edit", dict(parent=stale["parent"], edits=[cell]))
                self.assertEqual(good["history"][-1]["edits"], [[1, 0, 1.25]])
                self.assertEqual(good["target_gains"], ["row-001"])
                self.assertEqual(good["protected_losses"], [])
                back = await invoke("owh_rollback", dict(parent=good["parent"]))
                legacy = await invoke("owh_try_edit", dict(parent=back["parent"], edits=[[1, 0, 1.25]]))
                self.assertEqual(legacy["candidate"], good["candidate"])
                kept = await invoke("owh_retain", dict(parent=legacy["parent"]))
                done = await invoke("owh_finish", dict(parent=kept["parent"]))
                self.assertTrue(done["saved"] and done["verified"] and done["inverse_verified"])
                self.assertEqual(done["verification"]["cost"]["tries"], 4)
                self.assertEqual(done["verification"]["cost"]["invalid_turns"], 2)
        asyncio.run(run())

    def test_one_authorized_refit_or_no_write(self):
        case,grant = self.folder/"case.json",self.folder/"grant.json"
        pin = scope_case.authorize(case,grant,expected=scope_case.sample(case),selection="CE")

        async def run():
            for granted,answer,expect in ((False,"CE","proposed"),(True,"C","blocked"),(True,"CE","refit")):
                out = self.folder/expect
                auth = ["--grant",grant,"--expected",pin] if granted else []
                async with self.client("scope",case,out,*auth) as invoke:
                    prompt = await invoke("owh_read_scope")
                    self.assertNotIn(pin,str(prompt))
                    self.assertNotIn("Sunlight for my orchid",str(prompt))
                    if expect != "refit":  # Check malformed choices once per permission state.
                        for invalid in ("CE\n","CE ","CDE\n","ZZ","-?","DC","CC",""):
                            await invoke("owh_propose_scope",dict(parent=prompt["parent"],choice=invalid),error=True)
                        self.assertEqual(await invoke("owh_read_scope"),prompt)
                    request = dict(parent=prompt["parent"],choice=answer)
                    result = await invoke("owh_propose_scope",request,error=expect=="blocked")
                    self.assertEqual(set(result),{"decision","verified_refit","receipt_sha256"})
                    self.assertEqual(result["decision"],expect)
                    self.assertEqual(result["verified_refit"],expect=="refit")
                    await invoke("owh_propose_scope",request,error=True)
                self.assertEqual((out/"refit").exists(),expect=="refit")
        asyncio.run(run())
