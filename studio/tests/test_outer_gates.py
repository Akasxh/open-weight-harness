"""An inner write or a plausible usage object cannot substitute for the final operator check."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from wsp_studio import edit_desk, host, scope_case, scope_desk
from wsp_studio.record import canonical, parse


class OuterGate(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.task = self.root/"input.json"
        self.out = self.root/"run"

    def test_saved_inner_file_but_disputed_result(self):
        host.sample(self.task)
        actual = host.check

        def disagreement(*args):
            report = actual(*args)
            # The host accepted and exported the weight, but the independent
            # checker now presents a different trace hash.
            self.assertEqual(report["decision"],"saved")
            return dict(report,head="0"*64)

        with edit_desk.EditDesk(self.task,self.out) as desk:
            req = desk.try_edit(desk.status()["parent"],[[1,0,1.25]])
            saved = desk.retain(req["parent"])
            with patch.object(host,"check",side_effect=disagreement) as check:
                result = desk.finish(saved["parent"])
            check.assert_called_once()
            self.assertEqual(desk.status(),result)
        self.assertTrue((self.out/"operator"/"head.npz").exists())
        self.assertFalse(result["ok"] or result["saved"] or result["verified"])
        self.assertFalse(result["allowed"])
        self.assertEqual(result["decision"],"failed")

    def test_native_receipt_alteration(self):
        # Fictional process receipts. No editor is loaded and no grant is issued.
        scope_case.sample(self.task)
        with scope_desk.ScopeDesk(self.task,self.out,actor="Local Qwen3") as desk:
            state = desk.read()
            identity = dict(adapter="wsp.scope-actor.v1",architecture="qwen3",seed_base=3,
                            grammar_sha256="b"*64,model_sha256="c"*64)
            start = dict(case=state["packet_sha256"],attempts=1)
            usage = dict(status="ok",attempt=1,text_sha256=start["case"],elapsed_s=1,
                         prompt_tokens=10,generated_tokens=3,seed=3,grammar_sha256="b"*64,
                         response_sha256=sha256(b"CE").hexdigest())
            path = self.out/"native-usage.json"
            (self.out/"native-start.json").write_bytes(canonical(start))
            path.write_bytes(canonical(dict(identity=identity,usage=[usage])))
            result = desk.submit(state["parent"],"CE",usage=usage)
        self.assertEqual(result["decision"],"proposed")
        trusted = result["receipt_sha256"]
        self.assertEqual(result,scope_desk.check(self.task,self.out,receipt=trusted))
        changed = parse(path.read_bytes())
        changed["identity"]["model_sha256"] = "a"*64
        path.write_bytes(canonical(changed))
        with self.assertRaises(ValueError):
            scope_desk.check(self.task,self.out,receipt=trusted)
