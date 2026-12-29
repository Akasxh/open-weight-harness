"""Final-block checks with synthetic data and a seeded random CPU decoder."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from studio.tests.test_forecast import AVAILABLE, toy
from wsp_studio import last_probe, writes, last_patch, down_probe
from wsp_studio.record import Run


def make_model():
    # Tiny random models can require a weight shift far above 10%.
    # Deliberately leave one feature unused as a large inert reference
    # in this fixture only. Keep an unmodified, over-cap fixture too.
    import torch
    model,tok = toy()
    with torch.no_grad():
        mlp = model.model.layers[-1].mlp
        mlp.gate_proj.weight.mul_(12)
        mlp.up_proj.weight.mul_(5)
        mlp.up_proj.weight[0].zero_()
        mlp.down_proj.weight[:,0].fill_(10)
    return model,tok


def task(side):
    return [dict(id="sensitive-user-id",target="x",prompts=[side+x for x in "abc"],controls=[side+x for x in "defgh"])]


def view(root):
    return Run(root/"display",task="test",title="test",model="toy",actor="test",
               kind="Synthetic",goal="Check order and replay")


@unittest.skipUnless(AVAILABLE,"install the optional transformer dependencies")
class WriteLab(unittest.TestCase):
    def test_capture_and_predicted_logits(self):
        from wsp_studio.ray_fit import project_ray
        model,_ = make_model()
        p = [[1]*n+[n+2] for n in range(8)]
        a = last_probe.observe(model,p,capture=True)
        b = down_probe.observe(model,p,capture=True)
        np.testing.assert_array_equal(a["logits"],b["logits"])
        self.assertFalse(np.array_equal(a["inputs"],b["inputs"]))
        d = np.linspace(-.1,.1,32,dtype=np.float32)
        k = np.linspace(.2,-.05,48,dtype=np.float32)
        pred,exposures = last_probe.predict(a,d,k,project_ray(a["unembedding"],a["gain"],d))
        self.assertEqual(len(exposures),8)
        with last_patch.installed(model,d,k):
            new = last_probe.observe(model,p)["logits"]
        np.testing.assert_allclose(new,pred,rtol=4e-5,atol=4e-6)
        self.assertFalse(np.array_equal(a["logits"],new))
        np.testing.assert_array_equal(last_probe.observe(model,p)["logits"],a["logits"])

    def test_two_loads_commit_before_transfer(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"private"
            logs = []
            def new():
                self.assertTrue((folder/"commitment.json").is_file())
                self.assertTrue((folder/"j000"/"plan.json").is_file())
                self.assertFalse(any("transfer" in name for name,_ in logs))
                self.assertFalse(any("installations" in cost for _,cost in logs))
                return task("hold")
            with view(root) as stream:
                report = writes.run(make_model,task("fit"),new,folder,stream,
                                    charge=lambda name,**cost:logs.append((name,cost)))
            self.assertGreater(report["work"].get("stored_patches",0),0)
            self.assertEqual(report["work"]["loads"],2)
            self.assertEqual(report["work"]["proposals"],8)
            self.assertNotIn("sensitive-user-id",str(report))
            self.assertNotIn("holda",str(report))
            score = writes.check(report,folder)
            self.assertEqual(score["slots"],8)
            for bad in ("work","display","commitment"):
                fake = deepcopy(report)
                if bad=="work":
                    fake["work"]["lm_head_rows"] += 1
                elif bad=="display":
                    fake["display"]["jobs"][0]["writes"].reverse()
                else:
                    fake["commitment"]="0"*64
                with self.assertRaises(ValueError):
                    writes.check(fake,folder)
            patch = next(folder.rglob("*.rank"))
            patch.write_bytes(patch.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                writes.check(report,folder)

    def test_refused_persistence_writes_no_patch(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"private"

            def refuse(name, **cost):
                if "stored_patches" in cost:
                    self.assertFalse(any(folder.rglob("*.rank")))
                    raise RuntimeError("no quota")

            with self.assertRaisesRegex(RuntimeError,"no quota"),view(root) as stream:
                writes.run(make_model,task("fit"),lambda:task("hold"),folder,stream,charge=refuse)
            self.assertFalse(any(folder.rglob("*.rank")))

    def test_over_cap_charged(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with view(root) as stream:
                report = writes.run(toy,task("fit"),lambda:task("hold"),root/"private",stream)
            rows = report["display"]["jobs"][0]["writes"]
            self.assertTrue(any(r["status"]=="over_cap" for r in rows))
            self.assertEqual(report["work"]["proposals"],8)
            self.assertFalse(any((root/"private").rglob("*.rank")))
            self.assertEqual(writes.check(report,root/"private")["slots"],8)

    def test_transfer_overlap(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError,"overlap"),view(root) as stream:
                writes.run(make_model,task("a"),lambda:task("a"),root/"private",stream)


class JobIsolation(unittest.TestCase):
    def test_disjoint_encoded_across_jobs(self):
        def job(start):
            return dict(fit=dict(prefixes=[[start+i] for i in range(8)], target=3),
                        transfer=dict(prefixes=[[start+i] for i in range(8, 16)], target=3))

        first, second = job(0), job(16)
        writes._disjoint([first, second])
        second["transfer"]["prefixes"][-1] = [2]
        writes._disjoint([second])
        with self.assertRaises(ValueError):
            writes._disjoint([first, second])


if __name__=="__main__":
    unittest.main()
