"""Physical workflow on synthetic weights only. No project task data."""
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from wsp_studio import forecast as lab, forecast_lab as cli, interference
from wsp_studio.record import Run, inspect_run, canonical, parse


AVAILABLE = all(find_spec(n) for n in ("torch","transformers"))


class Tok:
    all_special_ids = []

    def __call__(self,text,**kwargs):
        return {"input_ids":[[ord(c) for c in t] for t in text]}


def toy():
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1006)
        opts = dict(vocab_size=128, hidden_size=32, num_hidden_layers=3, num_attention_heads=4,
                    intermediate_size=48, max_position_embeddings=64, attn_implementation="eager",
                    num_key_value_heads=2, tie_word_embeddings=True)
        return Qwen2ForCausalLM(Qwen2Config(**opts)).eval(), Tok()


class TestForecast(unittest.TestCase):
    def test_encoding(self):
        valid, = cli.example()
        encoded = lab.encode(Tok(),valid)
        self.assertEqual(encoded["target"],ord("4"))
        for broken in (dict(valid,target="two"), dict(valid,controls=valid["controls"][:4]),
                       dict(valid,prompts=["q","r","q"]), dict(valid,prompts=["x"*65,"q","r"])):
            with self.assertRaises(ValueError):
                lab.encode(Tok(),broken)

    def test_grade(self):
        before = [True,False,False] + [True]*5
        self.assertTrue(lab.grade(before,[True]*8)["eligible"])
        self.assertFalse(lab.grade(before,[False]+[True]*7)["eligible"])
        drift = lab.grade(before,[True]*7+[False])
        self.assertEqual(drift,dict(gains=["T2","T3"], losses=["P5"], eligible=False))

    def test_readout(self):
        z = np.zeros((8,4),np.float32)
        z[2:4,2] = 1
        obs = lab.readout(z,1)
        self.assertEqual(obs["rivals"][:3],[0,0,2])
        self.assertEqual(obs["margins"][:5],[0,0,-1,1,0])
        self.assertEqual(obs,interference._prediction(z.astype(float),1).summary())
        z[3,3] = 1
        z[4,1] = 1
        z[4,2] = 1
        after = lab.readout(z,1,obs["winners"])
        self.assertEqual(after['ties'],[True,True,False,True,True,True,True,True])
        self.assertEqual(after,interference._prediction(z.astype(float),1,tuple(obs["winners"][3:])).summary())
        with self.assertRaises(ValueError):
            lab._duplicate_check(dict(prefixes=[[i] for i in range(7)]+[[2]]),z)

    def test_hidden_third_winner(self):
        # Independent reviewer Meridian's analytic counterexample.
        x = np.ones((8,2),np.float32)
        u = np.array([[1,0,0],[0,1,0],[2,0,1]],np.float32)
        h = np.array([[0,.5,-1]]*3+[[.125,1.375,-.25]]*5,np.float32)
        eps = 7/12
        def logits(a):
            return ((a/np.sqrt(np.mean(a*a,axis=1,keepdims=True)+eps)) @ u.T).astype(np.float32)
        menu = interference.build_menu(x,h,np.ones(3,np.float32),eps,u,0,logits(h))
        candidate = menu.candidates[0]
        self.assertEqual(menu.baseline.winners,(1,)*8)
        z = logits(h+np.outer(x @ candidate.k,candidate.d))
        self.assertTrue(np.all(z[3:,0]<z[3:,1]))
        self.assertEqual(candidate.predicted.winners,(0,)*3+(2,)*5)
        self.assertEqual(tuple(z.argmax(axis=1)),candidate.predicted.winners)

    @unittest.skipUnless(AVAILABLE,"optional torch and transformers")
    def test_reload_and_duplicate_controls(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            job, = cli.example()
            other = deepcopy(job)
            other.update(id="duplicate")
            other["controls"][:2] = other["prompts"][:2]
            charges = []
            with Run(root/"display",task="forecast",model="Qwen2",kind="test",actor="script",
                     title="Forecast on random weights",goal="Exercise replay") as stream:
                report = lab.run(toy,[job,other],root/"private",stream,
                                 charge=lambda name, **cost: charges.append((name,cost)))
            state = inspect_run(root/"display",stream.id)
            self.assertEqual(len(state["events"]),22)
            self.assertNotIn("Cedar",str(state))
            self.assertEqual(len(list((root/"private").glob("*/*.rank"))),12)
            self.assertEqual(report["work"]["backbone_rows"],256)
            self.assertEqual(lab.check_report(parse(canonical(report)))["branches"],12)
            self.assertTrue(all(not c["observed_grade"]["eligible"]
                                for c in report["jobs"][1]["candidates"]))
            self.assertEqual(charges[-1][0],"reload/j001/restored")
            report["jobs"][1]["candidates"][1]["actual"]["hits"][0] = None
            with self.assertRaises(ValueError):
                lab.check_report(report)
