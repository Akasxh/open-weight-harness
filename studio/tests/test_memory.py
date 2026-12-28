"""The memory CLI on a table-lookup fixture, without any checkpoint access."""
from contextlib import redirect_stdout, redirect_stderr
import importlib.util
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from wsp_studio import memory as m
from wsp_studio.record import parse


class Files(unittest.TestCase):
    def test_assignment_and_nonleakage(self):
        t = m.sample()
        _,_,roles,labels = m._validate(t)
        self.assertEqual((roles.count("forget"),labels.count(-1)),(2,2))
        t["rows"][-1]["label"]=" blue"
        with self.assertRaises(ValueError):
            m._validate(t)
        t = m.sample()
        t["rows"][1]["id"]=t["rows"][0]["id"]
        with self.assertRaises(ValueError):
            m._validate(t)
        with self.assertRaises(ValueError):
            m._duplicates([[1],[1]],["forget","probe"])
        self.assertEqual(m._duplicates([[1],[1]],["forget","late"]),[[0,1]])

    def test_io(self):
        with TemporaryDirectory() as d, redirect_stdout(io.StringIO()) as s:
            p = Path(d)/"routes.json"
            self.assertEqual(m.main(["sample",str(p)]),0)
            self.assertEqual(m._read(p,parse(s.getvalue())["sha256"]),m.sample())
            with redirect_stderr(io.StringIO()):
                self.assertEqual(m.main(["sample",str(p)]),2)
            with self.assertRaises(ValueError):
                m._read(p,"0"*64)
            with self.assertRaises(ValueError):
                m._validate_locations(p.parent/"private",p.parent,p.parent/"data",None)

    def test_predicate_untrusted(self):
        for pin in (None, "", True, 0, "q"*64,"0"*63):
            with self.assertRaises(ValueError):
                m.check("absent",pin)


torch = None
if importlib.util.find_spec("torch"):
    import torch

    class Table(torch.nn.Module):
        def __init__(self, sparse=False):
            super().__init__()
            self.config = SimpleNamespace(model_type="qwen2",max_position_embeddings=64,vocab_size=32,
                                          hidden_size=128, to_dict=lambda:{"hidden_size":128})
            self.src = torch.nn.Embedding(32,128)
            self.dst = torch.nn.Linear(128,32,bias=False)
            self.dst.weight = self.src.weight
            with torch.no_grad():
                self.src.weight.zero_()
                self.src.weight[:, :32] = torch.eye(32)
                if not sparse:
                    self.src.weight[:3] += 0.02
            self.eval()

        def get_input_embeddings(self):
            return self.src

        def get_output_embeddings(self):
            return self.dst

        def forward(self,input_ids,**kwargs):
            return SimpleNamespace(logits=self.dst(self.src(input_ids[:, -1:])))


class Tokens:
    all_special_ids=[]
    all_special_tokens=[]
    backend_tokenizer = SimpleNamespace(to_str=lambda:"fixture")

    def __init__(self):
        self.words={t["text"]:i+3 for i,t in enumerate(m.sample()["rows"])}

    def encode(self,s,add_special_tokens):
        for i,w in enumerate(m.sample()["labels"],1):
            if s.endswith(w):
                return ([] if s==w else [self.words[s[:-len(w)]]])+[i]
        return [self.words[s]]

    def decode(self,ids,clean_up_tokenization_spaces):
        return {1:" red",2:" blue"}.get(ids[0],"other")


@unittest.skipIf(torch is None,"CPU fixture needs torch")
class Memory(unittest.TestCase):
    def test_cold(self):
        with TemporaryDirectory() as tmp, patch.object(m.swap_lab,"load_local",side_effect=lambda p:(Table(),Tokens())) as f:
            d=Path(tmp)
            t=m.sample()
            o=d/"private"
            result=m.run(t,model_dir=d/"fake",out=o,root=d/"show",run_id="fixture",report=d/"out.html")
            self.assertEqual(f.call_count,2)
            self.assertTrue(result["verified"])
            pin=result["receipt_sha256"]
            self.assertTrue(m.check(o,pin,root=d/"show")["verified"])
            self.assertNotIn("Parcel west", (d/"out.html").read_text())
            self.assertNotIn(" blue", (d/"show"/"fixture.studio.jsonl").read_text())
            self.assertEqual(m._read(o/"receipt.json")["duplicates"],[[1,3]])
            self.assertEqual(m.predict(t["rows"][0]["text"],model_dir=d/"fake",out=o,
                                       receipt_sha256=pin)["after"]["top"]," red")
            model=Table()
            old=model.dst.weight
            with m.attached(model,Tokens(),o,pin):
                self.assertIsNot(old,model.dst.weight)
            self.assertIs(model.dst.weight,old)
            with torch.no_grad():
                old[7,100]=3
            with self.assertRaisesRegex(ValueError,"parent"):
                with m.attached(model,Tokens(),o,pin):
                    self.fail("stale patch")
            with (o/"patch.json").open("ab") as fp:
                fp.write(b" ")
            with self.assertRaisesRegex(ValueError,"digest"):
                m.check(o,pin)

    def test_zero_cells_roundoff_is_not_silently_accepted(self):
        # A least-squares solver can leave a tiny residue where the Gram solve yields exact zero.
        with TemporaryDirectory() as tmp, patch.object(m.swap_lab,"load_local",side_effect=lambda p:(Table(True),Tokens())):
            d=Path(tmp)
            result=m.run(m.sample(),model_dir=d/"fake",out=d/"held",root=d/"vis")
            rec=m._read(d/"held"/"receipt.json")
            self.assertTrue(rec["fit"]["coefficients_close"] and rec["fit"]["scores_close"])
            if rec["fit"]["native_mismatches"]:
                self.assertFalse(result["verified"])
                self.assertFalse(rec["same_branch"])
            else:
                self.assertTrue(rec["same_branch"])

    def test_failed_numerical_gate_blocks_activation(self):
        real=m.residual_fit.fit
        def fail(*args,**kwargs):
            data=real(*args,**kwargs)
            data["report"]["numeric_ok"]=False
            return data
        with TemporaryDirectory() as tmp, patch.object(m.swap_lab,"load_local",side_effect=lambda p:(Table(),Tokens())), \
             patch.object(m.residual_fit,"fit",side_effect=fail):
            d=Path(tmp)
            res=m.run(m.sample(),model_dir=d/"fake",out=d/"o",root=d/"v")
            self.assertFalse(res["verified"])
            with self.assertRaisesRegex(ValueError,"withheld"):
                with m.attached(Table(),Tokens(),d/"o",res["receipt_sha256"]):
                    self.fail("failed gate")
