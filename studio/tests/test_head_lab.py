"""End-to-end head-map checks. Only deterministic random toy models."""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from wsp_studio import head_lab as lab
from wsp_studio.record import Run, inspect_run, parse

HAS_TORCH = all(importlib.util.find_spec(k) is not None for k in ("torch", "transformers"))


def toy(arch, seed=1001):
    import torch
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, Qwen2Config, Qwen2ForCausalLM
    opts = dict(vocab_size=128, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                intermediate_size=48, max_position_embeddings=64, attn_implementation="eager",
                bos_token_id=1, eos_token_id=2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if arch == "qwen2":
            m = Qwen2ForCausalLM(Qwen2Config(**opts, num_key_value_heads=2, tie_word_embeddings=True))
        else:
            m = GPTNeoXForCausalLM(GPTNeoXConfig(**opts))
        return m.eval(), None


def view(root):
    return Run(root/"display", task="heads", title="Mock", model="Toy", actor="Tests",
               kind="Test", goal="Check all six saved patches and cold reload.")


class HeadLabTest(unittest.TestCase):
    def test_compact_pairs(self):
        ex = lab.example()
        packet = lab.decode(ex)
        self.assertEqual(len(packet["calibration"]), len(packet["test"]))
        for first, repeat in packet["test"]:
            self.assertEqual(first["tokens"], repeat["tokens"][:repeat["source"]])
        ex["calibration"][0] = ex["test"][0]
        with self.assertRaisesRegex(ValueError, "across partitions"):
            lab.decode(ex)
        ex = lab.example()
        ex["test"][1]["gap"].append(2)
        with self.assertRaises(ValueError):
            lab.decode(ex)

    def test_exclusive_sample(self):
        with TemporaryDirectory() as d, redirect_stderr(StringIO()), redirect_stdout(StringIO()):
            p = Path(d)/"example.json"
            self.assertEqual(lab.main(["sample", str(p)]), 0)
            self.assertEqual(parse(p.read_bytes()), lab.example())
            self.assertEqual(lab.main(["sample", str(p)]), 2)
            self.assertEqual(lab.main(["run", str(p), d, "--model-dir", d]), 2)

    def test_signed_drops(self):
        scores = [dict(logp=-5.0, top1=0), dict(logp=-2.0, top1=1)]
        changed = [dict(logp=-4.0, top1=0), dict(logp=-3.5, top1=2)]
        row, = lab._measure(scores, changed, ["id"], ["sample"])
        self.assertEqual(row, dict(id="id", family="sample", first_drop=-1., repeat_drop=1.5,
                                   selective=.5, first_flip=False, repeat_flip=True))

    @unittest.skipUnless(HAS_TORCH, "optional transformers and torch")
    def test_branches_and_replay(self):
        for arch in ("qwen2", "gpt_neox"):
            with self.subTest(arch=arch), TemporaryDirectory() as tmp:
                root = Path(tmp)
                work = Counter()
                with view(root) as stream:
                    result = lab.run(lambda: toy(arch), lambda tok: lab.decode(lab.example()),
                                     root/"private", stream, charge=lambda s, **delta: work.update(delta))
                self.assertTrue(result["verified"])
                self.assertEqual(result["scores"], result["reload"])
                self.assertEqual(result["scores"]["parent"], result["scores"]["restored"])
                self.assertEqual(result["counts"], work)
                self.assertEqual((work["loads"], work["ablations"], work["backbone_rows"],
                                  work["reverse_rows"]), (2, 12, 136, 8))
                self.assertEqual(len(list((root/"private").glob("*.head"))), 6)
                state = inspect_run(root/"display", stream.id)
                self.assertEqual(state["status"], "completed")
                self.assertEqual(sum(len(row["changes"]) for row in state["events"]), 6)
                self.assertNotIn("tokens", stream.path.read_text())
                self.assertNotIn("top1", stream.path.read_text())

    @unittest.skipUnless(HAS_TORCH, "optional transformers and torch")
    def test_substitute_parent(self):
        seeds = iter((1, 2))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "different reload"), view(root) as stream:
                lab.run(lambda: toy("qwen2", next(seeds)), lambda tok: lab.decode(lab.example()),
                        root/"private", stream)
            self.assertEqual(inspect_run(root/"display", stream.id)["status"], "failed")
            self.assertFalse((root/"private/verification.json").exists())
