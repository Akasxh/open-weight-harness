"""Synthetic output versions, including signed zeros, ties and interrupted scopes."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from wsp_studio import residual_model as lm, tag_patch, vocabulary
from wsp_studio.record import canonical, parse


def identity(width=12):
    return dict(model_type="qwen2", state_sha256="31" * 32, vocab_size=31, hidden_size=width,
                input_name="model.embed_tokens.weight", output_name="lm_head.weight",
                tied=True, same_parameter=True)


def ids():
    return [30, 0, 15, 6, 4, 1, 3]


def matrices(width=12):
    before = np.arange(7 * width, dtype=np.float32).reshape(7, width)
    after = before.copy()
    after[::2] *= -1
    return before, after


def state(model):
    return {name: t.detach().numpy().tobytes() for name, t in lm._state(model)}


class PortableVersionTests(unittest.TestCase):
    def test_source_and_target_are_independent_immutable_snapshots(self):
        parent, classes = identity(), ids()
        before, after = matrices()
        version = tag_patch.create(parent, classes, before, np.asfortranarray(after))
        receipt = version.receipt
        self.assertNotEqual(version.digest, version.file_sha256)
        self.assertEqual(version.source, sha256(before).hexdigest())
        self.assertEqual(version.head, sha256(after).hexdigest())
        self.assertEqual(version.values.tobytes(), after.tobytes())
        self.assertEqual(version.parent_rows.tobytes(), before.tobytes())
        for data in (version.values, version.parent_rows):
            with self.assertRaises(ValueError):
                data.flags.writeable = True
        classes.reverse()
        parent.clear()
        before.fill(0)
        after.fill(9)
        version.parent_identity.clear()
        version.class_ids.clear()
        self.assertEqual(version.receipt, receipt)
        self.assertEqual(version.values.tobytes(), matrices()[1].tobytes())
        self.assertEqual(version.parent_rows.tobytes(), matrices()[0].tobytes())
        swapped = tag_patch.create(identity(), classes, *matrices())
        self.assertNotEqual(swapped.digest, version.digest)
        self.assertEqual(parse(canonical(receipt)), receipt)

    def test_eight_distinct_states_share_the_same_stable_adaptation(self):
        before, _ = matrices()
        parent = identity()
        all_states = []
        for mask in range(8):
            values = before.copy()
            for i in range(3):
                row = i + (3 if mask & (1 << i) else 0)
                values[row, :] += .5
            values[6] += 1
            all_states.append(tag_patch.create(parent, ids(), before, values))
        self.assertEqual(len({p.digest for p in all_states}), 8)
        self.assertEqual(len({p.head for p in all_states}), 8)
        self.assertEqual(len({p.values[6].tobytes() for p in all_states}), 1)
        self.assertFalse(np.array_equal(all_states[0].values[6], before[6]))

    def test_file_pin_exact_length_and_canonical_header(self):
        artifact = tag_patch.create(identity(), ids(), *matrices())
        with TemporaryDirectory() as root:
            path = Path(root) / "tag.patch"
            digest = artifact.save(path)
            raw = path.read_bytes()
            self.assertEqual(digest, sha256(raw).hexdigest())
            self.assertEqual(digest, artifact.file_sha256)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(tag_patch.load(path, expected=digest), artifact)
            with self.assertRaises(FileExistsError):
                artifact.save(path)
            self.assertEqual(path.read_bytes(), raw)
            for expected in (None, "0" * 64, artifact.digest):
                with self.assertRaises(ValueError):
                    tag_patch.load(path, expected=expected)
            header, payload = raw.split(b"\n", 1)
            invalid = canonical(dict(parse(header), format="wsp.tag-patch.v2"))
            for i, damaged in enumerate((raw[:-4], raw + b"\0", b" " + raw,
                                         invalid + b"\n" + payload, raw[:-1] + bytes([raw[-1] ^ 1]))):
                bad = Path(root) / str(i)
                bad.write_bytes(damaged)
                with self.assertRaises(ValueError):
                    tag_patch.load(bad, expected=sha256(damaged).hexdigest())

    def test_width_limits_and_strict_input_types(self):
        largest = tag_patch.create(identity(32768), ids(), *matrices(32768))
        self.assertEqual(largest.values.shape, (7, 32768))
        with TemporaryDirectory() as root:
            path = Path(root) / "wide"
            self.assertEqual(tag_patch.load(path, expected=largest.save(path)), largest)
        with self.assertRaises(ValueError):
            tag_patch.create(identity(32769), ids(), *matrices(32769))
        for key, value in (("model_type", "other"), ("hidden_size", True),
                           ("state_sha256", "abc"), ("same_parameter", 1), ("tied", False)):
            with self.assertRaises(ValueError):
                tag_patch.create(dict(identity(), **{key: value}), ids(), *matrices())
        for bad_ids in (ids()[:-1], [0] * 7, ids()[:-1] + [True], ids()[:-1] + [31]):
            with self.assertRaises(ValueError):
                tag_patch.create(identity(), bad_ids, *matrices())
        before, after = matrices()
        bad = after.copy()
        bad[0, 0] = np.inf
        for src, dst in ((before.astype(float), after), (before, after.astype(np.float16)),
                         (before, after[:, 1:]), (before, bad), (bad, after), (before, after.tolist())):
            with self.assertRaises(ValueError):
                tag_patch.create(identity(), ids(), src, dst)


class BranchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
            from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, Qwen2Config, Qwen2ForCausalLM
        except ImportError as exc:
            raise unittest.SkipTest("optional torch and transformers required") from exc
        cls.torch = torch
        cls.types = {"gpt_neox": (GPTNeoXConfig, GPTNeoXForCausalLM, dict(rotary_pct=.5)),
                     "qwen2": (Qwen2Config, Qwen2ForCausalLM, dict(num_key_value_heads=2))}

    def tiny(self, name="qwen2", tied=True):
        config, constructor, options = self.types[name]
        cfg = config(hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=4,
                     vocab_size=31, max_position_embeddings=32, attn_implementation="eager",
                     tie_word_embeddings=tied, **options)
        with self.torch.random.fork_rng(devices=[]):
            self.torch.random.default_generator.manual_seed(37)
            return constructor(cfg).eval()

    def version(self, model):
        before = lm.parent_rows(model, ids())
        values = before.copy()
        values[[0, 4, 6]] *= np.float32(-.5)
        values[1, 0] = -0.0
        return tag_patch.create(lm.identity(model), ids(), before, values)

    def test_cold_replay_all_untouched_bytes_and_verified_cost(self):
        for name in self.types:
            for tied in (True, False):
                with self.subTest(model=name, tied=tied), TemporaryDirectory() as root:
                    path = Path(root) / "tag.patch"
                    file_hash = self.version(self.tiny(name, tied)).save(path)
                    version = tag_patch.load(path, expected=file_hash)
                    model = self.tiny(name, tied)
                    original = state(model)
                    emb, head = model.get_input_embeddings(), model.get_output_embeddings()
                    x, y = emb.weight, head.weight
                    input_bytes = x.detach().numpy().tobytes()
                    target = y.detach().numpy().copy()
                    target[ids()] = version.values
                    with patch.object(lm, "identity", wraps=lm.identity) as hashes, \
                            patch.object(vocabulary, "_hash", wraps=vocabulary._hash) as checks, \
                            self.torch.inference_mode():
                        with version.branch(model) as proof:
                            self.assertIs(emb.weight, x)
                            self.assertIsNot(head.weight, y)
                            self.assertEqual(emb.weight.detach().numpy().tobytes(), input_bytes)
                            self.assertEqual(head.weight.detach().numpy().tobytes(), target.tobytes())
                            self.assertNotIn("restored_sha256", proof)
                    self.assertEqual(proof["cost"]["model_identity_hashes"], hashes.call_count)
                    self.assertEqual(proof["cost"]["temporary_output_hashes"], checks.call_count)
                    self.assertEqual(proof["cost"]["checked_output_cells"], 31 * 16)
                    self.assertEqual(proof["cells"], 7 * 16)
                    self.assertEqual(proof["head"], version.head)
                    self.assertEqual(proof["tied"], tied)
                    self.assertFalse(proof["branch_tied"])
                    self.assertEqual(proof["restored_sha256"], version.parent_identity["state_sha256"])
                    self.assertIs(emb.weight, x)
                    self.assertIs(head.weight, y)
                    self.assertEqual(state(model), original)

    def test_reject_stale_source_unrelated_parameter_and_wrong_version(self):
        m = self.tiny()
        version = self.version(m)
        wrong = version.parent_rows.copy()
        wrong[6, 2] += 1
        forged = tag_patch.create(version.parent_identity, ids(), wrong, version.values)
        for artifact, model in ((forged, m), (version, self.tiny(tied=False)),
                                (version, self.tiny("gpt_neox"))):
            original = state(model)
            with self.assertRaises(ValueError):
                with artifact.branch(model):
                    self.fail("wrong source accepted")
            self.assertEqual(state(model), original)
        with self.torch.no_grad():
            m.model.layers[1].mlp.down_proj.weight[1, 2] += .5
        edited = state(m)
        with self.assertRaisesRegex(ValueError, "stale model identity"):
            with version.branch(m):
                self.fail("wrong model accepted")
        self.assertEqual(edited, state(m))

    def test_reject_bias_and_unselected_change_during_copy(self):
        m = self.tiny()
        version = self.version(m)
        m.lm_head.bias = self.torch.nn.Parameter(self.torch.zeros(31))
        with self.assertRaises(ValueError):
            with version.branch(m):
                self.fail("biased head accepted")
        m = self.tiny()
        before = state(m)
        original = lm._copy_head

        def altered(*args, **kwargs):
            work = original(*args, **kwargs)
            work[2, 3] += 1  # row 2 is not one of the seven labels
            return work

        with patch.object(lm, "_copy_head", altered):
            with self.assertRaisesRegex(ValueError, "unselected output"):
                with version.branch(m):
                    self.fail("extra row changed")
        self.assertEqual(state(m), before)

    def test_interrupted_or_mutated_branch_restores_the_tie(self):
        m = self.tiny()
        version = self.version(m)
        original = state(m)
        with self.assertRaisesRegex(LookupError, "interrupted"):
            with version.branch(m) as proof:
                raise LookupError("interrupted")
        self.assertEqual(proof["parent_sha256"], proof["restored_sha256"])
        with self.assertRaisesRegex(RuntimeError, "temporary head changed"):
            with version.branch(m):
                m.lm_head.weight.detach().numpy()[11, 0] = 42.0
        self.assertEqual(state(m), original)
        self.assertIs(m.lm_head.weight, m.get_input_embeddings().weight)


if __name__ == "__main__":
    unittest.main()
