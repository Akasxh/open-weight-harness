"""Exercise discovery entirely under a synthetic checkout and hub cache."""

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from wsp_studio import checkpoints as c


def payload(name, filename):
    return (name + "|" + filename).encode()


class Checkpoints(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.repo, self.hub = root / "demo project", root / "fixture hub"
        self.enterContext(patch.dict(os.environ, HF_HUB_CACHE=str(self.hub)))
        self.assertEqual(set(c.PINS), set(c._METADATA))
        pins, metadata = {}, {}
        for name, (rev, weight, _, role) in c.PINS.items():
            pins[name] = (rev, weight, sha256(payload(name, weight)).hexdigest(), role)
            metadata[name] = {f: sha256(payload(name, f)).hexdigest() for f in c._METADATA[name]}
        self.enterContext(patch.object(c, "PINS", pins))
        self.enterContext(patch.object(c, "_METADATA", metadata))

    def install(self, name, *, skip=None, hub=None, link=False):
        rev, weight, _, _ = c.PINS[name]
        if name == "pythia-70m":
            path = (hub or self.hub) / "models--EleutherAI--pythia-70m" / "snapshots" / rev
        elif name == "qwen3.5-0.8b":
            path = self.repo / ".runs" / ("qwen-" + rev)
        else:
            path = self.repo / ".runs" / "weights" / rev
        path.mkdir(parents=True)
        for f in [*c._METADATA[name], weight]:
            if f == skip:
                continue
            if link:
                blob = self.hub / ("blob-" + f)
                blob.write_bytes(payload(name, f))
                (path / f).symlink_to(blob)
            else:
                (path / f).write_bytes(payload(name, f))
        return path

    def cli(self, *args):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            code = c.main(["--repo", str(self.repo), *args])
        self.assertNotIn(str(self.repo.parent), err.getvalue())
        return code, out.getvalue(), err.getvalue()

    def test_inventory_is_path_free_and_does_not_open_files(self):
        self.install("pythia-70m")
        with patch.object(Path, "open", side_effect=AssertionError):
            code, body, err = self.cli()
        self.assertEqual((code, err), (0, ""))
        self.assertNotIn(str(self.repo.parent), body)
        rows = {r["model"]: r for r in json.loads(body)}
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows["pythia-70m"]["status"], "present, unverified")
        self.assertEqual(rows["qwen3-8b-q5"]["commands"], ["editor","scope"])
        self.assertTrue({"forecast","compile"} <= set(rows["qwen2.5-1.5b"]["commands"]))
        self.assertEqual(rows["qwen3.5-0.8b"]["commands"], ["inventory", "slice"])
        for name in ("pythia-70m", "pythia-1.4b", "qwen2.5-1.5b"):
            self.assertIn("tokenizer.json", rows[name]["scope"])
            self.assertIn("memory", rows[name]["commands"])
            self.assertTrue({"heads","tags","dual"} <= set(rows[name]["commands"]))

    def test_every_layout_and_single_line_paths(self):
        for name, (_, weight, _, _) in c.PINS.items():
            directory = self.install(name, link=name == "pythia-70m")
            path = directory / weight if name == "qwen3-8b-q5" else directory
            self.assertTrue(path.is_absolute())
            self.assertEqual(self.cli(name, "--path"), (0, str(path) + "\n", ""))
        code, body, err = self.cli("--verify")
        self.assertEqual((code, err), (0, ""))
        self.assertNotIn(str(self.repo.parent), body)
        self.assertEqual([r["status"] for r in json.loads(body)], ["verified"]*5)

    def test_default_hub_when_no_override(self):
        home = self.hub / "home"
        os.environ.pop("HF_HUB_CACHE")
        folder = self.install("pythia-70m", hub=home / ".cache/huggingface/hub")
        with patch.object(Path, "home", return_value=home):
            self.assertEqual(c.resolve("pythia-70m", self.repo), folder)

    def test_only_the_requested_model_is_read(self):
        self.install("pythia-1.4b")
        self.install("qwen3-8b-q5")
        with patch.object(c, "file_digest", wraps=c.file_digest) as digest:
            self.assertEqual(self.cli("--verify", "qwen3-8b-q5", "--path")[0], 0)
            self.assertEqual(digest.call_count, 1)

    def test_missing_config_does_not_fall_back_to_weight_only(self):
        name = "qwen2.5-1.5b"
        self.install(name, skip="tokenizer_config.json")
        code, body, err = self.cli(name, "--verify")
        self.assertEqual((code, err), (1, ""))
        row, = json.loads(body)
        self.assertEqual((row["status"], row["failed_file"]), ("missing", "tokenizer_config.json"))
        self.assertEqual(self.cli(name, "--path")[:2], (1, ""))

    def test_tampered_tokenizer_weights_or_gguf_cannot_print_a_path(self):
        for name, filename in (("pythia-70m", "tokenizer.json"),
                               ("pythia-1.4b", "model.safetensors"),
                               ("qwen3-8b-q5", "Qwen3-8B-Q5_K_M.gguf")):
            path = self.install(name) / filename
            path.write_bytes(b"x" * path.stat().st_size)
            code, out, err = self.cli(name, "--path")
            self.assertEqual((code, out), (1, ""))
            self.assertIn("mismatch", err)

    def test_nonregular_file_is_rejected_before_open(self):
        folder = self.install("pythia-70m", skip="config.json")
        (folder / "config.json").mkdir()
        with patch.object(Path, "open", side_effect=AssertionError):
            self.assertEqual(self.cli("pythia-70m", "--path")[:2], (1, ""))

    def test_change_to_an_already_hashed_asset(self):
        directory = self.install("pythia-70m")
        digest = c.file_digest

        def change(src, algo):
            value = digest(src, algo)
            if src.name.endswith(".safetensors"):
                (directory / "tokenizer.json").write_bytes(b"changed")
            return value

        with patch.object(c, "file_digest", side_effect=change):
            code, out, err = self.cli("pythia-70m", "--path")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("changed", err)

    def test_path_requires_a_known_name(self):
        for args in (["--path"], ["unlisted", "--path"]):
            with self.assertRaises(SystemExit) as exc:
                self.cli(*args)
            self.assertEqual(exc.exception.code, 2)

    def test_missing_subset_does_not_hide_other_results(self):
        self.install("qwen3-8b-q5")
        code, body, err = self.cli("--verify")
        self.assertEqual((code, err), (1, ""))
        states = {r["model"]: r["status"] for r in json.loads(body)}
        self.assertEqual(states.pop("qwen3-8b-q5"), "verified")
        self.assertEqual(list(states.values()), ["missing"] * 4)

    def test_path_cannot_split_stdout_over_multiple_lines(self):
        self.repo = self.repo / "two\nlines"
        self.install("qwen3-8b-q5")
        self.assertEqual(self.cli("qwen3-8b-q5", "--path")[:2], (1, ""))
