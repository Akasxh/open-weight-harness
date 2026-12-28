"""The release accepts an arbitrary snapshot directory without searching elsewhere."""

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from wsp_studio import checkpoints


class Locations(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve() / "my snapshot"
        self.root.mkdir()
        pins = {}
        meta = {}
        for name, (rev, filename, _, role) in checkpoints.PINS.items():
            pins[name] = rev, filename, sha256(filename.encode()).hexdigest(), role
            meta[name] = {k: sha256(k.encode()).hexdigest() for k in checkpoints._METADATA[name]}
        self.enterContext(patch.object(checkpoints, "PINS", pins))
        self.enterContext(patch.object(checkpoints, "_METADATA", meta))
        self.enterContext(patch.object(checkpoints, "_directory", side_effect=AssertionError("fallback")))

    def install(self, name):
        weight = checkpoints.PINS[name][1]
        for key in [*checkpoints._METADATA[name], weight]:
            (self.root / key).write_bytes(key.encode())
        return self.root / weight

    def cli(self, *args):
        with redirect_stdout(StringIO()) as stdout, redirect_stderr(StringIO()) as stderr:
            result = checkpoints.main(list(args))
        self.assertNotIn(str(self.root), stderr.getvalue())
        return result, stdout.getvalue(), stderr.getvalue()

    def test_explicit_snapshot_and_path_free_inventory(self):
        for name in checkpoints.PINS:
            with self.subTest(name=name):
                weight = self.install(name)
                query = [name, "--location", str(self.root)]
                code, out, err = self.cli(*query, "--verify")
                self.assertEqual((code, err), (0, ""))
                self.assertEqual(json.loads(out)[0]["status"], "verified")
                self.assertNotIn(str(self.root), out)
                target = weight if weight.suffix == ".gguf" else self.root
                self.assertEqual(self.cli(*query, "--path"), (0, str(target) + "\n", ""))

    def test_gguf_must_have_the_expected_name(self):
        name = "qwen3-8b-q5"
        path = self.install(name)
        self.assertEqual(checkpoints.resolve(name, location=path), path)
        other = path.with_name("different.gguf")
        other.write_bytes(path.read_bytes())
        result = self.cli(name, "--location", str(other), "--path")
        self.assertEqual(result[:2], (1, ""))

    def test_missing_incomplete_and_corrupt_directories_never_fall_back(self):
        name = "pythia-70m"
        for path in [self.root / "absent", self.root]:
            self.assertEqual(self.cli(name, "--location", str(path), "--path")[:2], (1, ""))
        self.install(name)
        (self.root / "tokenizer.json").write_bytes(b"corrupt")
        result = self.cli(name, "--location", str(self.root), "--path")
        self.assertEqual(result[:2], (1, ""))
        self.assertIn("tokenizer.json mismatch", result[2])

    def test_ambiguous_cli_input(self):
        for args in [["--location", "."], ["pythia-70m", "--location", " "],
                     ["pythia-70m", "--location", ".", "--repo", "."]]:
            with self.subTest(args=args), self.assertRaises(SystemExit) as error:
                self.cli(*args)
            self.assertEqual(error.exception.code, 2)
        with self.assertRaises(ValueError):
            checkpoints.inventory(location=self.root)
