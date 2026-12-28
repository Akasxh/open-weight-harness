"""Synthetic parser checks only. No model or feature fitting."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from wsp_studio.pipeline_input import SAMPLE, load, sample


SMALL = (b"id,role,label,width\n"
         b"01,probe,A,.5\n"
         b"1,train,A,-2.5\n"
         b"r2,forget,B,1e3\n"
         b"c,train,B,+4\n"
         b"r1,forget,A,-2.5\n"
         b"p,probe,B,5.\n")


class PipelineInputTests(unittest.TestCase):
    def test_exact_schema_and_order_with_bom_crlf_and_repeated_values(self):
        raw = b"\xef\xbb\xbf" + SMALL.replace(b"\n", b"\r\n")
        expected = {
            "id": "local", "features": ["width"],
            "rows": [{"id": i, "x": [v], "label": label} for i, v, label in (
                ("01", 0.5, "A"), ("1", -2.5, "A"), ("r2", 1000., "B"),
                ("c", 4., "B"), ("r1", -2.5, "A"), ("p", 5., "B"))],
            "train": ["1", "r2", "c", "r1"], "test": ["01", "p"],
            "requests": [{"id": "local", "remove": ["r2", "r1"]}],
        }
        result = load(raw)
        self.assertEqual(result, expected)
        self.assertTrue(all(type(row["x"][0]) is float for row in result["rows"]))
        self.assertEqual(load(SMALL), result)

    def test_sample_exclusive_and_owner_only(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "fruit.csv"
            info = sample(file)
            self.assertEqual(info["sha256"], sha256(SAMPLE).hexdigest())
            self.assertEqual(info["classes"], ["juice", "snack", "table"])
            self.assertEqual(file.stat().st_mode & 0o077, 0)
            with self.assertRaises(FileExistsError):
                sample(file)
            self.assertEqual(file.read_bytes(), SAMPLE)
            task = load(file.read_bytes())
        self.assertEqual(task["features"], ["mass_g", "firmness_n"])
        self.assertEqual((len(task["train"]), len(task["test"])), (19, 9))
        self.assertEqual(task["requests"], [dict(id="local", remove=["tray07"])])
        self.assertIn("tray07", task["train"])

    def test_bad_headers_names_or_widths(self):
        for header in (b"", b"role,id,label,width", b"id,role,class,width", b"id,role,label",
                       b"id,role,label,width,width", b"id,role,label,role", b"id,role,label,id",
                       b"id,role,label,label", b"id,role,label,width,", b"id,role,label, width"):
            with self.subTest(header=header), self.assertRaises(ValueError):
                load(SMALL.replace(b"id,role,label,width", header))
        for old in (b"width", b"r1", b"A"):
            for bad in (b"", b"a"*65, b"_x", b"aa bb", b"path/item", b"x ", b"x\x00", b"\xc3\xa9"):
                with self.subTest(old=old, bad=bad), self.assertRaises(ValueError):
                    load(SMALL.replace(old, bad))
        token = b"X" + b"a-."*20 + b"_12"
        self.assertEqual(load(SMALL.replace(b"width", token))["features"], [token.decode()])

    def test_reject_missing_roles_uncovered_labels_duplicate_ids_and_invalid_csv(self):
        for raw in (
            b"", SMALL.replace(b"forget", b"train"), SMALL.replace(b"probe", b"train"),
            SMALL.replace(b"train,B", b"train,A"), SMALL.replace(b"forget,A", b"forget,C"),
            SMALL.replace(b"probe,B", b"probe,C"), SMALL.replace(b"probe", b"test"),
            SMALL.replace(b"r1", b"01"), SMALL.replace(b"r1", b"1"),
            SMALL.replace(b".5\n", b".5,1\n"), SMALL.replace(b",+4", b""),
            SMALL + b"\n", SMALL + b'"unterminated', b"\xff" + SMALL,
        ):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                load(raw)

    def test_decimal_syntax_and_limits(self):
        for bad in (b"", b"+", b"1_000", b"1e", b"infinity", b"NaN", b"-inf", b"\t3", b"1 ",
                    b"1000000.00000000001", b"-1000001", b"1e9999", b"1e-9999", b"0xff"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                load(SMALL.replace(b"+4", bad))
        for valid in (b"-1000000.0", b"1e6", b"+0", b"-.25"):
            self.assertEqual(load(SMALL.replace(b"+4", valid))["rows"][3]["x"], [float(valid)])

    def test_safe_error_diagnostics(self):
        for old, new in ((b"width", b"secret name"), (b"probe", b"secret"), (b"r1", b"secret/"),
                         (b"+4", b"secret"), (b"probe,B", b"probe,secret")):
            with self.assertRaises(ValueError) as caught:
                load(SMALL.replace(old, new))
            self.assertNotIn("secret", str(caught.exception))

    def test_population_and_byte_caps(self):
        training = b"".join(f"t{i},train,c{i%16},0\n".encode() for i in range(4095))
        probes = b"".join(f"p{i},probe,c1,0\n".encode() for i in range(1024))
        raw = b"id,role,label,x\nf,forget,c1,1\n" + training + probes
        doc = load(raw)
        self.assertEqual((len(doc["train"]), len(doc["test"])), (4096, 1024))
        for invalid in (raw + b"more,probe,c1,1\n", raw + b"more,train,c1,1\n",
                        raw + b"more,forget,c1,1\n", raw.replace(b"t1,train,c1", b"t1,train,c16"),
                        b"x" * ((8 << 20) + 1), SMALL.decode(), bytearray(SMALL)):
            with self.assertRaises(ValueError):
                load(invalid)

    def test_feature_count_boundary(self):
        def csv_bytes(width):
            columns = ",".join(f"value{i}" for i in range(width))
            content = [f"id,role,label,{columns}"]
            content += [f"{i},{role},{label}" + ",0"*width
                        for i, role, label in zip("1234", ("train", "train", "probe", "forget"), "abab")]
            return "\n".join(content).encode()

        self.assertEqual(len(load(csv_bytes(128))["features"]), 128)
        with self.assertRaises(ValueError):
            load(csv_bytes(129))
