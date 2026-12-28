"""Offline fixtures only. No source archive, model, download or extraction."""

from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

from wsp_studio import digit_data as digits


def _row(i):
    bins = [str((i + j) % 17) for j in range(64)]
    return (" " + ", ".join(bins + [str(i % 10)]) + "\t\r\n").encode("ascii")


def _zip(*members):
    buf = BytesIO()
    with ZipFile(buf, "w", compression=ZIP_DEFLATED) as z:
        for name, data in members:
            z.writestr(name, data)
    return buf.getvalue()


def _pin(spec, data, **options):
    return replace(spec, size=len(data), digest=sha256(data).hexdigest(), **options)


class DigitDataTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.folder / "synthetic.zip"

    def synthetic(self, raw, train, test):
        self.path.write_bytes(raw)
        with patch.multiple(digits, _SIZE=len(raw), SHA256=sha256(raw).hexdigest(),
                            _TRAIN=train, _TEST=test):
            return digits.load(self.path)

    def test_full_counts_and_split_orders_without_extraction(self):
        train = b"".join(_row(i) for i in range(3823))
        test = b"".join(_row(i + 3) for i in range(1797))
        raw = _zip(("optdigits.tes", test), ("optdigits.tra", train), ("extra.txt", b"unused"))
        a, b = self.synthetic(raw, _pin(digits._TRAIN, train), _pin(digits._TEST, test))
        self.assertEqual(list(self.folder.iterdir()), [self.path])
        self.assertEqual(self.path.read_bytes(), raw)
        self.assertEqual((len(a), len(b)), (384, 160))
        for rows, offset, digest in (
                (a, 0, "618eb86e492c1c34cdec31fbbd97bbde8f813dfa3dee2acee786879ed1ff4985"),
                (b, 3, "46fb4af9196b31c9d802953f5e2a99bc21f69d02c00aa33eb6c53e3fc442a4db")):
            ids = [r["id"] for r in rows]
            order = ",".join(map(str, ids)).encode("ascii")
            self.assertEqual(sha256(order).hexdigest(), digest)
            self.assertEqual(len(set(ids)), len(rows))
            for row in rows:
                i = row["id"] + offset
                self.assertEqual(row, dict(id=row["id"], pixels=[(i + j) % 17 for j in range(64)],
                                           label=i % 10))
        self.assertEqual(sum(digits.groups(a), []), [r["id"] for r in a])

    def test_original_length_and_digest_checked_before_zip_reader(self):
        with patch.object(digits, "ZipFile", side_effect=AssertionError("opened unpinned archive")):
            for size in (591291, 591292, 591293):
                self.path.write_bytes(b"x" * size)
                with self.assertRaises(ValueError):
                    digits.load(self.path)

    def test_member_hash_size_name_and_uniqueness(self):
        a, b = _row(1), _row(2)
        train = _pin(digits._TRAIN, a, rows=1, take=1)
        test = _pin(digits._TEST, b, rows=1, take=1)
        raw = _zip((train.name, a), (test.name, b))
        for spec in (replace(test, size=len(b) + 1), replace(test, digest="0" * 64)):
            with self.assertRaises(ValueError):
                self.synthetic(raw, train, spec)
        with self.assertWarns(UserWarning):
            duplicate = _zip((train.name, a), (train.name, a), (test.name, b))
        nested = _zip(("subdir/" + train.name, a), (test.name, b))
        for bad in (duplicate, nested, _zip((train.name, a)), b"no ZIP here"):
            with self.assertRaises(ValueError):
                self.synthetic(bad, train, test)

    def test_corrupt_unselected_rows_still_fail(self):
        # Keep the lower of two ID digests, corrupt only the other source row.
        omitted = max(range(2), key=lambda i: sha256(f"optdigits-v1/{i}".encode()).digest())
        good = _row(1)
        test = _pin(digits._TEST, good, rows=1, take=1)
        bad_fields = (b"17", b"-1", b"+1", b"3.0", b"", b"1e0", b"\xff")
        cases = [word + b"," + b"0," * 63 + b"0\n" for word in bad_fields]
        cases += [b"0," * 64 + b"10\n", b"0," * 63 + b"0\n", b"0," * 65 + b"0\n", b""]
        for bad in cases:
            rows = [good, good]
            rows[omitted] = bad
            data = b"".join(rows)
            train = _pin(digits._TRAIN, data, rows=2, take=1)
            with self.subTest(field=bad[:4]), self.assertRaises(ValueError):
                self.synthetic(_zip((train.name, data), (test.name, good)), train, test)

    def test_group_sizes_and_id_validation(self):
        rows = [dict(id=i) for i in reversed(range(384))]
        groups = digits.groups(rows)
        self.assertEqual([len(g) for g in groups], [1] * 16 + [4] * 16 + [19] * 16)
        self.assertEqual(sum(groups, []), list(reversed(range(384))))
        for bad in (rows[:-1], rows + [dict(id=384)], rows[:-1] + [rows[0]],
                    rows[:-1] + [{}], rows[:-1] + [dict(id=True)],
                    rows[:-1] + [dict(id=3823)], rows[:-1] + [dict(id=-1)]):
            with self.assertRaises(ValueError):
                digits.groups(bad)


if __name__ == "__main__":
    unittest.main()
