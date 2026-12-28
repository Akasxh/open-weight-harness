"""Read an operator's numeric CSV for one local standardizer removal request."""

import csv
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import io
import os
import re


class InvalidPipelineCSV(ValueError):
    """Public parser guidance. Messages contain only fixed text and row numbers."""


_HEADER = ["id", "role", "label"]
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")

# Fictional fruit packing bins. The scale measured a full tray on row tray07.
# The outlier changes the scale of mass much more than that of firmness.
SAMPLE = b"""id,role,label,mass_g,firmness_n
s01,train,snack,98.3,64.2
t01,train,table,208.6,58.3
j01,train,juice,154.8,23.4
s02,train,snack,106.2,60.9
t02,train,table,193.4,55.6
j02,train,juice,127.3,26.5
tray07,forget,table,2348.7,61.4
s03,train,snack,114.7,66.8
t03,train,table,222.9,60.1
j03,train,juice,186.5,18.9
s04,train,snack,101.6,62.5
t04,train,table,204.1,53.8
j04,train,juice,165.9,28.6
s05,train,snack,125.8,59.7
t05,train,table,197.3,61.9
j05,train,juice,111.4,22.1
s06,train,snack,109.5,63.6
t06,train,table,214.2,57.2
j06,train,juice,202.7,24.8
p01,probe,snack,112.1,63.9
p02,probe,table,201.7,65.5
p03,probe,juice,146.4,25.1
p04,probe,snack,121.9,54.6
p05,probe,table,191.3,56.7
p06,probe,juice,177.8,21.2
p07,probe,snack,117.6,58.9
p08,probe,table,181.2,64.3
p09,probe,juice,130.5,27.4
"""


def sample(path):
    """Write a new owner-only CSV and return its public sample metadata."""
    classes = sorted({row["label"] for row in load(SAMPLE)["rows"]})
    with open(path, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as stream:
        stream.write(SAMPLE)
    return dict(status="created", classes=classes, sha256=sha256(SAMPLE).hexdigest())


def _value(text):
    if _NUMBER.fullmatch(text):
        try:
            value = Decimal(text)
            if value.copy_abs() <= 1_000_000:
                result = float(value)
                if result or not value:  # Reject nonzero values rounded to zero.
                    return result
        except InvalidOperation:
            pass
    raise InvalidPipelineCSV("expected finite decimal features with magnitude at most 1000000")


def load(raw: bytes) -> dict:
    """Preserve source order. Training includes withdrawn IDs until removal."""
    if type(raw) is not bytes or len(raw) > 8 << 20:
        raise InvalidPipelineCSV("expected at most 8 MiB of CSV bytes")
    try:
        reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        header = next(reader, [])
        features = header[3:]
        if (header[:3] != _HEADER or not 1 <= len(features) <= 128
                or len(header) != len(set(header)) or not all(map(_NAME.fullmatch, features))):
            raise InvalidPipelineCSV("expected id,role,label and 1–128 distinct valid feature names")

        rows, train, test, remove = [], [], [], []
        seen, retained = set(), set()
        for i, record in enumerate(reader, 2):
            if len(record) != len(header):
                raise InvalidPipelineCSV(f"wrong field count in record {i}")
            key, role, label = record[:3]
            if not _NAME.fullmatch(key) or key in seen or not _NAME.fullmatch(label):
                raise InvalidPipelineCSV(f"invalid ID, duplicate ID or invalid label in record {i}")
            seen.add(key)
            if role == "probe":
                test.append(key)
            elif role in ("train", "forget"):
                train.append(key)
                if role == "forget":
                    remove.append(key)
                else:
                    retained.add(label)
            else:
                raise InvalidPipelineCSV(f"expected train, forget or probe in record {i}")
            if len(train) > 4096 or len(test) > 1024:
                raise InvalidPipelineCSV("at most 4096 train and forget rows combined and 1024 probes")
            rows.append(dict(id=key, x=[_value(s) for s in record[3:]], label=label))
    except (UnicodeError, csv.Error):
        raise InvalidPipelineCSV("expected valid UTF-8 CSV") from None
    if not remove and not test:
        raise InvalidPipelineCSV("include at least one forget row and one probe (role=forget and role=probe)")
    if not test:
        raise InvalidPipelineCSV("include at least one probe row with role=probe")
    if not remove:
        raise InvalidPipelineCSV("include at least one forget row with role=forget")
    if not 2 <= len(retained) <= 16 or any(row["label"] not in retained for row in rows):
        raise InvalidPipelineCSV("train rows must cover all labels and contain 2–16 classes")
    return dict(id="local", features=features, rows=rows, train=train, test=test,
                requests=[dict(id="local", remove=remove)])
