"""Read the pinned UCI Optical Recognition of Handwritten Digits ZIP offline.

Alpaydin and Kaynak (1998), https://doi.org/10.24432/C50P49, CC BY 4.0.
The selected rows retain original split-local IDs and unscaled 8×8 bin counts.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import stat
from zipfile import BadZipFile, ZipFile


URL = "https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip"
SHA256 = "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0"
_SIZE = 591292


@dataclass(frozen=True)
class _Split:
    name: str
    size: int
    digest: str
    rows: int
    prefix: str
    take: int


_TRAIN = _Split("optdigits.tra", 563639,
                "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd",
                3823, "optdigits-v1/", 384)
_TEST = _Split("optdigits.tes", 264712,
               "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8",
               1797, "optdigits-test-v1/", 160)


def _read(archive):
    def opener(path, flags):
        return os.open(path, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))

    with open(archive, "rb", opener=opener) as src:
        info = os.fstat(src.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size != _SIZE:
            raise ValueError("expected the exact UCI ZIP file size")
        raw = src.read(_SIZE + 1)
    if len(raw) != _SIZE or sha256(raw).hexdigest() != SHA256:
        raise ValueError("digit archive differs from the pinned bytes")
    return raw


def _split(zipfile, spec):
    matches = [item for item in zipfile.infolist() if item.filename == spec.name]
    if len(matches) != 1 or matches[0].orig_filename != spec.name or matches[0].file_size != spec.size:
        raise ValueError(f"expected one correctly sized {spec.name}")
    with zipfile.open(matches[0]) as stream:
        data = stream.read(spec.size + 1)
    if len(data) != spec.size or sha256(data).hexdigest() != spec.digest:
        raise ValueError(f"unexpected bytes in {spec.name}")

    lines = data.splitlines()
    if len(lines) != spec.rows:
        raise ValueError(f"wrong row count in {spec.name}")

    def key(i):
        return sha256(f"{spec.prefix}{i}".encode("ascii")).digest(), i

    order = sorted(range(spec.rows), key=key)[:spec.take]
    selected = set(order)
    rows = {}
    for i, line in enumerate(lines):
        fields = [field.strip() for field in line.split(b",")]
        if len(fields) != 65 or not all(field.isdigit() for field in fields):
            raise ValueError(f"expected 65 unsigned decimal fields at {spec.name} row {i}")
        values = list(map(int, fields))
        if max(values[:64]) > 16 or values[64] > 9:
            raise ValueError(f"out-of-range bin count or label at {spec.name} row {i}")
        if i in selected:
            rows[i] = dict(id=i, pixels=values[:64], label=values[64])
    return [rows[i] for i in order]


def load(archive: Path) -> tuple[list[dict], list[dict]]:
    """Verify the local ZIP and both members, then return 384 train and 160 test rows.

    Every source row is checked. The two independent ID orders use SHA-256
    over the split prefix and unpadded original zero-based decimal index.
    The archive stays in memory. No download or filesystem extraction occurs.
    """
    raw = _read(archive)
    try:
        with ZipFile(BytesIO(raw)) as z:
            return _split(z, _TRAIN), _split(z, _TEST)
    except BadZipFile as exc:
        raise ValueError("invalid digit archive") from exc


def groups(train: list[dict]) -> list[list[int]]:
    """Partition 384 distinct original train IDs in supplied order into D01–D48."""
    if type(train) is not list or len(train) != 384 or not all(
        type(row) is dict and type(row.get("id")) is int and 0 <= row["id"] < _TRAIN.rows
        for row in train
    ):
        raise ValueError("expected 384 rows with original integer train IDs")
    ids = [row["id"] for row in train]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate train ID")
    requests = []
    offset = 0
    for size in (1, 4, 19):
        for _ in range(16):
            requests.append(ids[offset:offset + size])
            offset += size
    return requests
