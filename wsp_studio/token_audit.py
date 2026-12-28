"""Audit two named logits against every other next-token candidate.

The caller supplies complete vectors from the same vocabulary. A compact row
preserves the unrestricted top decision and tie multiplicity, but cannot prove
the source vector's provenance. This diagnostic does not authorize a release.
"""

from decimal import Decimal, InvalidOperation
import json
import math
import os
import re
import stat

import numpy as np


MAX_BYTES = 8 << 20
MAX_ROWS = 4096
MAX_WIDTH = 2_000_000
MAX_LOGIT = 10**20
_SLUG = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}")
_ROW = {"id", "role", "width", "new_id", "old_id", "new_logit", "old_logit",
        "other_id", "other_logit", "other_count"}
_COUNTS = ("target", "protect", "pair_gains", "pair_losses", "top_gains", "top_losses",
           "pair_gains_without_top", "greedy_gains", "greedy_losses", "old_supported",
           "old_losses", "winner_changes")


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _slug(value):
    _need(type(value) is str and _SLUG.fullmatch(value), "Expected a short ASCII identifier")


def _token(value, width, *, capture=False):
    if capture and isinstance(value, np.integer) and value.dtype.kind in "iu":
        value = int(value)
    _need(type(value) is int and 0 <= value < width, "Invalid token index")
    return value


def _score(value, from_json):
    if from_json and type(value) is Decimal:
        # Accept the ordinary shortest JSON spelling of a binary64 score, or
        # its exact decimal expansion. Keep the original for a tie check.
        number = float(value)
        _need(math.isfinite(number) and value.copy_abs() <= MAX_LOGIT and
              value in (Decimal(repr(number)), Decimal.from_float(number)),
              "Logit outside range or unsafe rounding")
        return number
    _need(type(value) in (int, float) and abs(value) <= MAX_LOGIT and float(value) == value,
          "Expected a finite, exactly representable logit in range")
    return float(value)


def _row(row, from_json=False):
    _need(type(row) is dict and row.keys() == _ROW, "Invalid compact row schema")
    _slug(row["id"])
    _need(type(row["role"]) is str and row["role"] in ("target", "protect"), "Invalid row role")
    width = row["width"]
    _need(type(width) is int and 3 <= width <= MAX_WIDTH, "Invalid vocabulary width")
    new, old, other = (_token(row[k], width) for k in ("new_id", "old_id", "other_id"))
    _need(len({old, new, other}) == 3, "Expected three distinct token indices")
    count = row["other_count"]
    # Other maxima cannot precede the smallest maximizing ID.
    available = width - other - (new > other) - (old > other)
    _need(type(count) is int and 1 <= count <= available, "Impossible other-token tie count")
    supplied = [row[k] for k in ("new_logit", "old_logit", "other_logit")]
    a, b, c = (_score(value, from_json) for value in supplied)
    _need(len(set(supplied)) == len({a, b, c}), "Rounding would merge distinct logits")
    _need(c != -MAX_LOGIT or count == width - 2, "Inconsistent lower-bound maximum")
    return dict(id=row["id"], role=row["role"], width=width, new_id=new, old_id=old,
                new_logit=a, old_logit=b, other_id=other, other_logit=c, other_count=count)


def _snapshot(obj, *, from_json=False):
    _need(type(obj) is dict and obj.keys() == {"format", "vocabulary", "rows"},
          "Invalid snapshot schema")
    _need(type(obj["format"]) is int and obj["format"] == 1, "Unsupported snapshot format")
    _slug(obj["vocabulary"])
    rows = obj["rows"]
    _need(type(rows) is list and 1 <= len(rows) <= MAX_ROWS, "Invalid snapshot row count")
    clean = [_row(row, from_json) for row in rows]
    _need(len({row["id"] for row in clean}) == len(rows), "Repeated case identifier")
    _need(len({row["width"] for row in clean}) == 1, "Inconsistent vocabulary width")
    return dict(format=1, vocabulary=obj["vocabulary"], rows=clean)


def _best_other(values, old, new):
    """Scan the complement in token order without masking the caller's logits."""
    lo, hi = sorted((old, new))
    winner, peak, count = None, -math.inf, 0
    for start, stop in ((0, lo), (lo + 1, hi), (hi + 1, len(values))):
        if start == stop:
            continue
        part = values[start:stop]
        index = int(np.argmax(part))
        value = float(part[index])
        if value > peak:
            winner, peak, count = start + index, value, 0
        if value == peak:
            count += int(np.count_nonzero(part == part[index]))
    return winner, peak, count


def reduce_logits(logits, *, case_id, role, new_id, old_id):
    """Reduce one complete, finite 1-D NumPy float16/32/64 vector without mutation.

    Token positions are zero-based. The other peak excludes both named IDs.
    All tied peaks use the smallest index, irrespective of array memory layout.
    """
    _need(isinstance(logits, np.ndarray) and not np.ma.isMaskedArray(logits),
          "Expected an unmasked NumPy array")
    values = np.asarray(logits)
    _need(values.ndim == 1 and values.dtype.kind == "f" and values.itemsize in (2, 4, 8),
          "Expected one vector of float16, float32 or float64 logits")
    width = len(values)
    _need(3 <= width <= MAX_WIDTH, "Invalid vocabulary width")
    new = _token(new_id, width, capture=True)
    old = _token(old_id, width, capture=True)
    _need(new != old, "Expected different old and new indices")
    _need(np.isfinite(values).all() and -MAX_LOGIT <= float(values.min())
          and float(values.max()) <= MAX_LOGIT, "Invalid full-vocabulary logit range")
    other, peak, count = _best_other(values, old, new)
    return _row(dict(id=case_id, role=role, width=width, new_id=new, old_id=old,
                     new_logit=float(values[new]), old_logit=float(values[old]),
                     other_id=other, other_logit=peak, other_count=count))


def _decision(row):
    a, b, c = row["new_logit"], row["old_logit"], row["other_logit"]
    peak = max(a, b, c)
    winner = min(i for i, value in ((row["new_id"], a), (row["old_id"], b),
                                    (row["other_id"], c)) if value == peak)
    multiplicity = (a == peak) + (b == peak) + (row["other_count"] if c == peak else 0)
    return dict(new_logit=a, old_logit=b, other_id=row["other_id"], other_logit=c,
                other_count=row["other_count"], winner=winner, tie=multiplicity > 1,
                pair_gap=a - b, top_gap=a - max(b, c))


def _tally(counts, row):
    left, right = row["before"], row["after"]
    counts[row["role"]] += 1
    if row["role"] == "protect":
        supported = left["old_logit"] > left["new_logit"]
        counts["old_supported"] += supported
        counts["old_losses"] += supported and right["old_logit"] <= right["new_logit"]
        counts["winner_changes"] += left["winner"] != right["winner"]
        return
    first = left["new_logit"] > left["old_logit"]
    last = right["new_logit"] > right["old_logit"]
    top_first = first and left["new_logit"] > left["other_logit"]
    top_last = last and right["new_logit"] > right["other_logit"]
    greedy_first = left["winner"] == row["new_id"]
    greedy_last = right["winner"] == row["new_id"]
    counts["pair_gains"] += last and not first
    counts["pair_losses"] += first and not last
    counts["top_gains"] += top_last and not top_first
    counts["top_losses"] += top_first and not top_last
    counts["pair_gains_without_top"] += last and not first and not top_last
    counts["greedy_gains"] += greedy_last and not greedy_first
    counts["greedy_losses"] += greedy_first and not greedy_last


def compare(before, after):
    """Join complete snapshots in before order and recount three target endpoints.

    A pair hit requires new > old. A strict top hit requires new > every rival.
    A greedy hit can include a tie won by the smallest ID. On protected rows,
    old support is pairwise and winner changes count all rows, including ties.
    """
    a, b = _snapshot(before), _snapshot(after)
    width = a["rows"][0]["width"]
    _need(a["vocabulary"] == b["vocabulary"] and width == b["rows"][0]["width"],
          "Vocabulary or width mismatch")
    by_id = {row["id"]: row for row in b["rows"]}
    _need(by_id.keys() == {row["id"] for row in a["rows"]}, "Mismatched case identifiers")
    counts = dict.fromkeys(_COUNTS, 0)
    rows = []
    for left in a["rows"]:
        right = by_id[left["id"]]
        _need(all(left[key] == right[key] for key in ("role", "new_id", "old_id")),
              "Mismatched case role or token indices")
        row = dict(id=left["id"], role=left["role"], new_id=left["new_id"], old_id=left["old_id"],
                   before=_decision(left), after=_decision(right))
        rows.append(row)
        _tally(counts, row)
    return dict(format=1, vocabulary=a["vocabulary"], width=width, release_authorized=False,
                rows=rows, counts=counts)


def _unique(pairs):
    obj = dict(pairs)
    _need(len(obj) == len(pairs), "Duplicate JSON key")
    return obj


def _integer(text):
    _need(len(text) <= 22, "Integer exceeds input limits")
    return int(text)


def load(path):
    """Read a bounded compact JSON snapshot. Never follow a final symlink."""
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        info = os.fstat(stream.fileno())
        _need(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= MAX_BYTES,
              "Expected a bounded regular snapshot file")
        raw = stream.read(MAX_BYTES + 1)
        _need(len(raw) == info.st_size, "Snapshot size changed")
    try:
        obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique,
                         parse_float=Decimal, parse_int=_integer)
    except (ValueError, InvalidOperation, RecursionError, OverflowError):
        raise ValueError("Invalid compact snapshot JSON") from None
    return _snapshot(obj, from_json=True)


def write(path, snapshot):
    """Validate before creating a private JSON file. Never replace an existing path."""
    raw = (json.dumps(_snapshot(snapshot), allow_nan=False, sort_keys=True,
                      separators=(",", ":")) + "\n").encode("ascii")
    _need(len(raw) <= MAX_BYTES, "Snapshot exceeds input limits")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    with os.fdopen(os.open(path, flags, 0o600), "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
