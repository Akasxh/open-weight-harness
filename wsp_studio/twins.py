"""Find baseline rows for a proposed vocabulary exchange. No model or tokenizer calls."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .record import canonical


_MAX_ID = 2**63 - 1


def _matrix(value, *, mask=False):
    try:
        a = np.asarray(value)
    except (TypeError, RuntimeError, OverflowError, ValueError) as exc:
        raise ValueError("expected a rectangular CPU matrix") from exc
    if (a.ndim != 2 or not 1 <= a.shape[0] <= 4096 or not 1 <= a.shape[1] <= 8192
            or a.size > 2**20):
        raise ValueError("expected a nonempty batch up to 4096 rows, 8192 columns and 2**20 slots")
    if mask:
        if a.dtype.kind not in "biuf" or not np.all((a == 0) | (a == 1)):
            raise ValueError("attention_mask must be binary")
    else:
        if a.dtype.kind not in "iu" or int(a.min()) < 0 or int(a.max()) > _MAX_ID:
            raise ValueError("expected nonnegative integer IDs in the signed 64-bit range")
        # NumPy promotes mixed boolean/integer Python lists to integer arrays.
        if isinstance(value, (list, tuple)) and any(
            isinstance(v, (bool, np.bool_)) for row in value for v in row
        ):
            raise ValueError("booleans are not token or position IDs")
    return a


def _digest(pair, scope, tied, arrays):
    layout = [(a.shape, a.dtype.str, a.strides) for a in arrays]
    h = sha256(canonical(["wsp.twins.v1", pair, scope, tied, layout]) + b"\0")
    for a in arrays:
        h.update(np.ascontiguousarray(a))
    return h.hexdigest()


@dataclass(frozen=True, slots=True)
class TwinPlan:
    """Row indices refer only to the original, unedited batch in its exact order."""

    rows: tuple[int, int]
    scope: str
    tied: bool
    shape: tuple[int, int]
    lengths: tuple[int, ...]
    exposed: tuple[bool, ...]
    donors: tuple[int | None, ...]
    digest: str

    @property
    def missing(self):
        """Zero-based rows that need a physical evaluation."""
        return tuple(i for i, donor in enumerate(self.donors) if donor is None)

    @property
    def positions(self):
        """Per-slot positions, starting at zero on the first visible token."""
        return tuple((0,) * (self.shape[1] - n) + tuple(range(n)) for n in self.lengths)

    def validate(self, input_ids, attention_mask, *, position_ids=None):
        """Reject changed contents, row order, padding, dtype, strides or derived positions."""
        current = plan(input_ids, attention_mask, *self.rows, scope=self.scope, tied=self.tied,
                       position_ids=position_ids)
        if current != self:
            raise ValueError("batch or layout drift. Rebuild the plan and verify the physical edit.")


def plan(input_ids, attention_mask, a, b, *, scope, tied, position_ids=None) -> TwinPlan:
    """Plan a two-token exchange using exact padded token rows from one CPU batch.

    A donor supplies its baseline score vector before the output columns are
    exchanged. A lookup alone does not verify numerical equivalence.
    """
    if (type(a) is not int or type(b) is not int or a == b or not 0 <= a <= _MAX_ID
            or not 0 <= b <= _MAX_ID):
        raise ValueError("choose two distinct nonnegative integer token IDs")
    if type(scope) is not str or scope not in ("shared", "output_only") or type(tied) is not bool:
        raise ValueError("specify shared or output_only scope and the actual boolean tie state")
    pair = min(a, b), max(a, b)
    ids = _matrix(input_ids)
    mask = _matrix(attention_mask, mask=True)
    if ids.shape != mask.shape:
        raise ValueError("input_ids and attention_mask must have the same shape")
    active = mask.astype(bool, copy=False)
    if not active[:, -1].all() or (active[:, :-1] & ~active[:, 1:]).any():
        raise ValueError("each mask row must be left padding followed by at least one active token")
    expected = np.maximum(0, active.cumsum(axis=1, dtype=np.int64) - 1)
    positions = expected if position_ids is None else _matrix(position_ids)
    if not np.array_equal(positions, expected):
        raise ValueError("position_ids must equal the cumulative mask minus one, clamped at zero")
    digest = _digest(pair, scope, tied, (ids, mask, positions))
    lengths = tuple(active.sum(axis=1).tolist())
    tokens = ids.astype(np.int64, copy=False)
    exposed = tuple((((tokens == a) | (tokens == b)) & active).any(axis=1).tolist())
    donors = list(range(len(ids)))
    if scope == "shared" and tied:
        # In one left-padded rectangle, length determines the entire mask and
        # positions. Exact row bytes include even the inactive padding IDs.
        first = {}
        for i, n in enumerate(lengths):
            first.setdefault((n, tokens[i].tobytes()), i)
        for i, n in enumerate(lengths):
            if exposed[i]:
                src = tokens[i, -n:]
                twin = tokens[i].copy()
                twin[-n:] = np.where(src == a, b, np.where(src == b, a, src))
                donors[i] = first.get((n, twin.tobytes()))
    return TwinPlan(pair, scope, tied, ids.shape, lengths, exposed, tuple(donors), digest)
