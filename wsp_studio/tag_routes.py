"""Fit and route seven absolute output rows on a small, ordered training panel.

A reference fit checks only the supplied 16 final hidden vectors. It does
not establish the full decoder's top prediction or transfer to new inputs.
The route resolver uses observed token IDs, independently of the proposed
row permutations.
"""

import math

import numpy as np


STATES = tuple(f"{i:03b}" for i in range(8))
_ACTIVE = (0, 1, 2, 6)
_LIMIT = 0.05


def _matrix(value, rows):
    if (type(value) is not np.ndarray or value.dtype != np.float32 or value.ndim != 2
            or value.shape[0] != rows or not value.shape[1] or not np.isfinite(value).all()):
        raise ValueError(f"expected a finite FP32 matrix with {rows} rows")


def fit(hidden, logits, class_ids):
    """Fit seven full FP32 rows with the minimum-norm FP64 Gram solve.

    The four consecutive groups of four examples target slots 0, 1, 2 and
    6. Slots refer to the caller's class_ids order. All targets use the
    original full-vocabulary peak, including tokens outside these slots.
    Returns (rows, info). Condition numbers use the spectral norm. The
    residual checks the stored FP32 rows with a reference FP64 product.
    """
    _matrix(hidden, 16)
    _matrix(logits, 16)
    if (type(class_ids) not in (list, tuple) or len(class_ids) != 7
            or any(type(i) is not int or not 0 <= i < logits.shape[1] for i in class_ids)
            or len(set(class_ids)) != 7):
        raise ValueError("expected seven distinct in-range tag IDs")

    h = hidden.astype(np.float64)
    peak = logits.max(axis=1, keepdims=True).astype(np.float64)
    offsets = np.full((16, 7), -14.0)
    offsets[:, _ACTIVE] = 2.0
    offsets[np.arange(16), np.repeat(_ACTIVE, 4)] = 24.0
    targets = peak + offsets
    if np.abs((targets - peak) - offsets).max() > _LIMIT:
        raise ValueError("vocabulary peak is too large to represent the requested offsets")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            rank = int(np.linalg.matrix_rank(h))
            if rank != 16:
                raise ValueError("training hidden vectors must have full row rank")
            gram = h @ h.T
            condition = float(np.linalg.cond(h))
            gram_condition = float(np.linalg.cond(gram))
            rows = h.T @ np.linalg.solve(gram, targets)
            values = np.ascontiguousarray(rows.T, dtype=np.float32)
            residual = float(np.abs(h @ values.astype(np.float64).T - targets).max())
    except (np.linalg.LinAlgError, FloatingPointError) as exc:
        raise ValueError("degenerate or unrepresentable tag fit") from exc
    if not all(map(math.isfinite, (condition, gram_condition, residual))) or residual > _LIMIT:
        raise ValueError("invalid fit or FP32 reference residual exceeds 0.05")
    return values, dict(rank=rank, condition=condition, gram_condition=gram_condition,
                        max_abs_residual=residual)


def slots(state):
    """Return the seven source indices. Left to right, 1 keeps old and 0 swaps to current."""
    if type(state) is not str or state not in STATES:
        raise ValueError("expected a three-bit state")
    order = list(range(7))
    for i, bit in enumerate(state):
        if bit == "0":
            order[i], order[i + 3] = order[i + 3], order[i]
    return order


def target(state):
    """Return intended output slots in topic order, including stable slot 6."""
    return slots(state)[:3] + [6]


def version(values, state):
    """Permute whole rows of the fitted version into an independent FP32 matrix."""
    _matrix(values, 7)
    return np.ascontiguousarray(values[slots(state)])


def resolve(observations, roles):
    """Select the unique measured state matching the requested old/current roles.

    Each of the eight states must supply four top-token IDs in topic order.
    Unknown bits, indistinguishable endpoints, unstable reference tokens and
    missing or multiple matches return '?'. Malformed evidence raises ValueError.
    Only the observed four outputs are compared. No gold labels are consulted.
    """
    if type(observations) is not dict or observations.keys() != set(STATES):
        raise ValueError("expected all eight observed states")
    for row in observations.values():
        if type(row) is not list or len(row) != 4 or any(type(i) is not int or i < 0 for i in row):
            raise ValueError("expected four nonnegative token IDs per state")
    if type(roles) is not str or (roles != "?" and (len(roles) != 3 or set(roles) - set("01?"))):
        raise ValueError("expected three role bits or '?'")
    old, live = observations["111"], observations["000"]
    if "?" in roles or old[3] != live[3] or any(old[i] == live[i] for i in range(3)):
        return "?"
    wanted = [old[i] if bit == "1" else live[i] for i, bit in enumerate(roles)] + [live[3]]
    matches = [s for s in STATES if observations[s] == wanted]
    return matches[0] if len(matches) == 1 else "?"
