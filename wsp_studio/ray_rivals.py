"""Rank-one response rivals for three target rows followed by five controls.

All constraints are closed intervals on X @ k, with arbitrary signed bounds.
No logits, tie identities or model are available here. A boundary is feasible
for this mathematical problem. Inspect the reported FP32 response violations
and always verify physical winner IDs independently, including ties.
"""

from itertools import combinations, product

import numpy as np


_ROWS = tuple(range(8))
_EPS = np.finfo(np.float64).eps
_RCOND = 32 * _EPS


def _inputs(inputs, bounds, hits):
    x, b, h = map(np.asarray, (inputs, bounds, hits))
    if (x.ndim != 2 or x.shape[0] != 8 or x.shape[1] == 0 or x.dtype.kind not in "iuf"
            or b.shape != (8, 2) or b.dtype.kind not in "iuf"
            or h.shape != (3,) or h.dtype.kind != "b"):
        raise ValueError("expected X[8,D], bounds[8,2] and three Boolean target hits")
    x, b = x.astype(np.float64), b.astype(np.float64)
    if not np.isfinite(x).all() or np.isnan(b).any():
        raise ValueError("expected finite inputs and non-NaN bounds")
    return x, b, h


def _empty(b):
    lo, hi = b.T
    return np.flatnonzero((lo > hi) | np.isposinf(lo) | np.isneginf(hi)).tolist()


def _finish(x, b, k, required, cost, **details):
    """Validate the real solve, then report literal rounded responses separately."""
    rows = list(required)
    if not np.isfinite(k).all():
        raise FloatingPointError
    cost["verification_rows"] += 8
    response = x @ k
    violation = np.maximum(b[:, 0] - response, response - b[:, 1])
    # Orthogonal reduction and the final length-D product each incur roundoff.
    # A residual beyond backward error is a failed solve, never an FP32 pass.
    tol = 64 * _EPS * max(8, x.shape[1]) * np.max(np.abs(x), axis=1) * np.sum(np.abs(k))
    if not np.isfinite(response).all() or np.any(violation[rows] > tol[rows]):
        raise FloatingPointError
    cost["casts"] += 1
    key = k.astype(np.float32)
    if not np.isfinite(key).all():
        raise FloatingPointError
    if not np.any(key):
        return None, dict(status="zero_key" if not np.any(k) else "rounded_to_zero", **details)
    cost["verification_rows"] += 8
    rounded = key.astype(np.float64)
    exposures = x @ rounded
    if not np.isfinite(exposures).all():
        raise FloatingPointError
    outside = np.flatnonzero((exposures < b[:, 0]) | (exposures > b[:, 1])).tolist()
    return key, dict(status="ok", norm=float(np.linalg.norm(rounded)), required_rows=rows,
                     exposures=exposures.tolist(), violated_rows=outside,
                     required_violations=[i for i in outside if i in rows],
                     fp64_max_violation=max(0., float(np.max(violation[rows]))), **details)


def _free(x, b, cost, info):
    """Enumerate all independent active faces in at most eight dimensions.

    For a nonempty closed polyhedron the nearest point to zero lies in the
    span of the active normals. A linearly independent subset gives the same
    minimum-norm equality solution. All original inequalities still apply.
    """
    if info["empty_rows"]:
        return None, dict(status="empty_bounds")
    # Normalize each nonzero row. Thin QR needs D by at most 8, never D by D
    # for a wide model. Every discarded orthogonal component only adds norm.
    scale = np.max(np.abs(x), axis=1)
    scale[scale == 0] = 1.
    bounds = b / scale[:, None]
    cost["qr"] += 1
    q, r = np.linalg.qr((x / scale[:, None]).T, mode="reduced")
    a = r.T
    cost["rank_svd"] += 1
    singular = np.linalg.svd(a, compute_uv=False)
    info["rank"] = int(np.count_nonzero(singular > _RCOND * singular[0]))
    choices = [tuple(dict.fromkeys(v for v in pair if np.isfinite(v))) for pair in bounds]
    axes = [i for i in _ROWS if choices[i]]
    row_norm = np.linalg.norm(a, axis=1)
    best = None
    for size in range(len(axes) + 1):
        for face in combinations(axes, size):
            cost["supports"] += 1
            endpoints = list(product(*(choices[i] for i in face)))
            n = len(endpoints)
            cost["faces"] += n
            if not size:
                z = np.zeros((a.shape[1], 1))
            elif size > a.shape[1]:
                cost["dependent_faces"] += n
                continue
            else:
                # One small factorization for every lower/upper choice here.
                cost["lstsq"] += 1
                cost["right_hand_sides"] += n
                z, _, rank, _ = np.linalg.lstsq(a[list(face)], np.asarray(endpoints).T,
                                                rcond=_RCOND)
                if rank < size:
                    cost["dependent_faces"] += n
                    continue
            if not np.isfinite(z).all():
                raise FloatingPointError
            cost["constraint_rows"] += 8 * n
            norms = np.hypot.reduce(z, axis=0)
            if not np.isfinite(norms).all():
                raise FloatingPointError
            values = a @ z
            tol = 128 * _EPS * row_norm[:, None] * norms
            valid = np.flatnonzero(((values >= bounds[:, :1] - tol)
                                    & (values <= bounds[:, 1:] + tol)).all(axis=0))
            cost["feasible_faces"] += len(valid)
            if len(valid):
                index = int(valid[np.argmin(norms[valid])])
                if best is None or norms[index] < best[0]:
                    best = float(norms[index]), z[:, index].copy(), list(face)
    if best is None:
        return None, dict(status="no_feasible_face")
    norm, z, face = best
    cost["lifts"] += 1
    return _finish(x, b, q @ z, _ROWS, cost, ideal_norm=norm, face=face)


def _scalar(x, b, hits, average, cost, info):
    """Intersect scalar intervals for every pair of original misses."""
    misses = np.flatnonzero(~hits).tolist()
    if len(misses) < 2:
        return None, dict(status="insufficient_misses")
    required = np.flatnonzero(hits).tolist() + list(range(3, 8))
    empty = info["empty_rows"]
    if any(i in empty for i in required) or sum(i not in empty for i in misses) < 2:
        return None, dict(status="empty_bounds")
    direction = x[:3].mean(axis=0) if average else x[misses[0]]
    peak = np.max(np.abs(direction))
    if not peak:
        return None, dict(status="zero_direction")
    unit = direction / peak
    unit /= np.linalg.norm(unit)
    cost["ray_rows"] += 8
    response = x @ unit
    if not np.isfinite(response).all():
        raise FloatingPointError
    intervals = []
    for i, v in enumerate(response):
        lo, hi = b[i]
        if i in empty or (v == 0 and not lo <= 0 <= hi):
            intervals.append((np.inf, -np.inf))
        elif v == 0:
            intervals.append((0., np.inf))
        elif v > 0:
            intervals.append((lo / v, hi / v))
        else:
            intervals.append((hi / v, lo / v))
    best = None
    for pair in combinations(misses, 2):
        cost["scalar_pairs"] += 1
        rows = sorted([*required, *pair])
        cost["scalar_constraint_rows"] += len(rows)
        low = max(0., max(intervals[i][0] for i in rows))
        high = min(intervals[i][1] for i in rows)
        if np.isfinite(low) and low <= high and (best is None or low < best[0]):
            best = float(low), rows
    if best is None:
        return None, dict(status="no_feasible_scale")
    strength, rows = best
    return _finish(x, b, strength * unit, rows, cost, scale=strength)


def solve(inputs, bounds, hits):
    """Return three float32 key proposals or None, with JSON-safe diagnostics.

    free minimizes Euclidean norm over all eight rows. The anchor ray uses
    the first missed row, the average ray the mean of all three targets.
    Ray scales multiply unit vectors. Both require at least two new hits,
    all old hits and all controls. The caller owns any weight norm budget.

    Empty intervals include lo > hi and singleton infinities. Input errors
    raise ValueError. Numerical failures are contained per variant. A proof of
    mathematical impossibility requires independent evidence.
    """
    x, b, h = _inputs(inputs, bounds, hits)
    cost = dict(qr=0, rank_svd=0, supports=0, faces=0, dependent_faces=0, lstsq=0,
                right_hand_sides=0, constraint_rows=0, feasible_faces=0, lifts=0,
                ray_rows=0, scalar_pairs=0, scalar_constraint_rows=0,
                verification_rows=0, casts=0, numerical_failures=0)
    info = dict(cost=cost, rank=None, empty_rows=_empty(b))
    variants = {}
    with np.errstate(divide="raise", invalid="raise", over="raise", under="ignore"):
        for name in ("free", "anchor", "average"):
            try:
                if name == "free":
                    result = _free(x, b, cost, info)
                else:
                    result = _scalar(x, b, h, name == "average", cost, info)
                variants[name], info[name] = result
            except (ArithmeticError, np.linalg.LinAlgError):
                variants[name] = None
                info[name] = dict(status="numerical_failure")
                cost["numerical_failures"] += 1
    return dict(variants=variants, info=info)
