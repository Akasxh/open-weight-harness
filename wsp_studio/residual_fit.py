"""Small, fixed-coordinate next-token edits and an independent removal check.

The caller supplies aligned final hidden vectors, selected logits, full-vocabulary
maxima and the corresponding untouched output rows. No model code runs here.
"""

from __future__ import annotations

import math
from time import perf_counter

import numpy as np


_ROLES = ("early", "late", "forget", "probe", "control")
_ATOL, _RTOL, _MAX_CONDITION = 1e-8, 1e-9, 1e8


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _positive(value):
    _require(type(value) in (float, int) and 0 < value < math.inf,
             "penalty and gap must be positive finite scalars")
    try:
        return float(value)
    except OverflowError as exc:
        raise ValueError("scalar exceeds float64") from exc


def _validate(hidden, base, peak, labels, roles, parent, width):
    arrays = (hidden, base, peak, parent)
    _require(all(type(a) is np.ndarray and a.dtype == np.float32 for a in arrays),
             "expected float32 hidden, base, peak and parent arrays")
    _require(hidden.ndim == base.ndim == 2, "expected hidden and base matrices")
    n, d = hidden.shape
    c = base.shape[1]
    _require(5 <= n <= 128 and 1 <= c <= 128 and type(width) is int
             and 1 <= width <= min(128, d) and d <= 16384, "unsupported dimensions or edit width")
    _require(base.shape == (n, c) and peak.shape == (n,) and parent.shape == (c, d)
             and all(np.isfinite(a).all() for a in arrays), "unaligned or nonfinite arrays")
    _require(np.all(peak >= base.max(axis=1)), "full peak below a selected logit")
    _require(type(roles) in (list, tuple) and len(roles) == n
             and all(type(r) is str for r in roles) and set(roles) == set(_ROLES),
             "provide all five row roles, one per example")
    _require(type(labels) is np.ndarray and labels.shape == (n,) and labels.dtype.kind == "i",
             "labels must be a signed integer vector")
    _require(all(y == -1 if r == "control" else 0 <= y < c
                 for r, y in zip(roles, labels, strict=True)),
             "use a class index per labeled row and -1 only on controls")


def _spectrum(low, high):
    _require(0 < low <= high < math.inf and low >= high / _MAX_CONDITION,
             "regularized system is singular or ill conditioned")
    return dict(condition=float(high / low), min_eigenvalue=float(low), max_eigenvalue=float(high))


def _normal(gram, cross, penalty):
    system = gram + penalty * np.eye(len(gram))
    eigen = np.linalg.eigvalsh(system)
    info = _spectrum(eigen[0], eigen[-1])
    return np.linalg.solve(system, cross), info


def _reference(hidden, base, peak, labels, ids, columns, penalty, gap):
    """Recreate the retained targets and features without the original fit's statistics."""
    k = len(columns)
    design = np.zeros((len(ids) + k, k))
    target = np.zeros((len(design), base.shape[1]))
    for i, row in enumerate(ids):
        design[i] = hidden[row, columns].astype(float) / math.sqrt(k)
        y = labels[row]
        target[i, y] = gap + (float(peak[row]) - float(base[row, y]))
    np.fill_diagonal(design[len(ids):], math.sqrt(penalty))
    coef, _, rank, singular = np.linalg.lstsq(design, target, rcond=None)
    _require(rank == k, "rank-deficient augmented refit")
    return coef, _spectrum(singular[-1] ** 2, singular[0] ** 2)


def _compare(actual, reference):
    diff = np.abs(actual - reference)
    return bool(np.all(diff <= _ATOL + _RTOL * np.abs(reference))), float(diff.max())


def fit(hidden, base, peak, labels, roles, parent, *, width=128, penalty=.001, gap=5.):
    """Return selected columns, four absolute FP32 weight arrays and a JSON report.

    hidden [N,D], base [N,C], peak [N] and parent [C,D] must be finite FP32.
    base and parent use the same ordered C vocabulary rows. peak is the maximum
    over the *whole* original vocabulary. labels [N] index those C choices, with
    -1 on controls. All five roles must be present. Early and late rows remain.
    Forget rows enter only the full fit. Probe and control rows are score-only.

    Every values[arm] is [C,width] in the original row order. Install it on
    columns of the untouched output rows in an isolated output-only branch.
    A false report["numeric_ok"] withholds the result even if the floating
    errors are tiny. Passing still requires separate model and replay checks.
    """
    start = perf_counter()
    _validate(hidden, base, peak, labels, roles, parent, width)
    penalty, gap = _positive(penalty), _positive(gap)
    n, d = hidden.shape
    columns = (2 * np.arange(width, dtype=np.int64) + 1) * d // (2 * width)
    scale = math.sqrt(width)
    roles = np.asarray(roles)
    early = np.flatnonzero(roles == "early")
    forget = np.flatnonzero(roles == "forget")
    train = np.flatnonzero(np.isin(roles, ("early", "late", "forget")))
    keep = np.flatnonzero(np.isin(roles, ("early", "late")))
    coef, systems, seconds = {}, {}, {}
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            x = hidden[:, columns].astype(float) / scale
            y = np.zeros(base.shape)
            targets = labels[train]
            y[train, targets] = gap + (peak[train].astype(float) - base[train, targets])
            tick = perf_counter()
            seconds["prepare"] = tick - start

            a = x[early]
            coef["early"], systems["early"] = _normal(a.T @ a, a.T @ y[early], penalty)
            seconds["early"] = perf_counter() - tick

            tick = perf_counter()
            a = x[train]
            gram, cross = a.T @ a, a.T @ y[train]
            coef["full"], systems["full"] = _normal(gram, cross, penalty)
            seconds["full"] = perf_counter() - tick

            tick = perf_counter()
            a = x[forget]
            coef["removed"], systems["removed"] = _normal(
                gram - a.T @ a, cross - a.T @ y[forget], penalty)
            seconds["removed"] = perf_counter() - tick

            tick = perf_counter()
            coef["refit"], systems["refit"] = _reference(
                hidden, base, peak, labels, keep, columns, penalty, gap)
            seconds["refit"] = perf_counter() - tick

            tick = perf_counter()
            values, scores = {}, {}
            original = parent[:, columns].astype(float)
            for arm, ids in (("early", early), ("full", train), ("removed", keep), ("refit", keep)):
                b = coef[arm]
                scores[arm] = base + x @ b
                values[arm] = np.ascontiguousarray(original + b.T / scale, dtype=np.float32)
                _require(all(np.isfinite(v).all() for v in (b, scores[arm], values[arm])),
                         "nonfinite fit or saved weights")
                systems[arm].update(rows=len(ids), rank=int(np.linalg.matrix_rank(x[ids])),
                                    regularized_rank=width, delta_norm=float(np.linalg.norm(b) / scale))

            close_b, error_b = _compare(coef["removed"], coef["refit"])
            close_s, error_s = _compare(scores["removed"], scores["refit"])
            native, fresh = values["removed"], values["refit"]
            mismatches = int(np.count_nonzero(native.view(np.uint32) != fresh.view(np.uint32)))
            native_gap = float(np.abs(native.astype(float) - fresh).max())
            seconds["diagnostics"] = perf_counter() - tick
    except (FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
        raise ValueError("residual fit failed or exceeded numerical range") from exc

    counts = {role: int(np.count_nonzero(roles == role)) for role in _ROLES}
    cost = dict(normal_solves=3, augmented_solves=1, early_rows=len(early), full_rows=len(train),
                subtracted_rows=len(forget), refit_rows=len(keep), analytic_score_rows=4 * n,
                checked_scores=base.size, checked_weights=native.size)
    seconds["total"] = perf_counter() - start
    report = dict(numeric_ok=close_b and close_s and mismatches == 0,
                  coefficients_close=close_b, coefficient_max_abs=error_b,
                  scores_close=close_s, score_max_abs=error_s,
                  native_equal=mismatches == 0, native_mismatches=mismatches,
                  native_max_abs=native_gap, width=width, penalty=penalty, gap=gap,
                  roles=counts, atol=_ATOL, rtol=_RTOL, max_condition=_MAX_CONDITION,
                  systems=systems, seconds=seconds, cost=cost)
    return dict(columns=columns, values=values, report=report)
