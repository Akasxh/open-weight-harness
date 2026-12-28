"""Fit one fixed output ray to eight final-block MLP captures using NumPy.

The caller checks that the observation is from the *last* down projection,
the final RMSNorm and a bias-free linear unembedding. This helper neither
changes weights nor grants permission to save a branch.
"""
from __future__ import annotations

import math

import numpy as np


VARIANTS = ("target", "mean", "span", "sham")
_RCOND = 1e-10
_TOL = 1e-8
_BLOCK = 1 << 20  # at most 8 MiB per promoted matrix block
_FLOAT = (np.dtype(np.float32), np.dtype(np.float64))


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _vector(x, size, name):
    a = np.asarray(x)
    _need(a.shape == (size,) and a.dtype in _FLOAT and np.isfinite(a).all(),
          f"expected a finite floating {name} vector of length {size}")
    return a.astype(np.float64, copy=False)


def _table_shape(u):
    _need(isinstance(u, np.ndarray) and u.ndim == 2 and u.dtype in _FLOAT
          and u.shape[0] >= 2 and 1 <= u.shape[1] <= _BLOCK, "invalid unembedding")
    return u.shape


def project_ray(unembedding, gain, d):
    """Compute U @ (gain * d) in FP64 without promoting U as a whole."""
    vocab, width = _table_shape(unembedding)
    v = _vector(gain, width, "gain") * _vector(d, width, "direction")
    result = np.empty(vocab, np.float64)
    step = _BLOCK // width
    for start in range(0, vocab, step):
        block = np.asarray(unembedding[start:start+step], dtype=np.float64, order="C")
        _need(np.isfinite(block).all(), "nonfinite unembedding")
        result[start:start+step] = block @ v
    _need(np.isfinite(result).all(), "nonfinite projected ray")
    return result


def ray_bounds(logits, rms, projection, refs, gaps):
    """Return closed exposure intervals [N,2] from all other tokens per row.

    logits [N,V] are observed scores, rms [N] their original denominators,
    projection [V] the direction's unnormalized readout, refs [N] token IDs,
    and gaps [N] nonnegative floors in original logit units. The interval
    need not be positive. Empty intervals have lower > upper, including
    (+inf,-inf) if a zero slope cannot satisfy a required comparison.
    """
    _need(isinstance(logits, np.ndarray) and logits.ndim == 2 and logits.dtype in _FLOAT
          and len(logits) > 0 and logits.shape[1] >= 2, "invalid baseline logits")
    n, vocab = logits.shape
    norm = _vector(rms, n, "RMS")
    slope = _vector(projection, vocab, "projection")
    floors = _vector(gaps, n, "gaps")
    _need((norm > 0).all() and (floors >= 0).all(), "invalid RMS or margin floor")
    _need(isinstance(refs, (list, tuple, np.ndarray)) and np.shape(refs) == (n,) and
          all(isinstance(i, (int, np.integer)) and not isinstance(i, bool) and
              0 <= i < vocab for i in refs), "invalid reference IDs")
    bounds = np.empty((n, 2), np.float64)
    for i, ref in enumerate(refs):
        z = np.asarray(logits[i], dtype=np.float64)
        _need(np.isfinite(z).all(), "nonfinite baseline logits")
        right = (z - z[ref] + floors[i]) * norm[i]
        right[ref] = 0.  # no self-comparison, even for a positive guard
        rate = slope[ref] - slope
        if np.any((rate == 0.) & (right > 0.)):
            bounds[i] = np.inf, -np.inf
            continue
        cuts = np.divide(right, rate, out=np.zeros_like(rate), where=rate != 0.)
        _need(np.isfinite(cuts).all(), "nonfinite exposure cut")
        bounds[i, 0] = np.max(cuts, where=rate > 0., initial=-np.inf)
        bounds[i, 1] = np.min(cuts, where=rate < 0., initial=np.inf)
    return bounds


def _diagnostic(status):
    return dict(status=status, rank=None, singular_values=[], condition=None,
                row_norms=[], rhs=[], max_residual64=None, max_residual32=None,
                relative_residual64=None, relative_residual32=None,
                norm64=None, norm32=None, predicted_responses=None)


def _solve(a, y, info, counts):
    # Row scaling improves the rank test without changing exact solutions.
    norms = np.linalg.norm(a, axis=1)
    scale = np.where(norms > 0., norms, 1.)
    info.update(row_norms=norms.tolist(), rhs=y.tolist())
    counts["svd_calls"] += 1
    counts["svd_rows"] += len(a)
    counts["svd_elements"] += a.size
    try:
        left, singular, right = np.linalg.svd(a / scale[:, None], full_matrices=False)
    except np.linalg.LinAlgError:
        info["status"] = "svd_failure"
        return None, None
    rank = int(np.count_nonzero(singular > _RCOND * singular[0]))
    info.update(rank=rank, singular_values=singular.tolist(),
                condition=float(singular[0] / singular[rank-1]) if rank else None)
    basis = right[:rank]
    k = basis.T @ ((left[:, :rank].T @ (y / scale)) / singular[:rank])
    return k, basis


def _check_key(k, a, y, x, info, counts):
    """Test the FP64 solution, then report FP32 leakage without correcting it."""
    def check(vec, label):
        counts["equation_rows" + label] += len(a)
        error = np.abs(a @ vec - y)
        relative = float(np.max(error / np.maximum(1., np.abs(y))))
        info["max_residual" + label] = float(error.max())
        info["relative_residual" + label] = relative
        info["norm" + label] = float(np.linalg.norm(vec))
        return relative

    _need(np.isfinite(k).all(), "nonfinite FP64 solution")
    if check(k, "64") > _TOL:
        info["status"] = "incompatible"
        return None
    with np.errstate(over="ignore", under="ignore"):
        rounded = np.ascontiguousarray(k, dtype=np.float32)
    if not np.isfinite(rounded).all() or not np.any(rounded):
        info["status"] = "unrepresentable" if np.any(k) else "zero_key"
        return None
    promoted = rounded.astype(np.float64)
    check(promoted, "32")
    counts["response_rows32"] += len(x)
    info.update(status="ok", predicted_responses=(x @ promoted).tolist())
    return rounded


def _fit_keys(x, b, seed, fits, keys, counts):
    mean = x[3:].mean(axis=0, keepdims=True)
    exact, target_basis = {}, None
    for name, a in (("target", x[:3]), ("mean", np.vstack((x[:3], mean))), ("span", x)):
        rhs = np.zeros(len(a), dtype=np.float64)
        rhs[:3] = b
        info = fits[name]
        k, basis = _solve(a, rhs, info, counts)
        if k is None:
            continue
        keys[name] = _check_key(k, a, rhs, x, info, counts)
        if keys[name] is not None:
            exact[name] = k
            if name == "target":
                target_basis = basis

    info = fits["sham"]
    if "span" not in exact or target_basis is None:
        info["status"] = "missing_span" if "span" not in exact else "missing_target"
        return
    for field in ("rank", "singular_values", "condition", "row_norms", "rhs"):
        info[field] = fits["target"][field]
    if len(target_basis) == x.shape[1]:
        info["status"] = "no_null_space"
        return
    g = np.random.Generator(np.random.PCG64(seed)).standard_normal(x.shape[1])
    counts["gaussian_draws"] += len(g)
    null = g - target_basis.T @ (target_basis @ g)
    length = float(np.linalg.norm(null))
    info["projected_draw_norm"] = length
    if length <= _RCOND * np.linalg.norm(g):
        info["status"] = "degenerate_draw"
        return
    correction = float(np.linalg.norm(exact["span"] - exact["target"]))
    sham = exact["target"] + (null / length) * correction
    mismatch = abs(float(np.linalg.norm(sham)) - fits["span"]["norm64"])
    info.update(correction_norm=correction, span_norm_error=mismatch)
    if mismatch > _TOL * max(1., fits["span"]["norm64"]):
        info["status"] = "norm_mismatch"
        return
    keys["sham"] = _check_key(sham, x[:3], b, x, info, counts)


def compile_fit(observation, target: int, *, seed: int):
    """Produce the target, mean, span and matched random keys for a unit ray.

    Required float32 arrays are inputs [8,D], residuals [8,H], gain [H],
    unembedding [V,H] and actual logits [8,V]. Supply positive epsilon
    alongside them. Rows 0:3 are targets, 3:8 protected. All fits use the
    same nearest nonnegative requested exposures. An unavailable exposure
    is NaN in responses and null in info. Unbounded interval endpoints
    become null in info, with empty_bounds distinguishing empty intervals.

    The caller applies any size cap, materializes the FP32 weight additions,
    grades the results on the actual model and restores the original bytes.
    """
    fields = ("inputs", "residuals", "gain", "unembedding", "logits")
    _need(type(observation) is dict and set(fields + ("epsilon",)) <= observation.keys(),
          "incomplete capture")
    for name in fields:
        value = observation[name]
        _need(isinstance(value, np.ndarray) and value.dtype == np.float32,
              f"expected float32 {name}")
    u = observation["unembedding"]
    vocab, width = _table_shape(u)
    _need(type(target) is int and 0 <= target < vocab, "invalid target")
    _need(type(seed) is int and seed >= 0, "invalid PCG64 seed")
    epsilon = observation["epsilon"]
    _need(isinstance(epsilon, (float, int, np.floating)) and not isinstance(epsilon, bool)
          and 0 < epsilon < math.inf, "invalid epsilon")
    inputs, residuals, logits = (observation[k] for k in ("inputs", "residuals", "logits"))
    _need(inputs.ndim == 2 and inputs.shape[0] == 8 and inputs.shape[1] > 0 and
          residuals.shape == (8, width) and logits.shape == (8, vocab), "invalid capture geometry")
    _need(all(np.isfinite(a).all() for a in (inputs, residuals, logits, u[target])),
          "nonfinite capture")
    x = inputs.astype(np.float64)
    h = residuals.astype(np.float64)
    gain = _vector(observation["gain"], width, "gain")
    rms = np.sqrt(np.mean(h * h, axis=1) + float(epsilon))
    w = u[target] * gain
    norm = float(np.linalg.norm(w))
    d = (w / norm if norm else w).astype(np.float32)
    projection = project_ray(u, gain, d)

    winners = logits.argmax(axis=1).tolist()
    refs = [target] * 3 + winners[3:]
    gaps = [.5 if t != target else 0. for t in winners[:3]] + [0.] * 5
    bounds = ray_bounds(logits, rms, projection, refs, gaps)
    b = np.zeros(3, np.float64)
    for i in range(3):
        if winners[i] != target:
            lo, hi = bounds[i]
            b[i] = lo if 0 < lo <= hi and math.isfinite(lo) else np.nan

    chunk = _BLOCK // width
    counts = dict(projection_vectors=1, projection_blocks=(vocab + chunk - 1) // chunk,
                  projection_scalar_pairs=vocab * width, rms_rows=8, bound_rows=8,
                  bound_inequalities=8 * (vocab - 1), svd_calls=0, svd_rows=0, svd_elements=0,
                  equation_rows64=0, equation_rows32=0, response_rows32=0, gaussian_draws=0,
                  available_variants=0)
    keys = dict.fromkeys(VARIANTS)
    reason = ("zero_direction" if not norm else
              "unreachable" if not np.isfinite(b).all() else
              "zero_response" if not np.any(b) else None)
    fits = {name: _diagnostic(reason) for name in VARIANTS}
    if reason is None:
        _fit_keys(x, b, seed, fits, keys, counts)
        count = sum(v is not None for v in keys.values())
        counts["available_variants"] = count
        reason = "ok" if count == 4 else "partial" if count else "no_fit"

    def finite(values):
        return [float(v) if math.isfinite(v) else None for v in values]

    info = dict(status=reason, target=target, seed=seed, winners=winners, refs=refs,
                gaps=gaps, rms=rms.tolist(), bounds=[finite(row) for row in bounds],
                empty_bounds=(bounds[:, 0] > bounds[:, 1]).tolist(), responses=finite(b),
                operands=dict(vocab=vocab, width=width, input_width=x.shape[1],
                              epsilon=float(epsilon), target_direction_norm=norm,
                              stored_direction_norm=float(np.linalg.norm(d.astype(np.float64))),
                              svd_rcond=_RCOND, residual_tolerance=_TOL),
                fits=fits, counts=counts)
    return dict(d=d, projection=projection, rms=rms, bounds=bounds, responses=b,
                variants=keys, info=info)
