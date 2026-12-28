"""Six rank-one choices for one eight-row, pre-RMSNorm diagnostic.

The caller owns the model, assigns rows and verifies each physical decision. This
module sees only CPU arrays from the original forward. It never edits an array.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math

import numpy as np


_BLOCK_ELEMENTS = 1 << 20


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _matrix(x, shape, name):
    _need(isinstance(x, np.ndarray) and x.dtype == np.float32 and x.shape == shape,
          f"expected a float32 array of shape {shape} for {name}")
    _need(np.isfinite(x).all(), f"nonfinite {name}")
    return np.asarray(x, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class Prediction:
    """Margins use the new token on targets and the old winner on controls."""
    winners: tuple[int, ...]
    margins: tuple[float, ...]
    rivals: tuple[int, ...]
    ties: tuple[bool, ...]

    def summary(self):
        return dict(winners=list(self.winners), margins=list(self.margins),
                    rivals=list(self.rivals), ties=list(self.ties))


@dataclass(frozen=True, slots=True)
class Calibration:
    ray: str
    status: str
    rival: int
    requested_margin: float
    selected_margin: float | None
    cap: float
    exposure: float
    lower: float | None
    upper: float | None
    contrast_available: bool
    intervals_checked: int


@dataclass(frozen=True, slots=True)
class Candidate:
    """Add outer(d, k) to [output, input] weights. Properties return FP32 copies."""
    id: str
    anchor: int
    mode: str
    key_fallback: str | None
    response: tuple[float, ...]
    calibration: Calibration
    predicted: Prediction
    _d: bytes = field(repr=False)
    _k: bytes = field(repr=False)

    @property
    def d(self):
        return np.frombuffer(self._d, dtype=np.float32).copy()

    @property
    def k(self):
        return np.frombuffer(self._k, dtype=np.float32).copy()

    def summary(self):
        return dict(id=self.id, anchor=self.anchor, mode=self.mode, key_fallback=self.key_fallback,
                    response=list(self.response), calibration=asdict(self.calibration),
                    predicted=self.predicted.summary(),
                    d_norm=float(np.linalg.norm(self.d.astype(np.float64))),
                    k_norm=float(np.linalg.norm(self.k.astype(np.float64))))


@dataclass(frozen=True, slots=True)
class Menu:
    target: int
    baseline: Prediction
    candidates: tuple[Candidate, ...]
    _counts: tuple[tuple[str, int], ...] = field(repr=False)

    @property
    def counts(self):
        return dict(self._counts)

    def summary(self):
        return dict(target=self.target, baseline=self.baseline.summary(),
                    candidates=[c.summary() for c in self.candidates], counts=self.counts)


def _prediction(logits, target, protected=None):
    _need(np.isfinite(logits).all(), "nonfinite candidate scores")
    winners = tuple(logits.argmax(axis=1).tolist())
    refs = (target,) * 3 + (winners[3:] if protected is None else protected)
    rivals, margins, ties = [], [], []
    for z, top, ref in zip(logits, winners, refs, strict=True):
        # argmax returns the first occurrence, even on a tie.
        other = z.copy()
        other[top] = -np.inf
        runner = int(other.argmax())
        rival = runner if ref == top else top
        rivals.append(rival)
        margins.append(float(z[ref] - z[rival]))
        ties.append(bool(z[top] == z[runner]))
    return Prediction(winners, tuple(margins), tuple(rivals), tuple(ties))


def _project(u, vectors, block_rows, *, check):
    """Avoid promoting or making a contiguous copy of the whole vocabulary."""
    result = np.empty((len(vectors), len(u)), dtype=np.float64)
    for start in range(0, len(u), block_rows):
        stop = min(len(u), start + block_rows)
        block = u[start:stop]
        if check:
            _need(np.isfinite(block).all(), "nonfinite unembedding")
        result[:, start:stop] = (block.astype(np.float64) @ vectors.T).T
    _need(np.isfinite(result).all(), "nonfinite projection")
    return result


def _interval(z, slope, t, goal, cap):
    """Intersect all target-minus-competitor inequalities with [0, cap]."""
    requirement = (z - z[t]) + goal
    requirement[t] = 0.
    rate = slope[t] - slope
    if np.any((rate == 0) & (requirement > 0)):
        return None
    boundary = np.divide(requirement, rate, out=np.zeros_like(rate), where=rate != 0)
    low = float(np.max(boundary, initial=0., where=rate > 0))
    high = float(np.min(boundary, initial=cap, where=rate < 0))
    return (low, high) if low <= high and high > 0 else None


def _calibrate(z, target, rival, rays, slopes, contrast, rms):
    original = float(z[target] - z[rival])
    desired = 1. + max(0., original)
    nominal = 1. + max(0., -original)
    cap = 2. * nominal
    # Fixed priority. Intersect every available ray at both margins, independent
    # of success. The second margin allows a narrow but strictly positive win.
    options = [(level, ray, _interval(z, slopes[ray], target, level, cap))
               for level in (desired, .001) for ray in range(1 + int(contrast))]
    for level, ray, interval in options:
        if interval is not None:
            low, high = interval
            exposure = min(high, max(1., 1.5 * low))
            status = "calibrated" if level == desired else "small_margin"
            break
    else:
        level, low, high = None, None, None
        ray, exposure, status = 0, nominal, "uncalibrated"
    d = (rms * exposure * rays[ray]).astype(np.float32)
    _need(np.isfinite(d).all() and np.any(d), "unrepresentable displacement")
    info = Calibration(("target", "contrast")[ray], status, rival, desired, level,
                       cap, exposure, low, high, contrast, len(options))
    return d, info


def _key(anchor, mean, orthogonal):
    aa = float(anchor @ anchor)
    _need(aa > 0, "zero target anchor")
    value, reason = anchor, None
    if orthogonal:
        mm = float(mean @ mean)
        if mm == 0:
            reason = "zero_mean"
        else:
            perpendicular = anchor - mean * ((mean @ anchor) / mm)
            # Limit the norm of the normalized key to 20 times the raw key.
            if perpendicular @ perpendicular < aa / 400.:
                reason = "near_parallel"
            else:
                value = perpendicular
    k = (value / (value @ anchor)).astype(np.float32)
    _need(np.isfinite(k).all() and np.any(k), "unrepresentable key")
    return k, reason


def build_menu(inputs, residuals, gain, epsilon, unembedding, target, logits):
    """Build ordered T1R, T1O, T2R, T2O, T3R, T3O proposals from one capture.

    Supply finite float32 NumPy arrays. At each last valid position, inputs
    [8,D] enter the penultimate MLP down projection, residuals [8,H] enter
    the final RMSNorm, and logits [8,V] are the actual baseline scores. Supply
    its gain [H], positive epsilon, unembedding [V,H] and a target token ID.
    The first three rows are targets, the last five are preservation controls.
    Keep the borrowed arrays stable for this synchronous call.

    The score approximation holds the last block and RMS denominator fixed.
    It accounts for FP32 factors, not rounding the full physical weight update.
    Never authorize an export from these predictions alone.
    """
    _need(isinstance(unembedding, np.ndarray) and unembedding.ndim == 2 and
          unembedding.dtype == np.float32, "expected a float32 unembedding matrix")
    u = np.asarray(unembedding)
    vocab, width = u.shape
    _need(vocab >= 2 and width >= 1 and isinstance(inputs, np.ndarray) and
          inputs.ndim == 2 and inputs.shape[1] >= 1, "invalid dimensions")
    _need(isinstance(target, (int, np.integer)) and not isinstance(target, bool)
          and 0 <= target < vocab, "invalid target token")
    _need(isinstance(epsilon, (float, int, np.floating, np.integer)) and
          not isinstance(epsilon, bool) and 0 < epsilon < math.inf, "invalid RMS epsilon")
    target = int(target)
    x = _matrix(inputs, (8, inputs.shape[1]), "inputs")
    h = _matrix(residuals, (8, width), "residuals")
    gamma = _matrix(gain, (width,), "gain")
    z = _matrix(logits, (8, vocab), "logits")
    baseline = _prediction(z, target)
    block_rows = max(1, _BLOCK_ELEMENTS // width)
    blocks = (vocab + block_rows - 1) // block_rows

    with np.errstate(divide="raise", invalid="raise", over="raise"):
        rms = np.sqrt(np.mean(h * h, axis=1) + float(epsilon))
        _need(np.isfinite(rms).all() and np.all(rms > 0), "invalid RMS scale")
        center = x[3:].mean(axis=0)
        keys = [_key(x[i], center, orth) for i in range(3) for orth in (False, True)]

        # A unit exposure moves the target score by 1 on the first ray, or
        # its margin against the stated rival by 1 on the contrast ray.
        direction = gamma * u[target]
        squared = float(direction @ direction)
        _need(0 < squared < math.inf, "invalid effective target direction")
        rays = np.zeros((4, width), dtype=np.float64)
        rays[0] = direction / squared
        contrast = []
        for i, rival in enumerate(baseline.rivals[:3]):
            diff = direction - gamma * u[rival]
            norm2 = float(diff @ diff)
            # Prevent near-coincident tokens from producing a huge contrast.
            contrast.append(norm2 >= squared / 16.)
            if contrast[i]:
                rays[i + 1] = diff / norm2
        slopes = _project(u, rays * gamma, block_rows, check=True)
        shifts, calibrations = [], []
        for i, rival in enumerate(baseline.rivals[:3]):
            d, info = _calibrate(z[i], target, rival, (rays[0], rays[i+1]),
                                 (slopes[0], slopes[i+1]), contrast[i], float(rms[i]))
            shifts.append(d)
            calibrations.append(info)
        # Project the *rounded* displacements. Both keys for each anchor
        # share this calculation. No dense H by D update is materialized.
        del slopes
        projected = _project(u, np.stack(shifts) * gamma, block_rows, check=False)
        candidates = []
        for j, (k, fallback) in enumerate(keys):
            i, orth = divmod(j, 2)
            response = x @ k.astype(np.float64)
            scores = z + (response / rms)[:, None] * projected[i]
            prediction = _prediction(scores, target, baseline.winners[3:])
            candidates.append(Candidate(f"T{i+1}{'O' if orth else 'R'}", i,
                                        "orthogonal" if orth else "raw", fallback,
                                        tuple(response.tolist()), calibrations[i], prediction,
                                        shifts[i].tobytes(), k.tobytes()))
            del scores

    checks = sum(c.intervals_checked for c in calibrations)
    counts = dict(vocab=vocab, width=width, input_width=x.shape[1],
                  baseline_rows=8, candidates=len(candidates), calibration_anchors=3,
                  calibration_head_vectors=4, prediction_head_vectors=3,
                  projection_blocks=2*blocks, projection_dot_products=7*vocab,
                  projection_scalar_pairs=7*vocab*width, calibration_intervals=checks,
                  calibration_inequalities=checks*(vocab-1), response_dot_products=48,
                  prediction_rows=48, predicted_logit_offsets=48*vocab,
                  full_vocabulary_grades=56)
    return Menu(target, baseline, tuple(candidates), tuple(counts.items()))
