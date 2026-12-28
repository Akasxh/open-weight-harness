"""Small, paired NumPy interventions. The caller supplies the downstream computation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np


def _real(value, name, min_dims=1):
    x = np.asarray(value)
    if (x.ndim < min_dims or not x.size or x.dtype.kind not in "iuf"
            or not np.isfinite(x).all()):
        raise ValueError(f"{name} must be a nonempty finite real array of rank >= {min_dims}")
    return x


def capture(named_states):
    """Snapshot aligned [case, ...] arrays without retaining the caller's storage."""
    if not isinstance(named_states, Mapping) or not named_states:
        raise ValueError("expected a nonempty mapping of named states")
    result = {}
    batch = None
    for name, value in named_states.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("expected a nonblank state name")
        state = _real(value, name)
        if batch is not None and len(state) != batch:
            raise ValueError("state batch sizes differ")
        batch = len(state)
        result[name] = state.copy()
        result[name].setflags(write=False)
    return MappingProxyType(result)


def _selection(state, axis, indices):
    if (not isinstance(axis, (int, np.integer)) or isinstance(axis, (bool, np.bool_))
            or not -state.ndim <= axis < state.ndim or axis % state.ndim == 0):
        raise ValueError("choose a non-batch axis")
    axis = int(axis) % state.ndim
    width = state.shape[axis]
    if indices is None:
        return axis, tuple(range(width))
    ids = tuple(indices)
    if (not ids or any(not isinstance(i, (int, np.integer)) or isinstance(i, (bool, np.bool_))
                       or not 0 <= i < width for i in ids) or len(set(ids)) != len(ids)):
        raise ValueError("choose distinct in-range component indices")
    return axis, tuple(map(int, ids))


def _scores(score, batch):
    batch.setflags(write=False)
    result = _real(score(batch), "scores")
    if result.shape != (len(batch),):
        raise ValueError("score must return one scalar per case")
    # A callback can return a view into its input or reuse one scratch buffer.
    with np.errstate(over="raise", invalid="raise"):
        return result.astype(np.float64, copy=True)


@dataclass(frozen=True)
class Scan:
    """Per-case scores and effects, with one column per selected component."""
    indices: tuple[int, ...]
    baseline: np.ndarray
    scores: np.ndarray
    effect: np.ndarray
    reference: np.ndarray | None
    recovery: np.ma.MaskedArray | None

    @property
    def calls(self):
        """Number of successful batched score evaluations, including baselines."""
        return len(self.indices) + 1 + int(self.reference is not None)


def _scan(state, score, axis, indices, donor=None, atol=0., rtol=0.):
    axis, ids = _selection(state, axis, indices)
    base = _scores(score, state.copy())
    reference = None if donor is None else _scores(score, donor.copy())
    scores = np.empty((len(state), len(ids)))
    for j, i in enumerate(ids):
        selection = (slice(None),) * axis + (i,)
        trial = state.copy()
        trial[selection] = 0 if donor is None else donor[selection]
        scores[:, j] = _scores(score, trial)
    recovery = None
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        effect = scores - base[:, None]
        if reference is not None:
            gap = reference - base
            valid = gap > atol + rtol * np.maximum(np.abs(reference), np.abs(base))
            values = np.divide(effect, gap[:, None], out=np.zeros_like(effect), where=valid[:, None])
            recovery = np.ma.array(values, mask=np.broadcast_to(~valid[:, None], values.shape))
    return Scan(ids, base, scores, effect, reference, recovery)


def patch_scan(clean, corrupt, score, *, axis=-1, indices=None, atol=1e-8, rtol=1e-6):
    """Insert one aligned slice at a time into corrupt states and rescore.

    Higher scores are better. Recovery is masked unless the clean advantage
    exceeds the absolute and relative tolerance. Raw effects are always kept.
    """
    clean = _real(clean, "clean", 2)
    corrupt = _real(corrupt, "corrupt", 2)
    if clean.shape != corrupt.shape:
        raise ValueError("clean and corrupt states need identical shapes and aligned rows")
    for value in (atol, rtol):
        if (not np.isscalar(value) or np.asarray(value).dtype.kind not in "iuf"
                or not np.isfinite(value) or value < 0):
            raise ValueError("tolerances must be finite and nonnegative")
    dtype = np.result_type(clean, corrupt)
    return _scan(corrupt.astype(dtype, copy=False), score, axis, indices,
                 clean.astype(dtype, copy=False), float(atol), float(rtol))


def ablation_scan(states, score, *, axis=-1, indices=None):
    """Zero one slice at a time. Negative effect means the score fell."""
    return _scan(_real(states, "states", 2), score, axis, indices)


def contributions(hidden, readout):
    """Terms of a linear score, excluding bias. Supply a vector or aligned per-case weights."""
    h, w = _real(hidden, "hidden", 2), _real(readout, "readout")
    if w.shape not in ((h.shape[-1],), h.shape):
        raise ValueError("readout must match the last dimension or the full hidden shape")
    with np.errstate(over="raise", invalid="raise"):
        return np.multiply(h, w, dtype=np.float64)


def sensitivity(states, score, *, axis=-1, indices=None, step=1e-4):
    """Central differences for a scalar shift of each selected slice in float64."""
    state = _real(states, "states", 2).astype(np.float64, copy=False)
    axis, ids = _selection(state, axis, indices)
    if (not np.isscalar(step) or np.asarray(step).dtype.kind not in "iuf"
            or not np.isfinite(step) or not 0 < step <= np.finfo(float).max / 2):
        raise ValueError("step and twice the step must be positive and finite")
    step = float(step)
    out = np.empty((len(state), len(ids)))
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for j, i in enumerate(ids):
            selection = (slice(None),) * axis + (i,)
            plus, minus = state.copy(), state.copy()
            plus[selection] += step
            minus[selection] -= step
            if np.any(plus[selection] == state[selection]) or np.any(minus[selection] == state[selection]):
                raise ValueError("step too small for these states")
            out[:, j] = (_scores(score, plus) - _scores(score, minus)) / (2 * step)
    return out


def linear_cka(x, y):
    """Centered linear kernel alignment of two [case, feature] matrices.

    Return None for a constant representation. Use the smaller workspace
    between sample Gram matrices and feature cross-products.
    """
    x, y = _real(x, "x", 2), _real(y, "y", 2)
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y):
        raise ValueError("expected two matrices of aligned cases")

    def center(a):
        a = a.astype(np.float64, copy=True)
        # Rescale before centering to avoid overflow at large finite magnitudes.
        a /= np.max(np.abs(a)) or 1.
        a -= a[0].copy()
        a -= a.mean(axis=0)
        return a / (np.max(np.abs(a)) or 1.)

    def square_norm(a):
        return np.einsum("ij,ij->", a, a)

    x, y = center(x), center(y)
    if not np.any(x) or not np.any(y):
        return None
    n, p = x.shape
    q = y.shape[1]
    if max(p, q) <= n:
        numerator = square_norm(x.T @ y)
        denominator = np.sqrt(square_norm(x.T @ x) * square_norm(y.T @ y))
    else:
        a, b = x @ x.T, y @ y.T
        numerator = np.einsum("ij,ij->", a, b)
        denominator = np.sqrt(square_norm(a) * square_norm(b))
    return float(np.clip(numerator / denominator, 0., 1.))


def swap_channels(weights, first, second):
    """Return a copy with two output columns exchanged. Repeat to undo."""
    w = _real(weights, "weights", 2)
    if w.ndim != 2:
        raise ValueError("expected a weight matrix")
    _, (i, j) = _selection(w, 1, (first, second))
    result = w.copy()
    result[:, [i, j]] = w[:, [j, i]]
    return result


def demo(run):
    """Test and reverse a planted swap. Return the replayable repair patch."""
    from .tensors import Weights, change, heatmap

    x = np.array([[2, 2, 0], [3, 3, 1], [1.5, 2, .5],
                  [0, 2, 0], [1, -1, 0], [0, 3, 1], [1, 1, 2]])
    labels = np.array([1, 1, 1, 0, 1, 0, 1])
    ids = ["T1", "T2", "T3", "P1", "P2", "P3", "P4"]
    targets = np.arange(len(x)) < 3
    manifest = {key: "target" if t else "protected" for key, t in zip(ids, targets)}
    columns = ["h0", "h1", "h2", "h3"]
    intact = np.array([[1., 0, 0, 0], [0, 1, -1, 0], [0, 0, 0, 1]])
    head = np.array([[0., 2], [1, 0], [0, 1], [.5, .5]])
    damaged = swap_channels(intact, 0, 3)
    weights = Weights({"input.weight": damaged, "readout.weight": head})

    def forward(first, readout):
        hidden = np.maximum(x @ first, 0.)
        return capture({"hidden": hidden, "logits": hidden @ readout})

    def margin(logits):
        return (logits[:, 1] - logits[:, 0]) * (2 * labels - 1)

    def score(hidden):
        return margin(hidden @ head)

    def plot(title, values):
        return heatmap(title, values, x=columns, y=ids)

    clean = forward(intact, head)
    corrupt = forward(weights["input.weight"], weights["readout.weight"])
    a, b = clean["hidden"], corrupt["hidden"]
    before = corrupt["logits"].argmax(1) == labels
    contrast = (2 * labels[:, None] - 1) * (head[:, 1] - head[:, 0])
    run.emit(
        "inspect", "A hidden swap preserves similarity but changes answers",
        "This hand-built ReLU network has three targets and four protected cases. "
        "Linear CKA ignores column permutations. The fixed readout cares about their order.",
        metrics={"Hidden CKA": linear_cka(a, b), "Clean correct": int((clean["logits"].argmax(1) == labels).sum()),
                 "Damaged correct": int(before.sum()), "Cases": len(x)},
        cost={"forwards": 2 * len(x)},
        plots=[plot("Hidden change after damage", b - a),
               plot("Contributions to the damaged label margin", contributions(b, contrast))],
        tags={"scope": "Scripted fixture", "score": "Label logit minus other logit"},
    )

    patched = patch_scan(a, b, score)
    winner = int(np.argmax(patched.effect[targets].mean(axis=0)))
    run.emit(
        "patch", "Insert clean activations one channel at a time",
        f"{columns[winner]} gives the largest mean target gain. Each trial starts from the "
        "damaged state. Recovery uses only rows with a positive, measurable clean advantage.",
        metrics={"Mean target gain": float(patched.effect[targets, winner].mean()),
                 "Target recovery %": float(100 * patched.recovery[targets, winner].mean()),
                 "Eligible targets": int(patched.recovery[targets, winner].count())},
        cost={"suffix_forwards": patched.calls * len(x)},
        plots=[plot("Patched minus damaged label margin", patched.effect)],
        tags={"selected": columns[winner]},
    )

    ablated = ablation_scan(a, score)
    slopes = sensitivity(b, score)
    run.emit(
        "ablate", f"Remove {columns[winner]} from the intact network",
        "Zeroing each clean channel tests dependence on its value. Local slopes use two "
        "small shifts per damaged channel. Both measurements depend on the chosen score.",
        metrics={"Mean target drop": float(-ablated.effect[targets, winner].mean())},
        cost={"suffix_forwards": (ablated.calls + 2 * len(columns)) * len(x)},
        plots=[plot("Ablated minus clean label margin", ablated.effect),
               plot("Local margin slope in the damaged network", slopes)],
    )

    matches = [j for j in range(len(columns)) if j != winner
               and np.array_equal(a[targets, winner], b[targets, j])
               and np.array_equal(a[targets, j], b[targets, winner])]
    if len(matches) != 1:
        raise ValueError("fixture did not identify exactly one candidate partner")
    partner, = matches
    repaired = swap_channels(damaged, winner, partner)
    patch = weights.propose({"input.weight": repaired})
    weights.apply(patch)
    run.emit(
        "edit", f"Exchange input columns {winner} and {partner}",
        "The two channel traces exchange places on every target. Apply that swap to a "
        "weight copy. All following predictions start from the original inputs.",
        changes=patch.changes(), plots=[heatmap("Input weight delta", repaired - damaged,
                                                x=columns, y=["x0", "x1", "x2"])],
        tags={"parent": patch.parent, "patch": patch.digest, "branch": "swap"},
    )

    check = forward(weights["input.weight"], weights["readout.weight"])
    after = check["logits"].argmax(1) == labels
    drift = margin(check["logits"]) - margin(corrupt["logits"])
    exact = (np.array_equal(weights["input.weight"], intact)
             and np.array_equal(weights["readout.weight"], head)
             and np.array_equal(check["logits"], clean["logits"]))
    pairs = [{"id": key, "group": manifest[key], "before": bool(old), "after": bool(new)}
             for key, old, new in zip(ids, before, after)]
    run.emit(
        "verify", "Replay every case without activation patches",
        "Compare predictions against fixed labels. Count protected margin shifts even "
        "when the predicted class stays the same. The intact weights are available here.",
        metrics={"Targets fixed": int((targets & ~before & after).sum()),
                 "Protected lost": int((~targets & before & ~after).sum()),
                 "Protected margins changed": int(np.count_nonzero(drift[~targets])),
                 "Exact reference match": int(exact)},
        cost={"forwards": len(x)}, pairs=pairs, expected=manifest,
        plots=[heatmap("Label margins before and after repair",
                       np.column_stack((margin(corrupt["logits"]), margin(check["logits"]))),
                       x=["Damaged", "Repaired"], y=ids)],
    )

    weights.revert(patch)
    rollback = change("input.weight", repaired, weights["input.weight"])
    undone = forward(weights["input.weight"], weights["readout.weight"])
    restored_ok = (weights.digest == weights.base_digest
                   and np.array_equal(undone["logits"], corrupt["logits"]))
    run.emit(
        "restore", "Undo the weight swap",
        "Check the starting weight digest and all seven damaged outputs after the inverse.",
        metrics={"Rollback verified": int(restored_ok)}, cost={"forwards": len(x)},
        changes=[rollback], tags={"parent": patch.result, "patch": patch.digest, "branch": "rollback"},
    )
    if not (restored_ok and exact and after.all()):
        raise ValueError("fixture repair or rollback check failed")
    run.emit(
        "decide", "Verified the planted swap and its inverse",
        "The readout depends on this channel in this circuit. The example assumes aligned "
        "clean activations and a swap fault. Other networks can distribute the same signal "
        "across many channels. No checkpoint was written.",
        tags={"evidence": "Software fixture", "state": "Damaged copy restored"},
    )
    return patch
