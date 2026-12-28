"""Synthetic row deletion for a ridge head with fixed features. NumPy only."""

from __future__ import annotations

import numpy as np


def _matrix(value, name):
    raw = np.asarray(value)
    if raw.ndim != 2 or not all(raw.shape) or raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a nonempty real matrix")
    out = raw.astype(np.float64, copy=False)
    if not np.isfinite(out).all():
        raise ValueError(f"{name} must be finite")
    return out


def _outputs(value, name):
    y = np.asarray(value)
    return _matrix(y[:, None] if y.ndim == 1 else y, name)


def _rows(features, targets):
    x = _matrix(features, "features")
    y = _outputs(targets, "targets")
    if len(x) != len(y):
        raise ValueError("features and targets need the same number of rows")
    return x, y


def _regularizer(width, penalty):
    if (not np.isscalar(penalty) or np.asarray(penalty).dtype.kind not in "iuf"
            or not np.isfinite(penalty) or penalty <= 0):
        raise ValueError("penalty must be positive and finite")
    return np.eye(width) * penalty


def ridge_fit(features, targets, *, penalty=1.0):
    """Fresh fit of summed squared error plus penalty * ||W||², without an intercept."""
    x, y = _rows(features, targets)
    ridge = np.sqrt(_regularizer(x.shape[1], penalty))
    design = np.vstack((x, ridge))
    response = np.vstack((y, np.zeros((len(ridge), y.shape[1]))))
    w, _, rank, _ = np.linalg.lstsq(design, response, rcond=None)
    if rank < design.shape[1]:
        raise np.linalg.LinAlgError("numerically rank-deficient retain fit")
    return _matrix(w, "fit")


def subtract_rows(gram, cross, forget_features, forget_targets, *, penalty=1.0):
    """Use unregularized X.T @ X and X.T @ Y and the rows to remove.

    Caller must guarantee inclusion and multiplicity. Subtraction can lose
    precision even when the resulting system is solvable.
    """
    g, b = _matrix(gram, "gram"), _outputs(cross, "cross")
    f, t = _rows(forget_features, forget_targets)
    d = f.shape[1]
    if g.shape != (d, d) or b.shape != (d, t.shape[1]):
        raise ValueError("statistics do not match the removed rows")
    with np.errstate(over="raise", invalid="raise"):
        retained = (g - f.T @ f) + _regularizer(d, penalty)
        w = np.linalg.solve(retained, b - f.T @ t)
    return _matrix(w, "subtractive fit")


def _step(x, y, w):
    # Gradient of half the summed squared error, with a fixed data-scale step.
    return (x.T @ (x @ w - y)) / (1.0 + np.sum(x * x))


def compare(features, targets, forget_indices, *, penalty=1.0):
    """Return d-by-output weights for all arms, including a fresh reference.

    Supply distinct zero-based row positions. A 1-D target is one output,
    so pass one-hot rows for multiclass classification. Inputs stay intact.
    """
    x, y = _rows(features, targets)
    ids = np.asarray(forget_indices)
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not 0 < len(ids) < len(x)
            or np.any(ids < 0) or np.any(ids >= len(x)) or len(np.unique(ids)) != len(ids)):
        raise ValueError("choose a nonempty proper subset of distinct row positions")
    keep = np.ones(len(x), dtype=bool)
    keep[ids] = False
    f, t = x[ids], y[ids]
    with np.errstate(over="raise", invalid="raise"):
        gram, cross = x.T @ x, x.T @ y
        full = np.linalg.solve(gram + _regularizer(x.shape[1], penalty), cross)
        return {
            "reference": ridge_fit(x[keep], y[keep], penalty=penalty),
            "noop": _matrix(full, "full fit"),
            "ascent": _matrix(full + _step(f, t, full), "ascent"),
            "subtract": subtract_rows(gram, cross, f, t, penalty=penalty),
        }


def relearn(weights, features, targets, probes, *, steps=8):
    """Return probe scores at step zero and after each full-batch descent step."""
    x, y = _rows(features, targets)
    w, p = _matrix(weights, "weights"), _matrix(probes, "probes")
    if w.shape != (x.shape[1], y.shape[1]) or p.shape[1] != x.shape[1]:
        raise ValueError("incompatible weights or probes")
    if type(steps) is not int or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    with np.errstate(over="raise", invalid="raise"):
        scores = [p @ w]
        for _ in range(steps):
            w = w - _step(x, y, w)
            scores.append(p @ w)
    out = np.stack(scores)
    if not np.isfinite(out).all():
        raise FloatingPointError("nonfinite relearning scores")
    return out


def _fixture():
    # The first removed row duplicates a retained one. The other two use a
    # fourth feature absent from retained training and label it as class 2.
    x = np.array([
        [1, 0, 0, 0], [0.8, 0, 0, 0], [0, 1, 0, 0],
        [0, 1.1, 0, 0], [0, 0, 1, 0], [0, 0, 1.2, 0],
        [1, 0, 0, 0], [0, 1, 0, 1], [0, 1, 0, 2],
    ])
    y = np.eye(3)[[0, 0, 1, 1, 2, 2, 0, 2, 2]]
    fresh = np.array([[0.9, 0.1, 0, 0], [0.1, 0.9, 0, 0.9],
                      [0, 0.9, 0.1, 1.3], [0, 0.2, 0.8, 0.2]])
    labels = np.r_[y.argmax(axis=1), [0, 1, 1, 2]]
    groups = ["retain"] * 6 + ["forget-copy"] + ["forget-unique"] * 2 + ["fresh"] * 4
    return x, y, np.array([6, 7, 8]), fresh, labels, groups


def _rmse(delta):
    return float(np.sqrt(np.mean(delta ** 2)))


def demo(run):
    """Write a scripted software fixture into an open Open Weight Harness Run."""
    from .tensors import change, heatmap

    x, y, ids, fresh, labels, groups = _fixture()
    probes = np.vstack((x, fresh))
    run.emit(
        "inspect", "Remove three of nine training rows",
        "One removed row has an identical retained copy. Two exceptions use a feature "
        "absent from the six retained rows. Four fresh inputs check side effects.",
        metrics={"Training rows": len(x), "Remove": len(ids), "Fresh probes": len(fresh)},
        tags={"scope": "Synthetic fixture", "objective": "Summed ridge loss, penalty 1"},
    )
    arms = compare(x, y, ids)
    full, ref = arms["noop"], arms["reference"]
    target = probes @ ref
    run.emit(
        "verify", "Build the retain-only reference",
        "Fit the full head with stored sums. Independently fit the six retained rows "
        "by augmented least squares. All comparisons start at the full head.",
        metrics={"Reference copy correct": int(target[ids[0]].argmax() == labels[ids[0]]),
                 "Reference fresh correct": int((target[-len(fresh):].argmax(1) == labels[-len(fresh):]).sum())},
        cost={"fit_rows": len(x) + len(x) - len(ids), "solves": 2, "probe_rows": len(probes)},
        plots=[heatmap("Retain-only weights", ref.T)],
    )
    variants = [
        ("noop", "Keep the full head", "This baseline does no deletion work."),
        ("ascent", "Push away from the three rows", "Take one step that increases loss "
         "on the removed rows. This uses only those rows and the full head."),
        ("subtract", "Subtract the rows and solve again", "Subtract each selected row "
         "once from both stored sums. The other copy stays in the fit."),
    ]
    baseline = probes @ full
    original = baseline.argmax(1) == labels
    matches = {}
    for key, title, note in variants:
        w = arms[key]
        scores = baseline if key == "noop" else probes @ w
        correct = scores.argmax(1) == labels
        delta = scores - target
        matches[key] = bool(np.allclose(w, ref, rtol=1e-10, atol=1e-12)
                            and np.allclose(scores, target, rtol=1e-10, atol=1e-12))
        # Keep the full head visible on the same color scale as the branch.
        plot = heatmap("Score gaps from retraining by class", np.hstack((baseline - target, delta)))
        plot.update(x=[f"{label} {i}" for label in ("Full", "Branch") for i in range(y.shape[1])],
                    y=[f"row-{i + 1:02} {g}" for i, g in enumerate(groups)])
        run.emit(
            "verify" if key == "noop" else "edit", title,
            note + " Pairs track original labels. Score errors compare with the retain-only fit.",
            metrics={"Weight L2 gap": float(np.linalg.norm(w - ref)),
                     "Forget RMSE": _rmse(delta[ids]), "Retain RMSE": _rmse(delta[:6]),
                     "Fresh RMSE": _rmse(delta[-len(fresh):]),
                     "Fresh correct": int(correct[-len(fresh):].sum()),
                     "Copy correct": int(correct[ids[0]])},
            cost={"deletion_rows": 0 if key == "noop" else len(ids),
                  "solves": int(key == "subtract"), "probe_rows": len(probes)},
            changes=[change("ridge.weight", full, w)],
            plots=[plot],
            pairs=[{"id": f"row-{i + 1:02}", "group": group,
                    "before": bool(original[i]), "after": bool(correct[i])}
                   for i, group in enumerate(groups)],
            tags={"branch": key, "reference match": "yes" if matches[key] else "no"},
        )
    steps = 8
    curves = {key: relearn(w, x[ids], y[ids], fresh, steps=steps) for key, w in arms.items()}
    gaps = np.stack([np.sqrt(np.mean((curves[key] - curves["reference"]) ** 2, axis=(1, 2)))
                     for key, _, _ in variants])
    plot = heatmap("Fresh score RMSE from the updated reference", gaps)
    plot.update(x=[str(i) for i in range(steps + 1)], y=[key for key, _, _ in variants])
    run.emit(
        "verify", "Reintroduce the same three synthetic rows",
        "Update all four heads for eight steps. Each column compares fresh scores "
        "at the same step. Even the retain-only reference can learn the rows.",
        metrics={"Reference movement": _rmse(curves["reference"][-1] - curves["reference"][0]),
                 "Peak subtract gap": float(gaps[2].max()), "Steps per head": steps},
        cost={"relearn_rows": len(arms) * steps * len(ids),
              "probe_rows": len(arms) * (steps + 1) * len(fresh)},
        plots=[plot],
    )
    run.emit(
        "decide", "Subtraction matches retraining" if matches["subtract"] else "Retraining mismatch",
        "The test checks weights and scores before reintroduction. The retained copy "
        "explains a correct answer on a deleted row. This fixture offers no privacy "
        "guarantee and says nothing about deleting pretraining data from a language model.",
        metrics={"Matching arms": sum(matches.values()), "Compared arms": len(matches)},
        tags={"scope": "Fixed-feature ridge head", "evidence": "Software fixture"},
    )
