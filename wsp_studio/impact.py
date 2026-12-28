"""Compare strict multiclass correctness on exactly the same, ID-aligned rows.

A tied argmax is a miss, even when the deterministic greedy winner is correct.
Inputs are already computed scores. No probabilities, model execution or refits.
"""

from __future__ import annotations

import numpy as np


def _matrix(values):
    raw = np.asarray(values)
    if (raw.ndim != 2 or not len(raw) or raw.shape[1] < 2 or
            raw.dtype.kind not in "fiu" or raw.dtype.itemsize > 8):
        raise ValueError("expected real rows by classes, with at least two classes")
    if raw.dtype.kind in "iu" and (raw.max() > 2**53 or raw.min() < -(2**53)):
        raise ValueError("integer score outside the exact FP64 range")
    scores = raw.astype(np.float64, copy=False)
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")
    return scores


def facts(scores, labels):
    """Return deterministic winners, true-class gaps, strict hits and top ties."""
    values = _matrix(scores)
    y = np.asarray(labels)
    if y.shape != (len(values),) or y.dtype.kind not in "iu" or y.min() < 0 or y.max() >= values.shape[1]:
        raise ValueError("expected one integer label per row in the score column range")
    y = y.astype(np.intp, copy=False)
    index = np.arange(len(values))
    winners = values.argmax(axis=1)
    tied = (values == values[index, winners, None]).sum(axis=1) > 1
    others = values.copy()
    others[index, y] = -np.inf
    with np.errstate(over="raise", invalid="raise"):
        try:
            margins = values[index, y] - others.max(axis=1)
        except FloatingPointError as exc:
            raise ValueError("true class margin is not representable") from exc
    return dict(winners=winners.tolist(), margins=margins.tolist(),
                hits=(margins > 0).tolist(), ties=tied.tolist())


def compare(before, after, labels, ids, *, after_ids):
    """Align scores by ID. labels follows ids. Require an exact bijection of case IDs.

    Return every loss and gain, ties, persistent errors that change their predicted
    class and hidden harm. IDs can be plain integers or nonempty strings.
    """
    a, b = _matrix(before), _matrix(after)
    def native(keys):
        return [k.item() if isinstance(k, (np.integer, np.str_)) else k for k in keys]

    first, second = native(ids), native(after_ids)
    for row_ids in (first, second):
        if (len(row_ids) != len(a) or
                any(type(k) is not int and not (type(k) is str and k.strip()) for k in row_ids)
                or len(set(row_ids)) != len(row_ids)):
            raise ValueError("include exactly one distinct ID per row")
    if set(first) != set(second) or a.shape != b.shape:
        raise ValueError("different populations or class counts")
    index = {k: i for i, k in enumerate(second)}
    prior = facts(a, labels)
    post = facts(b[[index[k] for k in first]], labels)
    losses, gains, changed, wrong = [], [], [], []
    for i, key in enumerate(first):
        was, now = prior["hits"][i], post["hits"][i]
        if was != now:
            (gains if now else losses).append(key)
        if prior["winners"][i] != post["winners"][i]:
            changed.append(key)
            if not was and not now:
                wrong.append(key)
    return dict(ids=first, before=prior, after=post,
                before_correct=sum(prior["hits"]), after_correct=sum(post["hits"]),
                losses=losses, gains=gains, changed=changed, wrong_to_wrong=wrong,
                hidden=bool(losses and len(gains) >= len(losses)))
