"""Check aligned residual-readout outputs without a model or a checkpoint."""

from hashlib import sha256

import numpy as np


ARMS = ("parent", "early", "full", "removed", "refit", "restored", "reload", "cold")
ROLES = ("early", "late", "forget", "probe", "control")
_REFERENCES = {"removed": "refit", "restored": "parent", "reload": "removed", "cold": "parent"}


def _validate(logits, class_ids, labels, roles):
    if not isinstance(logits, dict) or tuple(logits) != ARMS:
        raise ValueError(f"expected ordered logit arrays for {ARMS}")
    for arm, x in logits.items():
        if (type(x) not in (np.ndarray, np.memmap) or x.dtype != np.float32 or x.ndim != 2
                or not 1 <= x.shape[0] <= 128 or not 2 <= x.shape[1] <= 200_000
                or x.shape != logits["parent"].shape):
            raise ValueError(f"{arm} needs matching [1–128, 2–200000] native float32 logits")
    n, v = logits["parent"].shape
    if (type(class_ids) is not list or not 2 <= len(class_ids) <= 8
            or not all(type(k) is int and 0 <= k < v for k in class_ids)
            or len(set(class_ids)) != len(class_ids)):
        raise ValueError("expected 2–8 distinct vocabulary indices")
    if type(labels) is not list or type(roles) is not list or len(labels) != n or len(roles) != n:
        raise ValueError("supply a label and role for every row")
    for y, role in zip(labels, roles, strict=True):
        if (type(role) is not str or role not in ROLES or type(y) is not int
                or not -1 <= y < len(class_ids) or (y == -1) != (role == "control")):
            raise ValueError("use class indices for graded rows and -1 only for controls")


def _rank(x, target):
    """Use the first maximum for drift. Strict correctness also needs the runner-up."""
    top = int(x.argmax())
    best = float(x[top])
    second = max(float(x[:top].max(initial=-np.inf)), float(x[top+1:].max(initial=-np.inf)))
    margin = None if target == -1 else float(x[target]) - (second if target == top else best)
    return top, best == second, margin


def _identity(x, reference, name):
    mismatch, error = [], 0.0
    for i, (a, b) in enumerate(zip(x, reference, strict=True)):
        if not np.array_equal(a.view(np.uint32), b.view(np.uint32)):
            mismatch.append(i)
            diff = np.subtract(a, b, dtype=np.float64)
            error = max(error, float(np.abs(diff, out=diff).max()))
    return dict(reference=name, equal=not mismatch, differing_rows=mismatch, max_error=error)


def _paired(before, after, positions):
    gains, losses = [], []
    kept = missed = 0
    for i in positions:
        if before[i] is None:
            continue
        if before[i] and after[i]:
            kept += 1
        elif after[i]:
            gains.append(i)
        elif before[i]:
            losses.append(i)
        else:
            missed += 1
    return dict(gains=gains, losses=losses, kept=kept, missed=missed, net=len(gains)-len(losses))


def summarize(logits, class_ids, labels, roles):
    """Compare eight aligned FP32 arrays in ARMS order using O(V) scratch space.

    Supply class_ids in label order. Labels are zero-based class indices, or -1
    for controls. Input row order is the assignment manifest. Keep it fixed.
    Strict wins require a positive margin against every other vocabulary entry
    (exact) or every other listed class (among). Both are None on controls.
    Ties indicate multiple maxima, whether or not the target shares that maximum.
    Greedy drift uses the lowest vocabulary index in a tie. All reported row
    positions are zero-based. Hashes cover row-major FP32 bytes, including signs
    of zeros. Verification concerns supplied outputs only. It cannot authenticate
    the producing states, training data removal, or fresh inference.
    """
    _validate(logits, class_ids, labels, roles)
    keys = ("exact", "among", "margin", "among_margin", "ties", "among_ties", "off_target")
    data = {key: {a: [] for a in ARMS} for key in keys}
    hashes, winners = {}, {a: [] for a in ARMS}
    for arm, x in logits.items():
        h = sha256()
        for i, y in enumerate(labels):
            row = np.ascontiguousarray(x[i])
            if not np.isfinite(row).all():
                raise ValueError(f"nonfinite logits in {arm} at row {i}")
            h.update(row)
            top, tied, margin = _rank(row, -1 if y == -1 else class_ids[y])
            _, tied_subset, subset = _rank(row[class_ids], y)
            winners[arm].append(top)
            outside = row.view(np.uint32) != logits["parent"][i].view(np.uint32)
            outside[class_ids] = False
            values = (None if y == -1 else margin > 0, None if y == -1 else subset > 0,
                      margin, subset, tied, tied_subset, int(outside.sum()))
            for k, value in zip(keys, values, strict=True):
                data[k][arm].append(value)
        hashes[arm] = h.hexdigest()

    def drift(before, after):
        return [a != b for a, b in zip(winners[before], winners[after], strict=True)]

    data["changed"] = {a: drift("parent", a) for a in ARMS}
    checks = {a: _identity(logits[a], logits[b], b) for a, b in _REFERENCES.items()}
    verified = all(c["equal"] for c in checks.values()) and not any(map(any, data["off_target"].values()))
    groups = {"all": list(range(len(roles)))}
    groups.update({r: [i for i, role in enumerate(roles) if role == r] for r in ROLES})
    counts = {a: {} for a in ARMS}
    for arm in ARMS:
        for role, ix in groups.items():
            counts[arm][role] = dict(
                n=len(ix), graded=sum(labels[i] != -1 for i in ix),
                **{k: sum(data[k][arm][i] is True for i in ix)
                   for k in ("exact", "among", "ties", "among_ties", "changed")},
                off_target=sum(data["off_target"][arm][i] for i in ix))

    transitions = {}
    for source in ("full", "early", "parent"):
        changed = drift(source, "refit")
        transitions[source + "_to_refit"] = {
            r: dict(n=len(ix), changed=[i for i in ix if changed[i]],
                    **{k: _paired(data[k][source], data[k]["refit"], ix) for k in ("exact", "among")})
            for r, ix in groups.items()
        }
    return dict(verified=verified, checks=checks, hashes=hashes,
                reference_max_error=checks["removed"]["max_error"],
                counts=counts, transitions=transitions, **data)
