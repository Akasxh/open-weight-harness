"""Strict top-class feasibility on one exact affine path through supplied logits."""

from fractions import Fraction
from math import isfinite

from .record import tally


def _number(x, *, scale=False):
    if (type(x) is int and x.bit_length() <= 53) or (type(x) is float and isfinite(x)):
        return Fraction(x)
    # Allow all suggested scales to round-trip, even between adjacent binary64 values.
    if scale and type(x) is Fraction and max(x.numerator.bit_length(), x.denominator.bit_length()) <= 6400:
        return x
    raise ValueError("expected a finite float, safe integer or (for alpha only) bounded Fraction")


def _label(x):
    return type(x) is str and 0 < len(x) <= 96 and x.isprintable() and bool(x.strip())


def _solve(constraints):
    """Intersect open half-lines. Keep one deterministic witness for each extreme."""
    low = high = blocked = None
    for key, rival, margin, slope in constraints:
        witness = dict(id=key, competitor=rival)
        if not slope:
            if margin <= 0 and blocked is None:
                blocked = dict(**witness, outcome="tie" if margin == 0 else "loss")
            continue
        point = -margin / slope
        if slope > 0 and (low is None or point > low[0]):
            low = point, witness
        if slope < 0 and (high is None or point < high[0]):
            high = point, witness

    def bound(side):
        return None if side is None else dict(**side[1], at=str(side[0]))

    choice = None
    if blocked is None and (low is None or high is None or low[0] < high[0]):
        if (low is None or low[0] < 0) and (high is None or high[0] > 0):
            choice = Fraction(0)
        elif low is None:
            choice = high[0] - 1
        elif high is None:
            choice = low[0] + 1
        else:
            choice = (low[0] + high[0]) / 2
    return dict(feasible=choice is not None, lower=bound(low), upper=bound(high), blocked=blocked,
                suggestion=None if choice is None else str(choice))


def _at(constraints, alpha):
    margin, rival = min((m + alpha * s, j) for _, j, m, s in constraints)
    return dict(outcome="win" if margin > 0 else "tie" if margin == 0 else "loss", competitor=rival)


def analyze(rows, *, expected, required=None, alpha=1):
    """Find strict-win intervals and score all supplied rows at zero and alpha.

    Each row has id, group, base and delta. Freeze expected[id] = {group, gold}
    before collecting rows. By default every ID must win jointly. Optional rows
    remain in pairs and counts. Numeric inputs represent their exact stored values.
    Endpoints and suggestions are rational strings, accepted via Fraction(text).
    """
    alpha = _number(alpha, scale=True)
    if (type(rows) not in (list, tuple) or type(expected) is not dict
            or not 1 <= len(rows) == len(expected) <= 256):
        raise ValueError("expected 1–256 rows aligned to a nonempty manifest")
    indexed = {}
    for row in rows:
        if (type(row) is not dict or row.keys() != {"id", "group", "base", "delta"}
                or not _label(row["id"]) or not _label(row["group"]) or row["id"] in indexed):
            raise ValueError("expected distinct labelled rows with base and delta")
        indexed[row["id"]] = row
    for key, spec in expected.items():
        if (not _label(key) or type(spec) is not dict or spec.keys() != {"group", "gold"}
                or not _label(spec["group"]) or key not in indexed or indexed[key]["group"] != spec["group"]):
            raise ValueError("row IDs or groups differ from manifest")
    if required is None:
        required = list(expected)
    if (type(required) not in (list, tuple) or not 1 <= len(required) <= len(expected)
            or any(not _label(k) or k not in expected for k in required) or len(set(required)) != len(required)):
        raise ValueError("required must contain distinct known IDs")
    required = sorted(required)

    width = None
    intervals, pairs, joint = {}, [], []
    for key in sorted(indexed):
        row = indexed[key]
        base, delta, gold = row["base"], row["delta"], expected[key]["gold"]
        if (type(base) not in (list, tuple) or type(delta) not in (list, tuple)
                or not 2 <= len(base) == len(delta) <= 256 or width not in (None, len(base))
                or type(gold) is not int or gold not in range(len(base))):
            raise ValueError("expected one common width of 2–256 classes and valid zero-based gold indices")
        width = len(base)
        b, d = list(map(_number, base)), list(map(_number, delta))
        constraints = [(key, j, b[gold] - b[j], d[gold] - d[j]) for j in range(width) if j != gold]
        before, after = _at(constraints, 0), _at(constraints, alpha)
        intervals[key] = dict(**_solve(constraints), before=before, after=after)
        if key in required:
            joint.extend(constraints)
        pairs.append(dict(id=key, group=row["group"], before=before["outcome"] == "win",
                          after=after["outcome"] == "win"))
    counts = tally(pairs, expected={k: v["group"] for k, v in expected.items()})
    return dict(alpha=str(alpha), required=required, intervals=intervals, joint=_solve(joint),
                pairs=pairs, counts=counts)
