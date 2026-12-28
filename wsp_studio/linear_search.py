"""Small exact affine searches with a separate float64 acceptance check.

A support fixes the cells whose *deltas* are free. For each target subset
we ask for every member and every originally correct protected row to win.
One rational witness per nonempty region is rounded to replacement values.
Only agreed float64 predictions determine the result. Failure to find a
verified improvement does not rule out another floating-point witness.
"""

from fractions import Fraction
from itertools import combinations, product
import math

import numpy as np

from .host import _Task, _integer, _number, _score


def _task(obj):
    """Build an in-memory host task, bounded for exhaustive enumeration."""
    if (type(obj) is not dict or obj.keys() != {"version", "weight", "rows"}
            or not _integer(obj["version"], 1, 1)):
        raise ValueError("expected a version 1 task")
    w, rows = obj["weight"], obj["rows"]
    if (type(w) is not list or not 1 <= len(w) <= 4 or type(w[0]) is not list
            or not 2 <= len(w[0]) <= 3 or any(type(r) is not list or len(r) != len(w[0])
            or not all(map(_number, r)) for r in w)):
        raise ValueError("expected finite weights with 1–4 features and 2–3 classes")
    if type(rows) is not list or not 2 <= len(rows) <= 8:
        raise ValueError("expected 2–8 rows")
    groups, labels, features = {}, {}, []
    for r in rows:
        if type(r) is not dict or r.keys() != {"id", "group", "x", "y"}:
            raise ValueError("bad task row")
        i, g, x, y = r["id"], r["group"], r["x"], r["y"]
        if (type(i) is not str or not i.strip() or not i.isprintable() or len(i) > 96
                or i in groups or g not in ("target", "protected")
                or type(x) is not list or len(x) != len(w) or not all(map(_number, x))
                or not _integer(y, 0, len(w[0]) - 1)):
            raise ValueError("bad row ID, group, features or class")
        groups[i], labels[i] = g, y
        features.append(x)
    if len(set(groups.values())) != 2:
        raise ValueError("both target and protected rows are required")
    return _Task("", np.array(w, dtype="<f8"), np.array(features, dtype="<f8"), groups, labels)


def _point(bounds):
    """Intersect a*u >= rhs (strict means >), returning an interior point if possible."""
    lo = hi = None
    lo_open = hi_open = False
    for a, rhs, strict in bounds:
        if not a:
            if rhs > 0 or (rhs == 0 and strict):
                return None
            continue
        cut = rhs / a
        if a > 0:
            if lo is None or cut > lo:
                lo, lo_open = cut, strict
            elif cut == lo:
                lo_open |= strict
        else:
            if hi is None or cut < hi:
                hi, hi_open = cut, strict
            elif cut == hi:
                hi_open |= strict
    if lo is None:
        return Fraction(0) if hi is None else hi - 1
    if hi is None:
        return lo + 1
    if lo > hi or (lo == hi and (lo_open or hi_open)):
        return None
    return (lo + hi) / 2


def _solve(planes, cost):
    """Eliminate v in a*u + b*v >= rhs, then reconstruct it at a feasible u."""
    direct, lower, upper = [], [], []
    for a, b, rhs, strict in planes:
        if b:
            # Bounds on v have the form slope*u + intercept.
            (lower if b > 0 else upper).append((-a / b, rhs / b, strict))
        else:
            direct.append((a, rhs, strict))
    cost["projected_constraints"] += len(lower) * len(upper)
    for (m, q, s), (k, p, t) in product(lower, upper):
        direct.append((k - m, q - p, s or t))
    u = _point(direct)
    if u is None:
        return None
    v = _point((b, rhs - a * u, strict) for a, b, rhs, strict in planes if b)
    return None if v is None else (u, v)


def _constraints(task, weights):
    """Build each exact row once, with a final zero for absent support cells."""
    classes = range(len(weights[0]))
    result = {}
    for (key, gold), features in zip(task.labels.items(), task.x.tolist(), strict=True):
        x = list(map(Fraction, features))
        scores = [sum(v * w[j] for v, w in zip(x, weights, strict=True)) for j in classes]
        result[key] = []
        for other in classes:
            if other != gold:
                coeff = [v * ((j == gold) - (j == other)) for v in x for j in classes]
                # A tie is a win only against a higher-index class.
                result[key].append((coeff + [Fraction(0)], scores[other] - scores[gold],
                                    other < gold))
    return result


def _verify(task, weight, cost):
    """Charge both graders. A missing, nonfinite or disputed grade cannot win."""
    n = len(task.labels)
    cost["numpy_rows"] += n
    cost["physical_rows"] += n
    try:
        predictions = _score(task, weight).predictions
        independent = {}
        columns = list(zip(*weight.tolist(), strict=True))
        for (key, gold), x in zip(task.labels.items(), task.x.tolist(), strict=True):
            cost["fsum_rows"] += 1
            cost["physical_rows"] += 1
            scores = [math.fsum(a * b for a, b in zip(x, col, strict=True)) for col in columns]
            margin = scores[gold] - max(v for j, v in enumerate(scores) if j != gold)
            if not all(map(math.isfinite, scores)) or not math.isfinite(margin):
                raise FloatingPointError("nonfinite independent score or margin")
            independent[key] = scores.index(max(scores))
    except (ArithmeticError, ValueError):
        cost["numeric_failures"] += 1
        return None
    if predictions != independent:
        cost["disagreements"] += 1
        return None
    cost["verified_rows"] += n
    return predictions


def _edits(support, witness, weights, classes):
    edits = []
    for cell, delta in zip(support, witness):
        i, j = divmod(cell, classes)
        value = float(weights[i][j] + delta)
        if value != weights[i][j]:
            if not math.isfinite(value - float(weights[i][j])):
                raise FloatingPointError("nonfinite weight change")
            edits.append((i, j, value))
    return tuple(edits)


def search(task, *, cells=2):
    """Propose at most two replacements, or abstain with the verified parent.

    Supports and target subsets run by cardinality then lexicographic order.
    A tie in target hits prefers fewer replacements, then the first witness.
    Invalid task schemas raise ValueError. An ungraded parent has status
    invalid_parent, empty predictions and zero placeholders for both counts.

    constraint_rows counts required row incidences, including empty regions.
    logical_rows charges a full panel for the parent and every feasible system,
    even on a cache hit or conversion failure. physical_rows counts started
    NumPy and fsum rows separately. verified_rows counts rows once per distinct
    head with two complete, agreeing grades. All counters include the parent
    where applicable. These are search costs, excluding any later host session.
    """
    if not _integer(cells, 0, 2):
        raise ValueError("cells must be 0, 1 or 2")
    task = _task(task)
    d, c = task.weight.shape
    n = len(task.groups)
    cost = dict(supports=0, subsets=0, systems=0, constraint_rows=0, constraints=0,
                projected_constraints=0, feasible_systems=0, logical_rows=n, cache_hits=0,
                numpy_rows=0, fsum_rows=0, physical_rows=0, verified_rows=0,
                numeric_failures=0, disagreements=0, rounding_failures=0)
    parent = _verify(task, task.weight, cost)
    if parent is None:
        return dict(status="invalid_parent", edits=[], predictions={}, target=0,
                    protected=0, cost=cost)
    targets = sorted(i for i, g in task.groups.items() if g == "target")
    protected = sorted(i for i, g in task.groups.items() if g == "protected")

    def correct(ids, predictions):
        return sum(predictions[i] == task.labels[i] for i in ids)

    keep = tuple(i for i in protected if parent[i] == task.labels[i])
    required = [keep + subset for k in range(len(targets) + 1)
                for subset in combinations(targets, k)]
    cost["subsets"] = len(required)
    weights = [list(map(Fraction, row)) for row in task.weight.tolist()]
    constraints = _constraints(task, weights)
    cache = {(): parent}
    best_edits, best, hits = (), parent, correct(targets, parent)
    for size in range(cells + 1):
        for support in combinations(range(d * c), size):
            cost["supports"] += 1
            a, b = support + (-1,) * (2 - size)
            for ids in required:
                planes = [(coeff[a], coeff[b], rhs, strict) for i in ids
                          for coeff, rhs, strict in constraints[i]]
                cost["systems"] += 1
                cost["constraint_rows"] += len(ids)
                cost["constraints"] += len(planes)
                witness = _solve(planes, cost)
                if witness is None:
                    continue
                cost["feasible_systems"] += 1
                cost["logical_rows"] += n
                try:
                    edits = _edits(support, witness, weights, c)
                except ArithmeticError:
                    cost["numeric_failures"] += 1
                    continue
                if edits in cache:
                    cost["cache_hits"] += 1
                else:
                    candidate = task.weight.copy()
                    for i, j, value in edits:
                        candidate[i, j] = value
                    cache[edits] = _verify(task, candidate, cost)
                predictions = cache[edits]
                if predictions is None:
                    continue
                if correct(ids, predictions) != len(ids):
                    cost["rounding_failures"] += 1
                    continue
                count = correct(targets, predictions)
                if count > hits or (count == hits and len(edits) < len(best_edits)):
                    best_edits, best, hits = edits, predictions, count
    return dict(status="proposed" if best_edits else "abstained",
                edits=list(map(list, best_edits)), predictions=best, target=hits,
                protected=correct(protected, best), cost=cost)
