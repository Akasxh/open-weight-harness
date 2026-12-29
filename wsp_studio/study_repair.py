"""Choose one reversible classifier edit, then check transfer and locality."""

from copy import deepcopy
import math
import re

import numpy as np
from safetensors.numpy import load, save

from . import linear_search
from .record import tally
from .study import InvalidAction
from .tensors import Weights


_SITE = "readout.weight"
_VISIBLE = ("target", "protected")
_GOALS = ("target", "variant")
_CONTROLS = ("protected", "near", "unrelated")
_LIMIT = 10_000


def sample():
    """Two visible wins can disagree on a nearby contrast."""
    rows = [dict(id=i, group=g, x=x, y=y) for i, g, x, y in (
        ("request", "target", [1, 0, 0], 1),
        ("keep", "protected", [0, 0, 1], 2),
        ("transfer", "variant", [1, -0.125, 0.125], 1),
        ("contrast", "near", [2, -1, 0], 0),
        ("control", "unrelated", [-1, 0, 1], 2),
    )]
    return dict(weight=[[1, 0, 0], [0, 1, 0], [0, 0, 1]], rows=rows, feedback="pairs")


def _fields(obj, keys):
    if type(obj) is not dict or obj.keys() != set(keys.split()):
        raise ValueError("expected fields " + keys)


def _number(v):
    return type(v) in (int, float) and (v == 0 or 1e-9 <= abs(v) <= _LIMIT)


def _vector(x, n):
    return type(x) is list and len(x) == n and all(map(_number, x))


def _index(i, n):
    return type(i) is int and 0 <= i < n


def _same_ray(x, y):
    """Positive scaling preserves class order for every bias-free readout."""
    pivot = max(range(len(x)), key=lambda j: abs(x[j]))
    if x[pivot] * y[pivot] <= 0:
        return False
    # Input bounds keep nonzero products in [1e-18, 1e8] in magnitude.
    # Allow float rounding in scaled coordinates without blurring exact zeros.
    return all(math.isclose(a * y[pivot], b * x[pivot], rel_tol=8 * math.ulp(1.0))
               for a, b in zip(x, y, strict=True))


def validate(spec):
    _fields(spec, "weight rows feedback")
    w, rows = spec["weight"], spec["rows"]
    if type(spec["feedback"]) is not str or spec["feedback"] not in ("pairs", "totals"):
        raise ValueError("feedback must be pairs or totals")
    if (type(w) is not list or not 1 <= len(w) <= 4 or type(w[0]) is not list
            or not 2 <= len(w[0]) <= 3 or not all(_vector(row, len(w[0])) for row in w)):
        raise ValueError("expected 1–4 features by 2–3 classes with bounded weights")
    if type(rows) is not list or not 5 <= len(rows) <= 128:
        raise ValueError("expected 5–128 rows")
    ids, features, groups = set(), set(), []
    for row in rows:
        _fields(row, "id group x y")
        i, g, x = row["id"], row["group"], row["x"]
        if (type(i) is not str or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}", i)
                or i in ids or type(g) is not str or g not in _GOALS + _CONTROLS
                or not _vector(x, len(w)) or tuple(x) in features or not _index(row["y"], len(w[0]))):
            raise ValueError("expected distinct IDs and features, valid groups and class indices")
        ids.add(i)
        features.add(tuple(x))
        groups.append(g)
    v = sum(g in _VISIBLE for g in groups)
    if set(groups) != set(_GOALS + _CONTROLS) or v > 8:
        raise ValueError("include all five groups and at most eight visible rows")
    for row in rows:
        if row["group"] == "variant" and (
                not any(row["x"]) or any(_same_ray(row["x"], other["x"]) for other in rows
                                        if other["id"] != row["id"])):
            raise ValueError("each variant needs a distinct nonzero feature direction")
    # The solver visits the empty support and every cell for every target subset.
    systems = (1 + len(w) * len(w[0])) * (1 << groups.count("target"))
    n = len(rows)
    return dict(turns=3, trials=2, parent_rows=n, trial_rows=2 * v, commit_rows=n,
                verify_rows=n, one_shot_runs=1, one_shot_rows=n,
                solver_runs=1, solver_system_slots=systems, baseline_rows=n)


def _weights(w):
    return Weights({_SITE: np.array(w, dtype="<f8")})


def _grade(weights, rows):
    columns = list(zip(*weights[_SITE].tolist(), strict=True))
    grades = {}
    for row in rows:
        scores = [math.fsum(a * b for a, b in zip(row["x"], col, strict=True))
                  for col in columns]
        y = row["y"]
        margin = scores[y] - max(v for j, v in enumerate(scores) if j != y)
        grades[row["id"]] = (margin, scores)
    return grades


def _pairs(rows, before, after):
    return [dict(id=r["id"], group=r["group"], before=before[r["id"]][0] > 0,
                 after=after[r["id"]][0] > 0) for r in rows]


def _assess(rows, before, after, tested):
    pairs = _pairs(rows, before, after)
    counts = tally(pairs, expected={r["id"]: r["group"] for r in rows})["groups"]
    losses = {g: counts[g]["lost"] for g in _CONTROLS}
    missing = [g for g in _GOALS if counts[g]["before_correct"] == counts[g]["n"]]
    missing.extend(g for g in _CONTROLS if not counts[g]["before_correct"])
    failed = [g for g in _GOALS if counts[g]["after_correct"] != counts[g]["n"]]
    failed.extend(g for g in _CONTROLS if losses[g])
    effects = []
    for r in rows:
        i = r["id"]
        drift = max(abs(a - b) for a, b in zip(before[i][1], after[i][1], strict=True))
        effects.append(dict(id=i, before_margin=before[i][0], after_margin=after[i][0],
                            max_score_drift=drift))
    return dict(tested=tested, success=tested and not (failed or missing),
                target_gain=counts["target"]["after_correct"] - counts["target"]["before_correct"],
                variant_gain=counts["variant"]["after_correct"] - counts["variant"]["before_correct"],
                protected_losses=sum(losses.values()), losses=losses, groups=counts,
                uninformative=missing, failed=failed if tested else [], pairs=pairs, effects=effects)


def _edit(edit, weight):
    _fields(edit, "feature class value")
    i, j, v = edit["feature"], edit["class"], edit["value"]
    if (not _index(i, len(weight)) or not _index(j, len(weight[0]))
            or not _number(v) or v == weight[i][j]):
        raise ValueError("replace one in-range cell with a different bounded number")
    return {"feature": i, "class": j, "value": v}


def _patch(parent, edit):
    w = parent[_SITE].copy()
    w[edit["feature"], edit["class"]] = edit["value"]
    return parent.propose({_SITE: w})


def _margin_edits(w, visible, before):
    """Two candidate margin sizes from the first visible target deficit."""
    proposals = []
    for r in visible:
        deficit = -before[r["id"]][0]
        if r["group"] != "target" or deficit < 0 or not any(r["x"]):
            continue
        i = max(range(len(w)), key=lambda k: abs(r["x"][k]))
        j = r["y"]
        unit = max(1.0, deficit)
        for slack in (unit, unit / len(w[0])):
            value = w[i][j] + (deficit + slack) / r["x"][i]
            if _number(value) and value != w[i][j]:
                proposals.append({"feature": i, "class": j, "value": value})
        break
    return proposals


def _distance(w, edit):
    return abs(w[edit["feature"]][edit["class"]] - edit["value"])


def _default(w, visible, before, history):
    """Select the smallest tested displacement using aggregate feedback."""
    proposals = _margin_edits(w, visible, before)
    if len(history) < len(proposals):
        return dict(op="try", edit=proposals[len(history)])
    choices = []
    for t in history:
        goal, keep = (t["totals"][g] for g in _VISIBLE)
        if goal["after_correct"] == goal["n"] and keep["after_correct"] >= keep["before_correct"]:
            choices.append((_distance(w, t["edit"]), t["trial"]))
    return dict(op="commit", trial=min(choices)[1]) if choices else dict(op="abstain")


def _packet(w, visible, feedback, history):
    actions = [dict(op="abstain")]
    if len(history) < 2:
        actions.append(dict(op="try", edit={"feature": "index", "class": "index",
                                            "value": "new absolute weight"}))
    actions.extend(dict(op="commit", trial=t["trial"]) for t in history)
    observed = [{k: v for k, v in t.items() if k != "pairs" or feedback == "pairs"}
                for t in history]
    return deepcopy(dict(
        stage=("try", "compare", "commit")[len(history)], feedback=feedback, actions=actions,
        instructions=(
            "Return one action. Score x @ weight. Gold must strictly beat every rival. "
            "Fix all targets and preserve every original protected hit by ID. Each try costs "
            "one turn and a visible panel, replacing one zero-based cell on the original. "
            "Use a different finite value, zero or 1e-9 to 10000 in magnitude. "
            "Commit one listed trial number as an integer or abstain. The decision is final. "
            "Transfer, nearby and unrelated controls are checked separately."),
        tries_left=2 - len(history), weight=w, rows=visible, history=observed))


def _choose(ctx, w, parent, visible, before, feedback):
    history, patches = [], []
    while True:
        packet = _packet(w, visible, feedback, history)
        action = ctx.ask(packet, default=_default(w, visible, before, history))
        if type(action) is not dict:
            raise ValueError("expected one repair action")
        if action == {"op": "abstain"}:
            return history, None, None
        if action.get("op") == "commit":
            _fields(action, "op trial")
            n = action["trial"]
            if type(n) is not int or not 1 <= n <= len(history):
                raise ValueError("commit a completed trial by number")
            return history, n, patches[n - 1]
        if action.get("op") != "try" or len(history) == 2:
            raise ValueError("unsupported action or exhausted trial budget")
        ctx.charge(trials=1)
        _fields(action, "op edit")
        try:
            edit = _edit(action["edit"], w)
        except ValueError as exc:
            raise InvalidAction(str(exc)) from exc
        ctx.charge(trial_rows=len(visible))
        patch = _patch(parent, edit)
        with parent.branch(patch):
            pairs = _pairs(visible, before, _grade(parent, visible))
        counts = tally(pairs, expected={r["id"]: r["group"] for r in visible})["groups"]
        totals = {g: {k: counts[g][k] for k in ("n", "before_correct", "after_correct")}
                  for g in _VISIBLE}
        patches.append(patch)
        history.append(dict(trial=len(patches), edit=edit, totals=totals, pairs=pairs))


def _one_shot(ctx, edit, rows, parent, before):
    """Grade the preselected direct edit once, without trial feedback."""
    ctx.charge(one_shot_rows=len(rows))
    patch = _patch(parent, edit) if edit else None
    with parent.branch(patch):
        after = _grade(parent, rows)
    result = _assess(rows, before, after, patch is not None)
    ctx.event("One-shot margin edit", "The smallest legal proposal receives one full evaluation.",
              metrics=dict(evaluation_rows=len(rows), success=int(result["success"])),
              pairs=result["pairs"])
    return dict(status="proposed" if edit else "abstained", edit=edit,
                evaluation_rows=len(rows), **result)


def _baseline(ctx, w, visible, rows, parent, before, slots):
    ctx.charge(solver_runs=1, solver_system_slots=slots)
    search = linear_search.search(dict(version=1, weight=w, rows=visible), cells=1)
    status, cost = search["status"], search["cost"]
    if cost["systems"] > slots or cost["logical_rows"] > (slots + 1) * len(visible):
        raise ValueError("search exceeded reserved work")
    edit = patch = None
    if status == "proposed":
        (i, j, v), = search["edits"]
        if _number(v):
            edit = _edit({"feature": i, "class": j, "value": v}, w)
            patch = _patch(parent, edit)
        else:
            status = "out_of_bounds"
    ctx.charge(baseline_rows=len(rows))
    with parent.branch(patch):
        after = _grade(parent, rows)
    result = _assess(rows, before, after, patch is not None)
    ctx.event("One-cell search", "Strict regrade of the search decision against the same parent.",
              metrics=dict(systems=cost["systems"], logical_rows=cost["logical_rows"],
                           physical_rows=cost["physical_rows"]), pairs=result["pairs"])
    return dict(status=status, edit=edit, cost=cost, evaluation_rows=len(rows), **result)


def _verify(ctx, w, rows, patch, after):
    ctx.charge(verify_rows=len(rows))
    data = save({_SITE: patch.after(_SITE)})
    fresh = _weights(w)
    reloaded = fresh.diff(Weights(load(data)))
    if reloaded.digest != patch.digest:
        raise ValueError("reloaded repair differs from committed patch")
    fresh.apply(reloaded)
    if fresh.digest != patch.result or _grade(fresh, rows) != after:
        raise ValueError("reloaded repair failed its score check")
    fresh.revert(reloaded)
    if fresh.digest != patch.parent:
        raise ValueError("reloaded repair failed its rollback check")
    return data


def execute(spec, ctx):
    limits = validate(spec)
    w, rows = spec["weight"], spec["rows"]
    visible = sorted((r for r in rows if r["group"] in _VISIBLE), key=lambda r: r["id"])
    outer = [r for r in rows if r["group"] not in _VISIBLE]
    parent = _weights(w)
    ctx.charge(parent_rows=len(visible))
    before = _grade(parent, visible)
    trials, committed, patch = _choose(ctx, w, parent, visible, before, spec["feedback"])

    # Fix the direct reference before any outer grades exist.
    ctx.charge(one_shot_runs=1)
    proposals = _margin_edits(w, visible, before)
    direct_edit = min(proposals, key=lambda e: _distance(w, e), default=None)

    # No per-ID events, search decisions or outer grades until the choice is final.
    for t in trials:
        ctx.event(f"Trial {t['trial']}", "One replacement on the original, then rollback.",
                  pairs=t["pairs"])
    ctx.charge(parent_rows=len(outer))
    before.update(_grade(parent, outer))
    after = before
    if patch is not None:
        ctx.charge(commit_rows=len(rows))
        with parent.branch(patch):
            after = _grade(parent, rows)
        if _pairs(visible, before, after) != trials[committed - 1]["pairs"]:
            raise ValueError("committed trial does not reproduce visible outcomes")
    result = _assess(rows, before, after, patch is not None)
    ctx.event("Final choice", "Original and chosen outcomes. An abstention leaves weights unchanged.",
              metrics=dict(tested=int(result["tested"]), success=int(result["success"]),
                           target_gain=result["target_gain"], variant_gain=result["variant_gain"],
                           protected_losses=result["protected_losses"]), pairs=result["pairs"])
    one_shot = _one_shot(ctx, direct_edit, rows, parent, before)
    baseline = _baseline(ctx, w, visible, rows, parent, before, limits["solver_system_slots"])
    if parent.digest != parent.base_digest:
        raise ValueError("repair branches did not restore the parent")

    artifact = None
    if patch is None:
        verdict = "abstained"
        summary = "No trial was committed. The original classifier is unchanged."
        follow = "Inspect visible target deficits and protected margins before another proposal."
    elif result["failed"]:
        verdict = "refuted"
        summary = "The committed edit failed checks for " + ", ".join(result["failed"]) + "."
        follow = "Check which IDs lost their margin. Use a fresh outer panel for any revised edit."
    elif result["uninformative"]:
        verdict = "inconclusive"
        summary = "No informative before/after test for " + ", ".join(result["uninformative"]) + "."
        follow = "Include original misses in both repair groups and original hits in each control group."
    else:
        verdict = "supported"
        summary = "The edit repaired targets and variants and kept every original control hit."
        follow = "Freeze the edit and check new nearby contrasts before extending this finding."
        data = _verify(ctx, w, rows, patch, after)
        artifact = "repair.safetensors"
        ctx.save(artifact, data)
        ctx.event("Verified repair", "Reloaded the saved weights, reproduced every score and rolled back.")
    effort = dict(turns=len(trials) + 1, trials=len(trials), trial_rows=len(trials) * len(visible),
                  commit_rows=len(rows) if patch else 0, verify_rows=len(rows) if artifact else 0)
    return dict(verdict=verdict, summary=summary, next=follow, feedback=spec["feedback"],
                parent=parent.digest, candidate=patch.result if patch else None, artifact=artifact,
                committed=committed, trials=trials, effort=effort,
                one_shot=one_shot, baseline=baseline, **result)
