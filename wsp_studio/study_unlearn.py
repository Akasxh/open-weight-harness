"""Audit one precommitted scaler reuse strategy against a retained-only refit."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from . import pipeline, pipeline_input
from .record import parse

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_GROUP = {"train": "retain", "forget": "forget", "probe": "utility"}
_OPTIONS = {
    "stale": "Keep the original scaler including its count, refit the head.",
    "center": "Keep the old mean only, refit the rest.",
    "scale": "Keep the old variance and divisors only, refit the rest.",
}


def from_csv(raw: bytes) -> dict:
    """Convert an owh pipeline CSV, preserving the ID, role and order of every row."""
    data = pipeline_input.load(raw)
    forget = set(data["requests"][0]["remove"])
    probes = set(data["test"])
    rows = [dict(row, role="probe" if row["id"] in probes else
                 "forget" if row["id"] in forget else "train") for row in data["rows"]]
    spec = dict(features=data["features"], rows=rows)
    validate(spec)
    return spec


def sample() -> dict:
    return from_csv(pipeline_input.SAMPLE)


def _name(s):
    return type(s) is str and _NAME.fullmatch(s)


def validate(spec) -> dict[str, int]:
    if type(spec) is not dict or spec.keys() != {"features", "rows"}:
        raise ValueError("expected features and rows")
    features, rows = spec["features"], spec["rows"]
    if (type(features) is not list or not 1 <= len(features) <= 128
            or not all(map(_name, features)) or len(set(features)) != len(features)
            or set(features).intersection(("id", "role", "label"))):
        raise ValueError("expected 1–128 distinct feature names outside id, role and label")
    if type(rows) is not list or not 4 <= len(rows) <= 128:
        raise ValueError("expected 4–128 rows")
    ids, labels, kept = set(), set(), set()
    n = r = 0
    for row in rows:
        if (type(row) is not dict or row.keys() != {"id", "role", "label", "x"}
                or not _name(row["id"]) or row["id"] in ids or not _name(row["label"])
                or type(row["role"]) is not str or row["role"] not in _GROUP):
            raise ValueError("expected a unique ID, a label, a train/forget/probe role and x")
        x = row["x"]
        if (type(x) is not list or len(x) != len(features)
                or not all(type(v) in (int, float) and -1e6 <= v <= 1e6 for v in x)):
            raise ValueError("expected one finite number of magnitude at most 1000000 per feature")
        ids.add(row["id"])
        labels.add(row["label"])
        n += row["role"] != "probe"
        if row["role"] == "train":
            kept.add(row["label"])
            r += 1
    if not r < n < len(rows) or not 2 <= len(kept) <= 16 or labels != kept:
        raise ValueError("include forget and probe rows and retain examples of all 2–16 labels")
    # The five arms also score every original training row after reload.
    return dict(turns=1, preview_rows=n+r, **pipeline.work(n, r, len(rows)),
                check_fit_rows=r, check_score_rows=len(rows), comparison_rows=10*(2*len(rows)-n))


def _moments(x):
    mean, variance = x.mean(axis=0), x.var(axis=0)
    constant = np.all(x == x[0], axis=0)
    variance[constant] = 0.
    scale = np.where(constant, 1., np.sqrt(variance))
    if np.any(scale < 1e-10):
        raise ValueError("rescale extremely small nonconstant features")
    return dict(mean=mean.tolist(), variance=variance.tolist(), scale=scale.tolist())


def _choose(ctx, train, keep):
    ctx.charge(preview_rows=len(train)+len(keep))
    # Counts and means together can reveal a single omitted vector. Send only
    # one threshold crossing per field, aggregated over all feature columns.
    original, retained = _moments(train), _moments(keep)
    changed = {key: pipeline.difference(original[key], retained[key]) > pipeline.TOL
               for key in ("mean", "variance", "scale")}
    changed["count"] = len(train) != len(keep)
    packet = dict(
        stage="choose_control",
        instructions=(
            "Pick one cached control to test for a match to the retain-only refit. "
            "Count must match exactly. Scaler, head, raw map and scores must agree "
            "within 1e-8. Winners, ties and strict hits must match. No previous retain "
            "or utility hit may be lost. To show preservation the original must have a strict "
            "hit on a retained row and another on an independent utility probe. "
            "Utility vectors must be distinct from all other rows. "
            "Each changed flag compares original and retained scaler fields. True means "
            "a different count or a difference above tolerance in at least one feature. "
            "The ridge head has a free intercept."
        ),
        actions=[{"op": "test", "arm": name} for name in _OPTIONS] + [{"op": "abstain"}],
        controls=dict(_OPTIONS),
        cost="One choice. A test fits all five arms and checks the refit independently. No retries.",
        changed=changed,
    )
    action = ctx.ask(packet, default={"op": "test", "arm": "stale"})
    if type(action) is dict and action == {"op": "abstain"}:
        return None
    if (type(action) is not dict or action.keys() != {"op", "arm"}
            or action["op"] != "test" or type(action["arm"]) is not str
            or action["arm"] not in _OPTIONS):
        raise ValueError("expected one legal cached control or abstain")
    return action["arm"]


def _array(rows):
    return np.asarray([row["x"] for row in rows], dtype=np.float64)


def _reference(keep, classes, x, fresh, expected, labels):
    """Solve centered ridge normal equations separately from the pipeline's augmented SVD."""
    rx = _array(keep)
    moments = _moments(rx)
    z = (rx - moments["mean"]) / moments["scale"]
    y = np.asarray([[1. if row["label"] == c else -1. for c in classes] for row in keep])
    centered = z - z.mean(axis=0)
    weight = np.linalg.solve(centered.T @ centered + np.eye(z.shape[1]),
                             centered.T @ (y-y.mean(axis=0)))
    bias = y.mean(axis=0) - z.mean(axis=0) @ weight
    scores = ((x - moments["mean"]) / moments["scale"]) @ weight + bias
    errors = {k: pipeline.difference(fresh[k], v)
              for k, v in dict(**moments, weight=weight, bias=bias).items()}
    errors["scores"] = pipeline.difference(scores, expected)
    agree = all(np.array_equal(a, b) for a, b in zip(
        pipeline.outcomes(scores, labels)[:3], pipeline.outcomes(expected, labels)[:3], strict=True))
    if fresh["count"] != len(keep) or max(errors.values()) > pipeline.TOL or not agree:
        raise ValueError("independent retained-only fit disagrees, inspect conditioning")
    return errors


def _score(ctx, spec, train, keep, probes):
    """Use the pipeline's actual fit, reload and utility tests, then audit in-sample rows."""
    n, r, u = len(train), len(keep), len(probes)
    data = dict(id="local", rows=spec["rows"], train=[a["id"] for a in train],
                test=[a["id"] for a in probes])
    request = dict(id="local", remove=[a["id"] for a in train if a["role"] == "forget"])
    bill = pipeline.work(n, r, u)
    ctx.charge(**bill)
    with TemporaryDirectory() as directory:
        file = Path(directory) / "heads.json"
        report = pipeline.evaluate(data, request, spec["features"], file)
        raw = pipeline.read(file, pipeline.MAX_HEAD)
    case = report["case"]
    if (pipeline.digest(raw) != report["artifact"] or report["work"] != bill
            or report["retained"] != [a["id"] for a in keep]
            or [a["id"] for a in case["probes"]] != data["test"]):
        raise ValueError("unexpected pipeline assignment, artifact or work")
    heads = parse(raw)["arms"]
    ctx.save("unlearn-heads.json", raw)
    ctx.charge(test_transform_rows=5*n, scored_rows=5*n, raw_replay_rows=5*n)
    x = _array(train)
    variants = case["variants"]
    total = train + probes
    labels = [case["classes"].index(a["label"]) for a in total]
    scores = {}
    for name in pipeline.ARMS:
        z = pipeline.score(heads[name], x)
        raw_z = x @ variants[name]["slope"] + variants[name]["intercept"]
        if pipeline.difference(z, raw_z) > pipeline.TOL or not all(
            np.array_equal(i, j) for i, j in zip(
                pipeline.outcomes(z, labels[:n])[:3], pipeline.outcomes(raw_z, labels[:n])[:3],
                strict=True)
        ):
            raise ValueError("raw map disagrees on training rows, inspect conditioning or ties")
        scores[name] = np.vstack((z, variants[name]["scores"]))
    ctx.charge(check_fit_rows=r, check_score_rows=n+u)
    check = _reference(keep, case["classes"], _array(total), heads["fresh"], scores["fresh"], labels)
    return case, heads, scores, labels, check


def _evidence(rows, scores, labels, classes):
    """Index results by immutable ID. Exact overlap uses the complete numeric vector."""
    vectors = defaultdict(list)
    for row in rows:
        vectors[tuple(row["x"])].append(row)
    evidence = {}
    for row in rows:
        peers = vectors[tuple(row["x"])]
        copies = {group: [peer["id"] for peer in peers
                          if peer["id"] != row["id"] and _GROUP[peer["role"]] == group]
                  for group in _GROUP.values()}
        evidence[row["id"]] = dict(id=row["id"], group=_GROUP[row["role"]], label=row["label"],
                                   same_features=copies, arms={})
    for name in pipeline.ARMS:
        winner, hit, tie, gap = pipeline.outcomes(scores[name], labels)
        for i, row in enumerate(rows):
            evidence[row["id"]]["arms"][name] = dict(
                winner=classes[winner[i]], hit=bool(hit[i]), tie=bool(tie[i]),
                margin=float(gap[i]), scores=scores[name][i].tolist(),
                max_score_error=pipeline.difference(scores[name][i], scores["fresh"][i]))
    return evidence


def _group_report(rows, name):
    def ids(predicate):
        return [a["id"] for a in rows if predicate(a["arms"][name], a["arms"]["fresh"])]

    def changes(before):
        gains, losses = [], []
        for row in rows:
            a, b = row["arms"][before]["hit"], row["arms"][name]["hit"]
            if a != b:
                (gains if b else losses).append(row["id"])
        return dict(gains=gains, losses=losses)

    return dict(
        n=len(rows), hits=sum(a["arms"][name]["hit"] for a in rows),
        ties=ids(lambda a, b: a["tie"]),
        winners_changed=ids(lambda a, b: a["winner"] != b["winner"]),
        ties_changed=ids(lambda a, b: a["tie"] != b["tie"]),
        scores_changed=ids(lambda a, b: a["max_score_error"] > pipeline.TOL),
        max_score_error=max((a["arms"][name]["max_score_error"] for a in rows), default=None),
        vs_fresh=changes("fresh"), vs_parent=changes("parent"),
    )


def _audit(name, groups, heads, variants):
    by_group = {role: _group_report(rows, name) for role, rows in groups.items()}
    state = {k: pipeline.difference(heads[name][k], heads["fresh"][k])
             for k in ("mean", "variance", "scale", "weight", "bias")}
    raw = {k: pipeline.difference(variants[name][k], variants["fresh"][k])
           for k in ("slope", "intercept")}
    losses = [key for role in ("retain", "utility")
              for key in by_group[role]["vs_parent"]["losses"]]
    checks = dict(
        count=heads[name]["count"] == heads["fresh"]["count"],
        scaler=max(state[k] for k in ("mean", "variance", "scale")) <= pipeline.TOL,
        head=max(state["weight"], state["bias"]) <= pipeline.TOL,
        raw_map=max(raw.values()) <= pipeline.TOL,
        scores=all(not g["scores_changed"] for g in by_group.values()),
        decisions=all(not (g["winners_changed"] or g["ties_changed"]
                           or g["vs_fresh"]["gains"] or g["vs_fresh"]["losses"])
                      for g in by_group.values()),
    )
    return dict(checks=checks, matches_refit=all(checks.values()), protected_losses=losses,
                count=heads[name]["count"], state_error=state, map_error=raw, groups=by_group)


def _preservation(audits, choice):
    """Report baseline opportunities separately from agreement with the refit."""
    def opportunities(arm):
        return dict(retain=arm["groups"]["retain"]["hits"],
                    utility=arm["groups"]["utility"]["hits"],
                    distinct_utility=arm["distinct_utility"]["hits"])

    parent = opportunities(audits["parent"])
    missing = [role for role in ("retain", "distinct_utility") if not parent[role]]
    original = audits["parent"]
    overlap = original["groups"]["utility"]["n"] - original["distinct_utility"]["n"]
    lost = audits[choice]["protected_losses"]
    if lost:
        verdict = "refuted"
    elif missing or overlap:
        verdict = "inconclusive"
    else:
        verdict = "supported"
    return dict(verdict=verdict, parent_hits=parent, fresh_hits=opportunities(audits["fresh"]),
                missing_parent_hits=missing, overlapping_probes=overlap, losses=lost)


def execute(spec, ctx) -> dict:
    validate(spec)
    train = [row for row in spec["rows"] if row["role"] != "probe"]
    keep = [row for row in train if row["role"] == "train"]
    probes = [row for row in spec["rows"] if row["role"] == "probe"]
    choice = _choose(ctx, _array(train), _array(keep))
    if choice is None:
        return dict(verdict="abstained", summary="No control selected. No classifiers were fit.",
                    next="Inspect the old and retained feature scales before choosing a control.")
    ctx.event("Lock the cached control", f"Test {choice} once against a complete retained-only refit.",
              metrics={"Retained": len(keep), "Removed": len(train)-len(keep), "Utility": len(probes)})
    case, heads, scores, labels, check = _score(ctx, spec, train, keep, probes)
    ctx.charge(comparison_rows=10*len(spec["rows"]))
    by_id = _evidence(train + probes, scores, labels, case["classes"])
    rows = [by_id[a["id"]] for a in spec["rows"]]
    groups = {role: [a for a in rows if a["group"] == role] for role in _GROUP.values()}
    utility = groups["utility"]
    overlap = {group: [a["id"] for a in utility if a["same_features"][group]]
               for group in groups}
    distinct = [a for a in utility if not any(a["same_features"].values())]
    if distinct:
        ctx.charge(comparison_rows=10*len(distinct))
    audits = {name: _audit(name, groups, heads, case["variants"]) for name in pipeline.ARMS}
    for name, result in audits.items():
        result["distinct_utility"] = _group_report(distinct, name)
        ctx.event(f"Compare {name} with the retained-only refit",
                  "Before is the refit. After is this control. Strict hits use input ordinals. "
                  "Protected losses compare retained and utility hits with the original model.",
                  metrics={"Refit match": int(result["matches_refit"]),
                           "Protected losses": len(result["protected_losses"]),
                           "Largest score error": max(g["max_score_error"] for g in result["groups"].values())},
                  pairs=[dict(id=f"r{i:03d}", group=a["group"],
                              before=a["arms"]["fresh"]["hit"], after=a["arms"][name]["hit"])
                         for i, a in enumerate(rows, 1)])
    selected = audits[choice]
    preservation = _preservation(audits, choice)
    original = preservation["parent_hits"]
    lost = len(preservation["losses"])
    hits = selected["groups"]["utility"]["hits"]
    fresh_hits = audits["fresh"]["groups"]["utility"]["hits"]
    failures = [key for key, passed in selected["checks"].items() if not passed]
    verdict = "refuted" if failures else preservation["verdict"]
    if failures:
        follow = "Compare cached fields and raw slopes with a full refit on fresh probes."
    elif lost:
        follow = "Review the refit's lost protected cases before changing the recipe."
    elif preservation["missing_parent_hits"]:
        follow = "Preservation lacks an original hit. Repeat on a fresh panel fixed before scoring."
    elif preservation["overlapping_probes"]:
        follow = "Collect utility vectors distinct from each other and all training vectors."
    else:
        follow = "Test the same control on a new removal request with independent utility probes."
    return dict(
        verdict=verdict, selected=choice, reference="fresh", tolerance=pipeline.TOL,
        summary=(f"{choice} differed on {', '.join(failures).replace('_', ' ')}." if failures
                 else f"{choice} matched the retained-only refit.") +
                f" Utility hits {hits}/{len(utility)} versus {fresh_hits}/{len(utility)} for the refit."
                f" The original got {original['retain']} retained and {original['distinct_utility']}"
                f" distinct utility cases right. Protected losses totaled {lost}.",
        next=follow, classes=case["classes"], independent_refit_error=check, preservation=preservation,
        utility_overlap=overlap, distinct_utility_ids=[a["id"] for a in distinct], arms=audits, cases=rows,
    )
