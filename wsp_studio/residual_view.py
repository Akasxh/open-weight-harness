"""Public Open Weight Harness conclusions for one supervised output edit.

Rows are numbered in supplied order. Role membership and row-level outcomes
remain visible. Never publish caller-provided labels, score vectors or metadata.
"""
from __future__ import annotations

import math


_ARMS = ("parent", "early", "full", "removed", "refit", "restored", "reload", "cold")
_GRADED = ("early", "late", "forget", "probe")
_CHECKS = (("removed", "refit"), ("restored", "parent"), ("reload", "removed"), ("cold", "parent"))


def _row(i):
    return f"r{i + 1:03d}"


def _maps(title, ids, arms, value):
    """Keep every case visible, even on the largest legal panel. Never pool IDs."""
    plots = []
    for start in range(0, len(ids), 18):
        chunk = ids[start:start + 18]
        plots.append(dict(title=title, x=[_row(i) for i in chunk], y=list(arms),
                          z=[[value(arm, i) for i in chunk] for arm in arms]))
    return plots


def _validate(scores, report, roles, verified, tied):
    if (type(roles) not in (list, tuple) or not 5 <= len(roles) <= 128
            or any(type(role) is not str for role in roles)
            or set(roles) != {*_GRADED, "control"}):
        raise ValueError("expected all five public roles and at most 128 rows")
    if (type(verified) is not bool or type(tied) is not bool
            or type(report["numeric_ok"]) is not bool
            or type(report["native_mismatches"]) is not int or not 0 <= report["native_mismatches"] <= 128 ** 2):
        raise ValueError("invalid verification fields")
    if "roles" in report and report["roles"] != {role: roles.count(role) for role in set(roles)}:
        raise ValueError("fit groups do not match the display panel")
    for arm in _ARMS:
        columns = [scores[key][arm] for key in ("exact", "among", "margin", "changed")]
        if any(len(c) != len(roles) for c in columns):
            raise ValueError("score rows do not match the display panel")
        for role, hit, choice, margin, changed in zip(roles, *columns, strict=True):
            if type(changed) is not bool or (arm == "parent" and changed):
                raise ValueError("expected changes relative to the parent")
            if role == "control":
                if hit is not None or choice is not None or margin is not None:
                    raise ValueError("controls must be ungraded")
            elif (type(hit) is not bool or type(choice) is not bool or (hit and not choice)
                  or type(margin) not in (float, int) or not math.isfinite(margin)
                  or hit != (margin > 0)):
                raise ValueError("inconsistent target grades")


def _verification(scores, report, verified, n):
    # A pass belongs to the operator. Reject contradictory visible evidence even
    # when an upstream caller supplied a stale affirmative flag.
    mismatch = report["native_mismatches"]
    consistent = all(scores[field][a] == scores[field][b] for a, b in _CHECKS
                     for field in ("exact", "among", "changed", "margin"))
    metrics = {"FP32 cells differing from refit": mismatch}
    if "checks" in scores:
        for arm, reference in _CHECKS:
            check = scores["checks"][arm]
            differing = check["differing_rows"]
            if (type(differing) is not list or len(differing) > n
                    or any(type(i) is not int or not 0 <= i < n for i in differing)
                    or len(set(differing)) != len(differing)):
                raise ValueError("invalid differing rows")
            count = len(differing)
            metrics[f"Rows differing · {arm} vs {reference}"] = count
            consistent &= (check["reference"] == reference and check["equal"] is True and count == 0)
    ok = (verified and report["numeric_ok"] and mismatch == 0
          and scores.get("verified", True) is True and consistent)
    metrics["Verified on this panel"] = int(ok)
    return ok, metrics


def emit(view, scores, report, roles, *, verified, tied):
    """Append six uncharged conclusions. The caller owns verification and closure."""
    _validate(scores, report, roles, verified, tied)
    ok, metrics = _verification(scores, report, verified, len(roles))
    exact, among = scores["exact"], scores["among"]
    changed, margins = scores["changed"], scores["margin"]
    parent, early, full, removed = (exact[arm] for arm in _ARMS[:4])
    groups = {role: [i for i, r in enumerate(roles) if r == role] for role in (*_GRADED, "control")}
    graded = [i for i, r in enumerate(roles) if r != "control"]
    forget, late, controls = groups["forget"], groups["late"], groups["control"]
    expected = {_row(i): roles[i] for i in graded}

    def pairs(before, after):
        return [dict(id=_row(i), group=roles[i], before=before[i], after=after[i]) for i in graded]

    def hits(column, ids):
        return sum(column[i] for i in ids)

    def group_plot(title, rows):
        return dict(title=title, x=[f"{r} / {len(groups[r])}" for r in _GRADED], y=list(rows),
                    z=[[hits(column, groups[r]) for r in _GRADED] for column in rows.values()])

    def sign(arm, i):
        margin = margins[arm][i]
        return int(margin > 0) - int(margin < 0)

    # A target the parent already hit cannot count as newly taught.
    taught = [i for i in forget if not parent[i] and full[i]]
    kept = hits(removed, taught)
    withdrawn = len(taught) - kept
    view.emit(
        "score", f"Newly taught targets in the forget group · {len(taught)} of {len(forget)}",
        "Newly taught means the parent missed and the full edit won against the whole vocabulary. "
        "Early fits only the first batch. Full adds the late and forget rows. Probes never enter a fit. "
        "Select a case ID below to follow it across comparisons.",
        tags={"Comparison": "Parent → full edit",
              "Original tables": "Shared" if tied else "Separate",
              "Intervention": "Temporary output weights only. Input embeddings stayed unchanged."},
        metrics={"Forget hits before editing": hits(parent, forget),
                 "Forget hits after teaching": hits(full, forget), "New forget hits": len(taught)},
        plots=[group_plot("Correct by group · full vocabulary", {a: exact[a] for a in _ARMS[:3]})],
        pairs=pairs(parent, full), expected=expected)

    lost = {r: sum(full[i] and not removed[i] for i in groups[r]) for r in _GRADED}
    title = (f"New forget hits lost after removal · {withdrawn} of {len(taught)}"
             if taught else "No new forget hits to test for loss")
    summary = f"Among all forget rows, {lost['forget']} went from correct to incorrect. "
    if taught:
        summary += f"Of the newly taught targets, {kept} stayed correct. "
    view.emit(
        "score", title,
        summary + "A wrong answer cannot establish erasure. "
        "The map shows the target margin sign. +1 wins, 0 ties and −1 loses. "
        "The paired table includes every graded group.",
        tags={"Comparison": "Full edit → removed · full vocabulary"},
        metrics={"Newly taught hits lost": withdrawn, "Other forget hits lost": lost["forget"] - withdrawn,
                 "Early losses": lost["early"], "Late losses": lost["late"], "Probe losses": lost["probe"]},
        plots=_maps("Forget targets · margin sign", forget, ("parent", "full", "removed", "refit"), sign),
        pairs=pairs(full, removed), expected=expected)

    additions = [i for i in late if not early[i] and full[i]]
    gains = sum(not early[i] and removed[i] for i in late)
    losses = sum(early[i] and not removed[i] for i in late)
    retention = (f"Removal preserved {hits(removed, additions)} of the {len(additions)} late gains "
                 "that full training added over rollback." if additions else
                 "The full fit gained no late targets over rollback.")
    view.emit(
        "score", f"Late targets vs rollback · {gains} gained, {losses} lost",
        f"Rolling back to the early fit leaves out both later batches. It got {hits(early, late)} "
        f"of {len(late)} late targets right. Removal got {hits(removed, late)}. "
        f"{retention} +1 wins, 0 ties and −1 loses.",
        tags={"Comparison": "Early fit → removed · full vocabulary"},
        metrics={"Late gains over rollback": gains, "Late losses vs rollback": losses,
                 "Full edit’s late gains kept": hits(removed, additions)},
        plots=_maps("Late targets · margin sign", late, ("early", "full", "removed", "refit"), sign),
        pairs=pairs(early, removed), expected=expected)

    closed = among["removed"]
    gap = hits(closed, graded) - hits(removed, graded)
    view.emit(
        "score", f"Targets that win only under restricted choice after removal · {gap}",
        "Both columns of the paired table use the same removed weights. Before limits the competitors "
        "to the selected classes. After admits every token. A loss here reflects the scoring rule alone.",
        tags={"Comparison": "Restricted choice → full vocabulary · removed"},
        metrics={"Restricted hits": hits(closed, graded), "Whole vocabulary hits": hits(removed, graded),
                 "Graded rows": len(graded)},
        plots=[group_plot("Correct by group · same weights",
                          {"Restricted": closed, "Full vocab": removed}),
               dict(title="All graded rows · correct by branch", x=["Restricted", "Full vocabulary"],
                    y=list(_ARMS), z=[[hits(among[a], graded), hits(exact[a], graded)] for a in _ARMS])],
        pairs=pairs(closed, removed), expected=expected)

    flips = {a: hits(changed[a], controls) for a in _ARMS}
    view.emit(
        "inspect", f"Ungraded controls with a new top token · {flips['removed']} of {len(controls)}",
        "The count above compares removal with the unedited parent. Controls have no answer key. "
        "A 1 marks a top token different from the parent. "
        "Two branches marked 1 can still pick different tokens. Neither changes nor matches measure correctness.",
        metrics={"Controls": len(controls), "New top after full edit": flips["full"],
                 "New top after removal": flips["removed"], "New top after refit": flips["refit"]},
        plots=_maps("Ungraded controls · top token changed", controls, _ARMS,
                    lambda arm, i: int(changed[arm][i])))

    view.emit(
        "verify" if ok else "hold",
        "Physical refit and replay agree on this panel" if ok else "Hold · removal checks did not all pass",
        ("The operator verified the removed edit against a fresh retained-only fit and replay on this panel. "
         if ok else "Withhold the edit. The operator and numerical checks must all agree. ")
        + "Agreement on target hits alone is insufficient. This test covers a supervised output edit. "
          "It cannot establish privacy, erasure from storage or forgetting from pretraining.",
        tags={"Comparison": "Removed → retained-only refit · full vocabulary",
              "Scope": "Opaque row numbers still expose group membership and outcomes."},
        metrics=metrics,
        plots=[group_plot("Correct by branch · full vocabulary", {a: exact[a] for a in _ARMS})],
        pairs=pairs(removed, exact["refit"]), expected=expected)
