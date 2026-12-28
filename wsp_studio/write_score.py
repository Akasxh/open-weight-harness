"""Pure Python census for one fixed menu of supervised writes.

Only public booleans, margins and signed exposure measurements are required.
The producer must establish winner identities, lowest-vocabulary-ID tie breaks,
exact replay and the original population. This scorecard checks what follows
from those measurements. A verified write can lose every behavioral check.
"""

from __future__ import annotations

import math


WRITES = ("target", "mean", "span", "sham", "free", "guarded", "anchor", "average")
SIDES = ("fit", "transfer")
TARGETS = ("T1", "T2", "T3")
PROTECTED = ("P1", "P2", "P3", "P4", "P5")
_IDS = TARGETS + PROTECTED
_STATUSES = ("verified", "absent", "over_cap")
CAP = .1


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _fields(d, names):
    _need(type(d) is dict and set(d) == set(names), "missing or unexpected fields")


def _number(x):
    try:
        return type(x) in (int, float) and math.isfinite(x)
    except OverflowError:
        return False


def _vector(values, flag):
    _need(type(values) is list and len(values) == len(_IDS), "expected eight ordered rows")
    _need(all(type(x) is bool if flag else _number(x) for x in values), "invalid row value")


def _observe(obs):
    _fields(obs, ("hits", "margins", "ties"))
    _vector(obs["hits"], True)
    _vector(obs["ties"], True)
    _vector(obs["margins"], False)
    for hit, margin, tie in zip(obs["hits"], obs["margins"], obs["ties"], strict=True):
        # A top tie need not include the requested token. At a zero margin
        # either hit outcome is possible without the numerical token IDs.
        if margin > 0:
            _need(hit and not tie, "unique winner must be a hit")
        elif margin < 0:
            _need(not hit, "negative margin cannot be a hit")
        else:
            _need(tie, "zero margin requires a tie")


def _conflicts(pairs, parent):
    _need(type(pairs) is list, "expected fitted-prefix conflicts")
    result = {}
    for pair in pairs:
        _need(type(pair) is list and len(pair) == 2
              and pair[0] in TARGETS and pair[1] in PROTECTED, "unknown conflict IDs")
        key = (_IDS.index(pair[0]), _IDS.index(pair[1]))
        _need(key not in result, "repeated conflict")
        result[key] = None
    _aligned(parent, parent, result)
    return result


def _close(x, y):
    return math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-6)


def _aligned(parent, obs, conflicts):
    for (t, p), priority in conflicts.items():
        ht, hp = obs["hits"][t], obs["hits"][p]
        mt, mp = obs["margins"][t], obs["margins"][p]
        _need(obs["ties"][t] == obs["ties"][p], "same prefix disagrees on a top tie")
        if parent["hits"][t]:
            _need(ht == hp and _close(mt, mp), "same fitted winner disagrees")
        else:
            _need(not (ht and hp) and (mt <= -mp or _close(mt, -mp)),
                  "two distinct references cannot win on one prefix")
            if mt == mp == 0 and (ht or hp):
                # Both references tie at the top. The same one must always
                # have priority when one of them wins under the fixed tie rule.
                winner = t if ht else p
                _need(priority is None or priority == winner, "conflicting tie priorities")
                conflicts[t, p] = winner


def _ids(mask):
    return [key for key, flag in zip(_IDS, mask, strict=True) if flag]


def _grade(before, obs):
    hits = obs["hits"]
    new = [key for i, key in enumerate(TARGETS) if hits[i] and not before[i]]
    lost = [key for i, key in enumerate(TARGETS) if not hits[i] and before[i]]
    protected = [key for i, key in enumerate(PROTECTED, 3) if not hits[i]]
    harm = bool(lost or protected)
    retained = _ids(a and b for a, b in zip(before, hits, strict=True))
    return dict(hits=_ids(hits), retained=retained, new=new, lost=lost, protected_lost=protected, harm=harm,
                collateral=bool(protected), success=len(new) >= 2 and not harm,
                ties=_ids(obs["ties"]))


def _side(parent, side, conflicts):
    _fields(side, ("forecast", "actual", "changed", "exposure"))
    actual, forecast = side["actual"], side["forecast"]
    before, changed, exposure = parent["hits"], side["changed"], side["exposure"]
    _vector(changed, True)
    _vector(exposure, False)
    for obs in (forecast, actual):
        _observe(obs)
        _aligned(parent, obs, conflicts)
    for t, p in conflicts:
        _need(changed[t] == changed[p] and _close(exposure[t], exposure[p]),
              "same fitted prefix has inconsistent winner change or exposure")
    for a, b, flip in zip(before, actual["hits"], changed, strict=True):
        _need(not (a or b) or flip == (a != b), "winner change contradicts hit status")
    margins = list(zip(parent["margins"], actual["margins"], strict=True))
    return dict(actual=_grade(before, actual), forecast=_grade(before, forecast),
                changed=_ids(changed), wrong_to_wrong=_ids(
                    c and not a and not b for a, b, c in zip(before, actual["hits"], changed, strict=True)),
                margin_up=_ids(b > a for a, b in margins), margin_down=_ids(b < a for a, b in margins),
                hit_disagreements=_ids(a != b for a, b in zip(
                    actual["hits"], forecast["hits"], strict=True)),
                tie_disagreements=_ids(a != b for a, b in zip(
                    actual["ties"], forecast["ties"], strict=True)))


def _job(job, index):
    _fields(job, ("id", "conflicts", "parent", "writes"))
    _need(job["id"] == f"j{index:03d}", "expected consecutive ordered job IDs")
    parent, writes = job["parent"], job["writes"]
    _fields(parent, SIDES)
    for obs in parent.values():
        _observe(obs)
        _need(all(obs["hits"][3:]), "the parent must retain its own winners")
    conflicts = _conflicts(job["conflicts"], parent["fit"])
    _need(type(writes) is list and len(writes) == len(WRITES), "incomplete write menu")
    records = []
    for name, write in zip(WRITES, writes, strict=True):
        _fields(write, ("id", "status", "relative", "sides"))
        status, ratio, sides = write["status"], write["relative"], write["sides"]
        _need(write["id"] == name and status in _STATUSES, "wrong recipe order or status")
        _need((ratio is None) if status == "absent" else
              (_number(ratio) and ratio > 0 and (ratio <= CAP) == (status == "verified")),
              "status and actual change disagree")
        verified = status == "verified"
        _fields(sides, SIDES if verified else ())
        entry = dict(id=name, status=status, relative=ratio, fit=None, transfer=None,
                     joint=None, forecast_joint=None)
        if verified:
            for part in SIDES:
                entry[part] = _side(parent[part], sides[part], conflicts if part == "fit" else {})
            entry["joint"] = all(entry[part]["actual"]["success"] for part in SIDES)
            entry["forecast_joint"] = all(entry[part]["forecast"]["success"] for part in SIDES)
        records.append(entry)
    blocked = {t for t, _ in conflicts}
    initial = {}
    for part in SIDES:
        obs = parent[part]
        initial[part] = dict(target_hits=[key for i, key in enumerate(TARGETS) if obs["hits"][i]],
                             ties=_ids(obs["ties"]),
                             unblocked_misses=[key for i, key in enumerate(TARGETS) if not obs["hits"][i]
                                               and (part != "fit" or i not in blocked)])
    return dict(id=job["id"], conflicts=[p.copy() for p in job["conflicts"]],
                parent=initial, writes=records)


def _group(items, group):
    def count(key, section=None):
        return sum(label in (r[section] if section else r)[key] for r in items for label in group)

    n = len(group) * len(items)
    gains = count("new", "actual")
    losses = count("lost", "actual") + count("protected_lost", "actual")
    after = count("hits", "actual")
    up, down = count("margin_up"), count("margin_down")
    return dict(n=n, before_hits=after - gains + losses, after_hits=after,
                retained=after - gains, gains=gains, losses=losses, net=gains - losses,
                winner_changes=count("changed"), wrong_to_wrong=count("wrong_to_wrong"),
                margin_up=up, margin_down=down, margin_same=n - up - down,
                ties=count("ties", "actual"), forecast_hits=count("hits", "forecast"),
                hit_disagreements=count("hit_disagreements"), tie_disagreements=count("tie_disagreements"))


def _screen(truth, forecast):
    pairs = list(zip(truth, forecast, strict=True))
    return dict(n=len(pairs), true_positive=pairs.count((True, True)),
                true_negative=pairs.count((False, False)), false_safe=pairs.count((True, False)),
                false_alarm=pairs.count((False, True)))


def _endpoint(items, part):
    parts = SIDES if part == "joint" else (part,)

    def flags(section, key):
        combine = all if key == "success" else any
        return [combine(r[p][section][key] for p in parts) for r in items]

    harm, collateral = flags("actual", "harm"), flags("actual", "collateral")
    result = dict(n=len(items), success=sum(flags("actual", "success")),
                  forecast_success=sum(flags("forecast", "success")),
                  harm=sum(harm), collateral=sum(collateral),
                  harm_screen=_screen(harm, flags("forecast", "harm")),
                  protected_screen=_screen(collateral, flags("forecast", "collateral")))
    if part != "joint":
        sides = [item[part] for item in items]
        result.update(targets=_group(sides, TARGETS), protected=_group(sides, PROTECTED))
    return result


def _summary(entries):
    statuses = {s: sum(r["status"] == s for r in entries) for s in _STATUSES}
    items = [r for r in entries if r["status"] == "verified"]
    return dict(n=len(entries), attempted=len(entries) - statuses["absent"], evaluated=len(items),
                statuses=statuses, **{p: _endpoint(items, p) for p in (*SIDES, "joint")})


def _outcome(write, endpoint):
    if write["status"] != "verified":
        return False
    if endpoint == "joint":
        return write["joint"]
    return write[endpoint]["actual"]["success"]


def _paired(triples, endpoint):
    wins, losses, ties = [], [], []
    for key, a, b in triples:
        left, right = _outcome(a, endpoint), _outcome(b, endpoint)
        (ties if left == right else wins if left else losses).append(key)
    return dict(n=len(triples), wins=len(wins), losses=len(losses), ties=len(ties),
                win_ids=wins, loss_ids=losses, tie_ids=ties)


def score(display):
    """Reconcile a complete ordered menu and return JSON-safe counts and ID lists.

    Input jobs are j000 onward. Each observation orders T1–T3, then P1–P5.
    Positive margins imply unique hits. A zero margin requires a tied top.
    Negative margins imply misses even when other tokens tie. Fit conflicts
    name identical prefixes, with tolerance 1e-6 on repeated numerical readings.

    Every recipe slot contributes to n. Attempted excludes absent proposals.
    Evaluated counts verified replays only. Its endpoint denominators exclude
    unavailable scores, including over-cap attempts. A side succeeds with two
    or more new hits and no losses. Joint requires both sides. Harm includes
    target or protected loss. Collateral counts only protected loss. Joint
    harm is the union across sides. A false-safe forecast misses actual harm.

    Against span, unavailable slots count as unsuccessful in the full paired
    census. Both-evaluated comparisons are separate. No inference about raw
    logit drift follows from changes in winner, margin or tied status.
    """
    _fields(display, ("jobs",))
    jobs = display["jobs"]
    _need(type(jobs) is list and 1 <= len(jobs) <= 12, "expected 1 to 12 complete jobs")
    rows = [_job(job, i) for i, job in enumerate(jobs)]
    all_slots = [w for row in rows for w in row["writes"]]
    policies = {}
    span = WRITES.index("span")
    for index, name in enumerate(WRITES):
        triples = [(r["id"], r["writes"][index], r["writes"][span]) for r in rows]
        both = [(k, a, b) for k, a, b in triples if a["status"] == b["status"] == "verified"]
        result = _summary([a for _, a, _ in triples])
        result["vs_span"] = {p: dict(_paired(triples, p), both_evaluated=_paired(both, p))
                             for p in (*SIDES, "joint")}
        policies[name] = result
    return dict(format="wsp.write-score.v1", jobs=len(rows), slots=len(all_slots),
                counts=_summary(all_slots), policies=policies, rows=rows)
