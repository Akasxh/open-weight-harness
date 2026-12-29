"""Paired activation interventions at a single boundary with a fixed readout."""
from __future__ import annotations

from math import exp, fsum
import re

from .evidence import factorial
from .record import tally

_SITES = ("A", "B", "AB")
_SLUG = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_ARMS = {
    "base_rows": 2, "identity_rows": 2, "restore_rows": 3, "noise_rows": 3,
    "restore_controls": 3, "noise_controls": 3, "recheck_rows": 2,
}


def sample():
    """Small nonlinear example with separately aligned discovery and transfer pairs."""
    def case(key, split, template, clean, corrupt):
        return dict(id=key, split=split, template=template, clean=clean, corrupt=corrupt,
                    target=0, foil=1)

    return {
        "sites": {"A": [0], "B": [1], "control": [2, 3]},
        "suffix": {
            "kind": "relu",
            "hidden": {"weight": [[1, 1, 0, 0], [0, 0, 1, -1]], "bias": [-1, 0]},
            "output": {"weight": [[2, 0], [0, 0], [0, 0.1]], "bias": [-0.5, 0, -1]},
        },
        "cases": [
            case("d1", "discovery", "balanced", [1, 1, 1, 0], [0, 0, 0, 1]),
            case("d2", "discovery", "balanced", [0.8, 0.8, 0, 1], [0, 0, 1, 0]),
            case("t1", "transfer", "left", [0.9, 0.7, 1, 0], [0.1, 0, 0, 1]),
            case("t2", "transfer", "right", [0.7, 1, 0, 1], [0, 0.1, 1, 0]),
        ],
    }


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _fields(obj, keys):
    _require(type(obj) is dict and obj.keys() == set(keys.split()),
             "expected exactly these fields in patch input or reply " + keys)


def _vector(x, size):
    _require(type(x) is list and len(x) == size and all(
        type(v) in (int, float) and -1_000_000 <= v <= 1_000_000 for v in x
    ), f"expected {size} numbers in [-1000000, 1000000]")


def _layer(layer, width, minimum, maximum):
    _fields(layer, "weight bias")
    rows = layer["weight"]
    _require(type(rows) is list and minimum <= len(rows) <= maximum,
             f"expected {minimum} to {maximum} weight rows")
    _vector(layer["bias"], len(rows))
    for row in rows:
        _vector(row, width)
    return len(rows)


def _cost(spec, count):
    suffix = spec["suffix"]
    layers = [suffix["output"]]
    if suffix["kind"] == "relu":
        layers.append(suffix["hidden"])
    weights = sum(len(layer["weight"]) * len(layer["weight"][0]) for layer in layers)
    rows = {name: n * count for name, n in _ARMS.items()}
    return dict(**rows, multiply_adds=sum(rows.values()) * weights)


def validate(spec):
    """Bound all arms, including identity interventions and endpoint rechecks."""
    _fields(spec, "sites suffix cases")
    cases = spec["cases"]
    _require(type(cases) is list and 2 <= len(cases) <= 64, "expected 2 to 64 cases")
    _fields(cases[0], "id template split clean corrupt target foil")
    first = cases[0]["clean"]
    _require(type(first) is list and 4 <= len(first) <= 512, "expected 4 to 512 features")
    width = len(first)
    sites = spec["sites"]
    _fields(sites, "A B control")
    seen = set()
    for name in ("A", "B", "control"):
        indices = sites[name]
        _require(type(indices) is list and 0 < len(indices) <= width, "expected feature indices")
        for index in indices:
            _require(type(index) is int and 0 <= index < width and index not in seen,
                     "use distinct, disjoint, in-range feature indices")
            seen.add(index)
    _require(len(sites["control"]) == len(sites["A"]) + len(sites["B"]),
             "control width must match A and B together")

    suffix = spec["suffix"]
    _require(type(suffix) is dict and suffix.get("kind") in ("linear", "relu"),
             "expected a linear or relu suffix")
    hidden = suffix["kind"] == "relu"
    _fields(suffix, "kind hidden output" if hidden else "kind output")
    inputs = _layer(suffix["hidden"], width, 1, 128) if hidden else width
    outputs = _layer(suffix["output"], inputs, 2, 64)

    ids = set()
    pair_splits = {}
    templates = {"discovery": set(), "transfer": set()}
    for case in cases:
        _fields(case, "id template split clean corrupt target foil")
        for key in ("id", "template"):
            name = case[key]
            _require(type(name) is str and _SLUG.fullmatch(name)
                     and name not in ("prototype", "constructor"), "use short IDs and templates")
        _require(case["id"] not in ids, "case IDs must be unique")
        ids.add(case["id"])
        split = case["split"]
        _require(type(split) is str and split in templates, "use discovery or transfer")
        templates[split].add(case["template"])
        for key in ("target", "foil"):
            _require(type(case[key]) is int and 0 <= case[key] < outputs, "invalid class index")
        _require(case["target"] != case["foil"], "target and foil must be different")
        _vector(case["clean"], width)
        _vector(case["corrupt"], width)
        # Swapping endpoints and labels reuses the same two-way intervention.
        pair = frozenset((tuple(case["clean"]), tuple(case["corrupt"])))
        previous = pair_splits.get(pair)
        _require(previous in (None, split), "repeated activation pair across discovery and transfer")
        _require(previous is None, "repeated activation pair within a split")
        pair_splits[pair] = split
    _require(all(templates.values()) and templates["discovery"].isdisjoint(templates["transfer"]),
             "discovery and transfer need nonempty, disjoint template sets")
    return dict(turns=1, **_cost(spec, len(cases)))


def _dense(x, layer):
    return [fsum(w * v for w, v in zip(row, x)) + b
            for row, b in zip(layer["weight"], layer["bias"])]


def _measure(x, suffix, case):
    if suffix["kind"] == "relu":
        x = [max(0.0, h) for h in _dense(x, suffix["hidden"])]
    logits = _dense(x, suffix["output"])
    target, foil = case["target"], case["foil"]
    peak = max(logits)
    top = [i for i, value in enumerate(logits) if value == peak]
    gap = logits[target] - max(v for i, v in enumerate(logits) if i != target)
    return dict(logits=logits, margin=logits[target] - logits[foil], target_gap=gap,
                p_target=exp(logits[target] - peak) / fsum(exp(v - peak) for v in logits),
                hit=gap > 0, top_tie=len(top) > 1, winner=top[0] if len(top) == 1 else None)


def _patch(recipient, donor, features):
    mixed = recipient.copy()
    for index in features:
        mixed[index] = donor[index]
    return mixed


def _arms(sites):
    cut = len(sites["A"])
    controls = sites["control"]
    return {"A": (sites["A"], controls[:cut]), "B": (sites["B"], controls[cut:]),
            "AB": (sites["A"] + sites["B"], controls)}


def _effect(case, clean, corrupt, restore, noise, control_restore, control_noise, indices, control):
    # Damage has a positive sign for decreases. Interactions below use raw margins.
    r = restore["margin"] - corrupt["margin"]
    d = clean["margin"] - noise["margin"]
    rc = control_restore["margin"] - corrupt["margin"]
    dc = clean["margin"] - control_noise["margin"]
    foil = case["foil"]
    changed = [case["clean"][i] != case["corrupt"][i] for i in control]
    specific = control_restore["winner"] == foil and control_noise["hit"]
    passes = (clean["hit"] and corrupt["winner"] == foil and clean["p_target"] > corrupt["p_target"]
              and restore["hit"] and noise["winner"] == foil and specific and all(changed)
              and r > max(0, rc) and d > max(0, dc)
              and restore["p_target"] > corrupt["p_target"] and noise["p_target"] < clean["p_target"])
    return dict(R=r, D=d, control_R=rc, control_D=dc, passes=passes,
                changed=sum(case["clean"][i] != case["corrupt"][i] for i in indices),
                control_changed=sum(changed))


def _row(case, suffix, arms):
    c, k = case["clean"], case["corrupt"]
    clean, corrupt = _measure(c, suffix, case), _measure(k, suffix, case)
    identity = {}
    for label, x, base in (("clean", c, clean), ("corrupt", k, corrupt)):
        identity[label] = _measure(_patch(x, x, arms["AB"][0]), suffix, case)
        _require(identity[label] == base, "identity patch changed the output")

    restore, noise, effects = {}, {}, {}
    for site in _SITES:
        indices, control = arms[site]
        matched = "control_" + site
        for name, selected in ((site, indices), (matched, control)):
            restore[name] = _measure(_patch(k, c, selected), suffix, case)
            noise[name] = _measure(_patch(c, k, selected), suffix, case)
        effects[site] = _effect(case, clean, corrupt, restore[site], noise[site],
                                restore[matched], noise[matched], indices, control)
    _require(_measure(c, suffix, case) == clean and _measure(k, suffix, case) == corrupt,
             "unpatched endpoints changed after the interventions")
    return dict(id=case["id"], template=case["template"], target=case["target"], foil=case["foil"],
                clean=clean, corrupt=corrupt, identity=identity, rechecked=True,
                contrast=clean["margin"] - corrupt["margin"], restore=restore, noise=noise,
                effects=effects)


def _pairs(rows, direction, site):
    base = "corrupt" if direction == "restore" else "clean"
    return [dict(id=row["id"], group=row["template"], before=row[base]["hit"],
                 after=row[direction][site]["hit"]) for row in rows]


def _factorial(rows, direction, groups):
    base = "corrupt" if direction == "restore" else "clean"
    arms = [[row[base] for row in rows]] + [[row[direction][site] for row in rows] for site in _SITES]

    def maps(field):
        return [{row["id"]: scores[field] for row, scores in zip(rows, arm)} for arm in arms]

    return factorial(groups, *maps("hit"), margins=maps("margin"))


def _summary(rows, site, groups):
    effects = [row["effects"][site] for row in rows]
    total = sum(v["passes"] for v in effects)
    templates = {}
    for row, effect in zip(rows, effects):
        counts = templates.setdefault(row["template"], {"n": 0, "passes": 0})
        counts["n"] += 1
        counts["passes"] += effect["passes"]
    rates = [(total - v["passes"]) / (len(rows) - v["n"]) for v in templates.values()
             if v["n"] < len(rows)]
    means = {name: fsum(e[name] for e in effects) / len(rows)
             for name in ("R", "D", "control_R", "control_D")}

    def counts(name):
        return {direction: tally(_pairs(rows, direction, name), groups)["total"]
                for direction in ("restore", "noise")}

    return dict(n=len(rows), passes=total, means=means, hits=counts(site),
                control_hits=counts("control_" + site), by_template=templates,
                leave_one_template_out_range=[min(rates), max(rates)] if rates else None)


def _panel(spec, ctx, split, arms):
    cases = [case for case in spec["cases"] if case["split"] == split]
    ctx.charge(**_cost(spec, len(cases)))
    rows = [_row(case, spec["suffix"], arms) for case in cases]
    groups = {case["id"]: case["template"] for case in cases}
    return dict(rows=rows, sites={s: _summary(rows, s, groups) for s in _SITES},
                factorial={d: _factorial(rows, d, groups) for d in ("restore", "noise")})


def _packet(discovery, arms, kind):
    # Keep transfer IDs, activations, outcomes and the deterministic choice out of this view.
    rows = []
    for row in discovery["rows"]:
        item = {k: row[k] for k in ("id", "template", "target", "foil", "contrast")}
        item["effects"] = {s: row["effects"][s].copy() for s in _SITES}
        item["interaction"] = {d: discovery["factorial"][d]["interaction"][row["id"]]
                               for d in ("restore", "noise")}

        def view(m):
            return [m["margin"], m["target_gap"], m["p_target"], m["winner"], m["top_tie"]]

        item["clean"], item["corrupt"] = view(row["clean"]), view(row["corrupt"])
        for direction in ("restore", "noise"):
            item[direction] = {name: view(m) for name, m in row[direction].items()}
        rows.append(item)
    return {
        "stage": "discovery",
        "instructions": (
            "Choose one site for a two-way target and foil reversal or abstain. "
            "A pass requires strict clean and corrupt target and foil wins respectively, "
            "reversed by the patch in both directions. Matched controls must change all "
            "selected values and retain the original winners. R and D must each exceed "
            "zero and their control. Target probability must favor clean over corrupt, "
            "rise on restoration and fall on noising. Every discovery and transfer pair must pass."
        ),
        "actions": [dict(op="nominate", site=s) for s in _SITES] + [dict(op="abstain")],
        "cost": "One turn. A nomination runs all 18 suffix evaluations per transfer pair.",
        "suffix": kind,
        "widths": {s: len(arms[s][0]) for s in _SITES},
        "columns": ["target_minus_foil", "target_minus_best_other", "p_target", "winner", "top_tie"],
        "effects": "R = restored minus corrupt margin. D = clean minus noised margin. "
                   "Interaction uses raw margins AB - A - B + base. Linear R and D are redundant.",
        "rows": rows,
    }


def _decision(discovery, transfer, site):
    total = len(transfer["rows"])
    count = transfer["sites"][site]["passes"]
    summary = f"{site} passed the two-way check on {count} of {total} transfer pairs."
    if count == total and discovery["sites"][site]["passes"] == len(discovery["rows"]):
        return ("supported", summary, "Repeat on new templates with a second unrelated control "
                "and verify the same substitutions in the original model.")
    if all(row["clean"]["hit"] and row["corrupt"]["winner"] == row["foil"]
           and row["clean"]["p_target"] > row["corrupt"]["p_target"]
           and row["effects"][site]["R"] <= 0 and row["effects"][site]["D"] <= 0
           for row in transfer["rows"]):
        return ("refuted", summary + " Neither margin moved as predicted on any transfer pair.",
                "Check donor alignment at the chosen boundary before testing an earlier site.")
    return ("inconclusive", summary + " The complete panel did not pass.",
            "Inspect one-way effects, top ties, control changes and third-class wins by ID "
            "before collecting new templates.")


def execute(spec, ctx):
    validate(spec)
    arms = _arms(spec["sites"])
    discovery = _panel(spec, ctx, "discovery", arms)
    counts = {s: discovery["sites"][s]["passes"] for s in _SITES}
    ranking = sorted(_SITES, key=lambda s: (-counts[s], len(arms[s][0])))
    singleton = next(s for s in ranking if s != "AB")
    default = (dict(op="nominate", site=ranking[0])
               if counts[ranking[0]] == len(discovery["rows"]) else dict(op="abstain"))
    ctx.event("Discovery pairs checked", "Each group and its matched control ran in both directions.",
              metrics=counts)
    reply = ctx.ask(_packet(discovery, arms, spec["suffix"]["kind"]), default=default.copy())
    result = dict(discovery=discovery, baseline=default, strongest_single=singleton,
                  linear_dependence=spec["suffix"]["kind"] == "linear")
    if type(reply) is dict and reply == {"op": "abstain"}:
        return dict(**result, verdict="abstained", nomination=None, transfer=None,
                    summary="No site nominated. Transfer pairs remain unscored.",
                    next="Check the clean and corrupt contrast and exchange distinct control "
                         "values on a fresh discovery panel.")
    _fields(reply, "op site")
    _require(type(reply["op"]) is str and reply["op"] == "nominate"
             and type(reply["site"]) is str and reply["site"] in _SITES,
             "nominate A, B or AB, or abstain")
    site = reply["site"]
    transfer = _panel(spec, ctx, "transfer", arms)
    for direction, title in (("restore", "Restoration from clean"), ("noise", "Noising from corrupt")):
        ctx.event(title, "Strict target wins before and after the nominated intervention on transfer.",
                  metrics={"passes": transfer["sites"][site]["passes"]},
                  pairs=_pairs(transfer["rows"], direction, site))
    verdict, summary, follow = _decision(discovery, transfer, site)
    comparison = [dict(id=row["id"], group=row["template"],
                       before=row["effects"][singleton]["passes"], after=row["effects"][site]["passes"])
                  for row in transfer["rows"]]
    groups = {case["id"]: case["template"] for case in spec["cases"] if case["split"] == "transfer"}
    return dict(**result, verdict=verdict, summary=summary, next=follow, nomination=site,
                transfer=transfer, against_single=tally(comparison, groups))
