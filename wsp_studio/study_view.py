"""Render measured comparisons, never actor free text or private prompts."""
from __future__ import annotations


def action_text(reply):
    op = reply["op"]
    if op == "try":
        edit = reply["edit"]
        text = "Feature {feature}, class {class}. Replace the original value with {value}.".format(**edit)
        return "Try a weight replacement", text if len(text) <= 300 else "Numeric edit outside display limits."
    if op == "commit":
        return f"Commit trial {reply['trial']}", "Lock the choice before checking the remaining cases."
    if op == "abstain":
        return "Abstain", "No candidate selected."
    label, field = {"choose": ("Readout", "name"), "predict": ("Prediction", "sign"),
                    "nominate": ("Site", "site"), "test": ("Control", "arm")}[op]
    return f"{label} · {reply[field]}", "Decision recorded before evaluation."


def _map(title, columns, rows):
    # The viewer supports at most 64 entries on each axis. Paginate without dropping rows.
    labels = list(rows)
    return [dict(title=title + (f" · {i+1}–{min(i+64,len(rows))}" if len(rows) > 64 else ""),
                 x=columns, y=labels[i:i+64], z=[rows[k] for k in labels[i:i+64]])
            for i in range(0, len(labels), 64)]


def _repair(r):
    arms = [r, r["one_shot"], r["baseline"]]
    margins = [{e["id"]: e["after_margin"] for e in a["effects"]} for a in arms]
    rows = {e["id"]: [e["before_margin"], *(m[e["id"]] for m in margins)] for e in r["effects"]}
    match = ("passed" if r["one_shot"]["success"] else "did not pass")
    choice = f"Trial {r['committed']}" if r["committed"] else "No change"
    note = f"{choice}. The one-shot proposal {match} the same checks without trial feedback."
    return note, dict(
        tags={"comparison": "Original to final decision"}, pairs=r["pairs"],
        metrics={"Lost controls": r["protected_losses"], "Trials": len(r["trials"]),
                 "One-shot success": int(r["one_shot"]["success"]),
                 "Search success": int(r["baseline"]["success"])},
        plots=_map("Gold margin by case", ["Original", "Choice", "One-shot", "Search"], rows))


def _patch(r):
    site = r["nomination"]
    single = r["strongest_single"]
    rows = r["transfer"]["rows"]
    effects = {row["id"]: row["effects"][site] for row in rows}
    pairs = [dict(id=row["id"], group=row["template"],
                  before=row["effects"][single]["passes"], after=effects[row["id"]]["passes"])
             for row in rows]
    return (f"Before shows two-way passes for site {single}, the best single on discovery. "
            f"After shows passes for {site} on the same transfer pairs."), dict(
        tags={"comparison": f"Two-way pass · {single} to {site}"}, pairs=pairs,
        plots=_map("Target–foil effects on transfer", ["Restore", "Control R", "Damage", "Control D"],
                   {k: [v["R"], v["control_R"], v["D"], v["control_D"]] for k, v in effects.items()}))


def _heads(r):
    rows = {}
    for case in r["report"]["cases"]:
        a = case["arms"]
        rows[case["id"]] = [a[k]["drop"] for k in ("original", "source", "control")] + [case["did"]]
    counts = r["report"]["summary"]
    return "Case counts use exact signs. The forecast tolerance applies only to the mean.", dict(
        metrics={"Positive": counts["positive"], "Zero": counts["zero"],
                 "Negative": counts["negative"]},
        plots=_map("Head effect on target log probability (nats)",
                   ["Original", "Source", "Control", "Control − source"], rows))


def _unlearn(r):
    arm = r["selected"]
    pairs, rows = [], {}
    for i, row in enumerate(r["cases"], 1):
        a = row["arms"]
        key = f"r{i:03d}"
        pairs.append(dict(id=key, group=row["group"], before=a["fresh"]["hit"], after=a[arm]["hit"]))
        rows[key] = [a[k]["margin"] for k in ("parent", "fresh", arm)]
    return (f"Before is the full retained-only refit. After is {arm}. "
            "Case numbers follow input order."), dict(
        tags={"comparison": f"Refit to {arm}"}, pairs=pairs,
        metrics={"Protected losses vs original": len(r["arms"][arm]["protected_losses"]),
                 "Distinct utility probes": len(r["distinct_utility_ids"])},
        plots=_map("Gold margin after removal", ["Original", "Refit", arm], rows))


def _pythia(r):
    rows, pairs = {}, []
    for key in ("request", "transfer", "calibration-1", "calibration-2", "neighbor", "unrelated"):
        a, b = r["before"][key], r["after"][key]
        rows[key] = [a["margin"], b["margin"], r["constant_offset"]["scores"][key]["margin"]]
        pairs.append(dict(id=key, group="target" if key in ("request", "transfer") else "control",
                          before=a["hit"], after=b["hit"]))
    return "A control hit means the original winner stayed first. Score changes can still occur.", dict(
        tags={"comparison": "Original to selected readout"}, pairs=pairs,
        plots=_map("Wanted token margin", ["Original", "Selected", "Offset"], rows))


def outcome(name, result):
    """Keep the final comparison anchored to the chosen action, even after a baseline event."""
    title = result["verdict"].capitalize()
    note, details = "", {}
    if name == "repair":
        note, details = _repair(result)
    elif name == "patch" and result.get("transfer"):
        note, details = _patch(result)
    elif name == "unlearn" and "cases" in result:
        note, details = _unlearn(result)
    elif name == "pythia" and "after" in result:
        note, details = _pythia(result)
    elif name == "heads" and "report" in result:
        note, details = _heads(result)
    return title, "\n".join(filter(None, (result["summary"], note, result["next"]))), details
