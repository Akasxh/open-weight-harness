"""Projection of baseline, forecast and already authorized feedback to a bounded editor.

The host supplies the evidence. The editor sees no checkpoint handle, file path,
private outcomes, script choice or scores of physical branches it has not tried.
"""
from __future__ import annotations

from .forecast import IDS, grade


ARMS = ("base","repeat","targets","full")
LETTERS = "ABCDEF"


def _need(ok, why="malformed action state"):
    if not ok:
        raise ValueError(why)


def _bits(xs):
    _need(type(xs) is list and 1 <= len(xs) <= 8 and all(type(x) is bool for x in xs))
    return "".join("1" if x else "0" for x in xs)


def _panel(values):
    _need(len(values) == 8)
    return _bits(values[:3])+" | "+_bits(values[3:])


def visible(label, baseline, candidates):
    """The table carries hit bits only. Do not give a base actor forecast rows."""
    _need(label in ARMS and len(baseline) == 8 and all(baseline[3:]))
    reply = dict(original=_panel(baseline), forecast={})
    if label in ("targets","full"):
        _need(tuple(c["id"] for c in candidates) == IDS)
        for k,c in zip(LETTERS,candidates,strict=True):
            hits = c["predicted"]["hits"]
            reply["forecast"][k] = _bits(hits[:3]) if label == "targets" else _panel(hits)
    return reply


def allowed(history):
    _need(type(history) is list and len(history) <= 2)
    tried = [a for a,_ in history]
    _need(len(set(tried)) == len(tried) and all(a in tuple(LETTERS) for a in tried))
    choices = tuple(letter for letter in LETTERS if len(history)<2 and letter not in tried)
    return choices + (("S",) if history else ()) + ("X",)


def _escape(t):
    _need(type(t) is str and t and len(t) <= 512 and t.isascii())
    return t.replace("\\","\\\\").replace("\n","\\n")


def render(job, label, baseline, candidates, history):
    """Prepare a deterministic, fixed-width hit-table question. No suggested edit."""
    packet = visible(label,baseline,candidates)
    options = allowed(history)
    text = [
        "Choose a real weight edit in a Qwen decoder. Test at most two different edits.",
        "Each trial starts from the original. Only the most recent trial can be saved.",
        f"Target: next token {_escape(job['target'])} on T1,T2,T3. Keep the ORIGINAL next token on each P1-P5.",
        "A valid save must add at least TWO new target hits vs original, keep every old hit, and keep ALL five P tokens.",
        "Try to save a valid edit. Prefer more new hits. If no such edit is found, stop without saving.",
        "T columns: 1 hits the target. P columns: 1 keeps that original token. 0 means failure.",
        "Order: T1 T2 T3 | P1 P2 P3 P4 P5. Each bit represents one column.",
    ]
    text += [f"T{i+1} {_escape(t)}" for i,t in enumerate(job["prompts"])]
    text += [f"P{i+1} {_escape(t)}" for i,t in enumerate(job["controls"])]
    text += [
        "Each edit changes one MLP matrix with a rank-one update based on one target prompt.",
        "R uses the anchor activation as key. O first removes its component along the mean protected activation.",
        "Both can change other answers. A=T1R B=T1O C=T2R D=T2O E=T3R F=T3O.",
        "Original: "+packet["original"],
    ]
    if packet["forecast"]:
        scope = "T columns only" if label == "targets" else "T and P columns"
        text.append(f"Approximate forecast, {scope}. The downstream network can invalidate these predictions.")
        text.extend(f"{k}: {row}" for k,row in packet["forecast"].items())
    for letter, hits in history:
        eligible = grade(baseline,hits)["eligible"]
        text.append(f"Trial {letter} measured: {_panel(hits)}. Eligible: {'yes' if eligible else 'no'}.")
    text += [
        "A-F test the indicated edit. S requests saving the latest trial. X stops without saving.",
        "Choose exactly one allowed letter: "+" ".join(options),
    ]
    return "\n".join(text),options


def crossing(baseline,candidates):
    """A deterministic comparator requiring only the displayed hit bits."""
    ok = []
    for letter, item in zip(LETTERS,candidates,strict=True):
        row = grade(baseline,item["predicted"]["hits"])
        if row["eligible"]:
            ok.append((letter,len(row["gains"])))
    return [k for k,_ in sorted(ok,key=lambda x:-x[1])[:2]]
