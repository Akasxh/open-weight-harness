"""Read-only replay of a completed local classifier session."""

from hashlib import sha256

import numpy as np

from .host import _FORMAT, _OPS, _SITE, _Session, _limits, _load, _metadata, _read, _require
from .record import canonical, inspect_run, parse


class _Replay:
    """Match all deterministic event fields, including charges and rejected turns."""

    def __init__(self, run):
        self.id, self.head = run["id"], run["head"]
        self.events = iter(run["events"])

    def emit(self, action, title, note="", *, cost=None, pairs=None, expected=None, **kw):
        actual = next(self.events, None)
        _require(actual is not None, "missing host event")
        wanted = dict(step=actual["step"], at=actual["at"], action=action, title=title,
                      note=note, cost=cost or {}, pairs=pairs or [], changes=[], plots=[],
                      metrics={}, tags={})
        wanted.update(kw)
        _require(canonical(actual) == canonical(wanted), "host replay differs from display")


def _recount(session, actions):
    """Independently count successful calls, target gains and individual vetoes."""
    task = session.task
    valid = sum(a.get("op") == "try" for a in actions)
    attempted = sum(a.get("op", a.get("rejected")) == "try" for a in actions)
    saved = session.decision == "saved"
    rows = len(task.groups) * (1 + valid + int(saved))
    cost = dict(turns=len(actions), tries=min(attempted, session.limits["tries"]),
                invalid_turns=sum("rejected" in a for a in actions),
                logical_rows=rows, started_rows=rows, completed_rows=rows, failed_rows=0)
    _require(dict(session.cost) == cost, "replay costs disagree")
    delta = 0
    losses = []
    for i, group in task.groups.items():
        before = session.base.predictions[i] == task.labels[i]
        after = session.current.predictions[i] == task.labels[i]
        if group == "target":
            delta += int(after) - int(before)
        elif before and not after:
            losses.append(i)
    changes = np.count_nonzero(session.work[_SITE] != task.weight)
    _require(changes <= session.limits["cells"], "cumulative sparse limit exceeded")
    if session.decision != "abstained":
        _require(saved == (delta > 0 and not losses), "export decision failed recount")
    return cost


def verify(file, out, root):
    raw = _read(out / "receipt.json")
    receipt = parse(raw)
    _require(type(receipt) is dict and receipt.get("format") == _FORMAT
             and raw == canonical(receipt) + b"\n", "invalid host receipt")
    limits = receipt.get("limits")
    _require(type(limits) is dict and limits.keys() == {"tries", "turns", "cells"},
             "invalid receipt limits")
    limits = _limits(**limits)
    actions = receipt.get("actions")
    _require(type(actions) is list and 1 <= len(actions) <= limits["turns"], "invalid turn log")
    task = _load(file)
    _require(receipt.get("task") == task.digest, "different task file")
    scripted = receipt.get("scripted")
    meta = _metadata(scripted)
    run = inspect_run(root, receipt.get("id"))
    _require(run["status"] == "completed" and run["head"] == receipt.get("head")
             and all(run[k] == v for k, v in meta.items()), "unverified host stream")
    files = {}
    for name in ("head.npz", "patch.npz"):
        path = out / name
        if receipt.get("decision") == "saved":
            files[name] = sha256(_read(path)).hexdigest()
        else:
            _require(not path.exists() and not path.is_symlink(), "unexpected export")
    _require(files == receipt.get("files"), "output file digest mismatch")

    observer = _Replay(run)
    host = _Session(task, limits, observer, out, scripted=scripted, replay=True)
    host.start()
    for item in actions:
        _require(type(item) is dict and not host.decision, "invalid action sequence")
        if item.keys() == {"rejected"}:
            op = item["rejected"]
            _require(type(op) is str and op in _OPS | {"invalid"}, "invalid rejection")
            # A rejection stores only its operation. Reproduce the charge, never raw input.
            request = {"op": op}
        else:
            _require("head" not in item, "unexpected revision in replay")
            request = dict(item, head=observer.head)
        host.step(request)
    _require(host.decision and next(observer.events, None) is None
             and canonical(host.receipt()) + b"\n" == raw, "receipt failed replay")
    cost = _recount(host, actions)
    return dict(status="verified", id=observer.id, head=observer.head, decision=host.decision,
                base=host.work.base_digest, current=host.work.digest, files=files, cost=cost,
                replay_rows=cost["completed_rows"], counts=host.report(host.current)["counts"])
