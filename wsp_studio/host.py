"""One local, bounded JSONL session for editing a fixed-feature classifier."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import math
import os
from pathlib import Path
import stat
import sys

import numpy as np

from .evidence import predictions
from .record import Run, canonical, parse
from .tensors import Patch, Weights, change, delta_heatmap

_SITE = "readout.weight"
_LINE = 65536
_FORMAT = "wsp.host.v1"
_META = dict(task="host", title="Edit a classifier head", model="Linear classifier",
             actor="Local JSON client", kind="Host-scored",
             goal="Improve target hits without losing any correct protected row.")
_OPS = {"inspect", "try", "retain", "rollback", "finish", "abstain"}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _metadata(scripted):
    _require(type(scripted) is bool, "scripted must be a boolean")
    return dict(_META, actor="Scripted tutorial · No model calls") if scripted else _META


def _integer(x, start, stop):
    return type(x) is int and start <= x <= stop


def _number(x):
    return ((type(x) is float and math.isfinite(x))
            or _integer(x, -(2**53 - 1), 2**53 - 1))


def _limits(tries, turns, cells):
    _require(_integer(tries, 1, 16) and _integer(turns, 1, 96) and _integer(cells, 1, 64),
             "require 1–16 tries, 1–96 turns and 1–64 cells")
    return dict(tries=tries, turns=turns, cells=cells)


def _new(path, obj):
    with open(path, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as f:
        f.write(canonical(obj) + b"\n")
        f.flush()
        os.fsync(f.fileno())


def _read(path, cap=4 << 20):
    path = Path(path)
    _require(stat.S_ISREG(path.lstat().st_mode), "expected a regular local file")
    with path.open("rb") as f:
        raw = f.read(cap + 1)
    _require(len(raw) <= cap, "file exceeds host size limit")
    return raw


def sample(file):
    """The two protected flips at weight 2 cancel in aggregate accuracy."""
    rows = [dict(id=i, group=g, x=x, y=y) for i, g, x, y in (
        ("t", "target", [1, 0], 1),
        ("p1", "protected", [2, -1], 0),
        ("p2", "protected", [3, -2], 1),
        ("p3", "protected", [0, 1], 1),
    )]
    _new(file, dict(version=1, weight=[[1, 0], [0, 1]], rows=rows))
    return dict(file=str(file), sha256=sha256(_read(file)).hexdigest(), rows=len(rows))


@dataclass
class _Task:
    digest: str
    weight: np.ndarray
    x: np.ndarray
    groups: dict
    labels: dict


def _load(file):
    raw = _read(file)
    obj = parse(raw.decode("utf-8"))
    _require(type(obj) is dict and obj.keys() == {"version", "weight", "rows"}
             and _integer(obj["version"], 1, 1), "expected a version 1 host task")
    w, rows = obj["weight"], obj["rows"]
    _require(type(w) is list and 1 <= len(w) <= 256 and type(w[0]) is list
             and 2 <= len(w[0]) <= 64 and all(type(r) is list and len(r) == len(w[0])
             and all(map(_number, r)) for r in w), "expected a finite D × C weight matrix")
    _require(type(rows) is list and 2 <= len(rows) <= 256, "expected 2–256 rows")
    groups, labels, features = {}, {}, []
    for r in rows:
        _require(type(r) is dict and r.keys() == {"id", "group", "x", "y"}, "bad task row")
        i, g, x, y = r["id"], r["group"], r["x"], r["y"]
        _require(type(i) is str and i.strip() and i.isprintable() and len(i) <= 96
                 and i not in groups and g in ("target", "protected"), "bad row ID or group")
        _require(type(x) is list and len(x) == len(w) and all(map(_number, x))
                 and _integer(y, 0, len(w[0]) - 1), "bad features or class")
        groups[i], labels[i] = g, y
        features.append(x)
    _require(len(set(groups.values())) == 2, "both target and protected rows are required")
    return _Task(sha256(raw).hexdigest(), np.array(w, dtype="<f8"),
                 np.array(features, dtype="<f8"), groups, labels)


@dataclass
class _Score:
    predictions: dict
    margins: list


def _score(task, weight):
    with np.errstate(over="raise", invalid="raise"):
        scores = task.x @ weight
        if not np.isfinite(scores).all():
            raise FloatingPointError("nonfinite score")
        choices = scores.argmax(axis=1).tolist()
        idx = (np.arange(len(scores)), list(task.labels.values()))
        gold = scores[idx]
        scores[idx] = -np.inf
        margins = gold - scores.max(axis=1)
        if not np.isfinite(margins).all():
            raise FloatingPointError("nonfinite margin")
    return _Score(dict(zip(task.groups, choices, strict=True)), margins.tolist())


def _gate(counts):
    target, protected = (counts["groups"][k] for k in ("target", "protected"))
    reasons = []
    if target["after_correct"] <= target["before_correct"]:
        reasons.append("no net target gain")
    if protected["lost"]:
        reasons.append("lost protected rows")
    if counts["total"]["invalid"]:
        reasons.append("ungraded rows")
    return reasons


def _artifacts(out, patch, working, *, save):
    """Replay the exported version and its inverse. Never trust a file name alone."""
    p, w = out / "patch.npz", out / "head.npz"
    if save:
        patch.save(p)
        working.save(w)
    loaded, result = Patch.load(p), Weights.load(w)
    _require(loaded.digest == patch.digest and result.digest == working.digest,
             "saved patch or head differs from the retained branch")
    result.revert(loaded)
    _require(result.digest == working.base_digest, "saved inverse missed the original")
    result.apply(loaded)
    _require(result.digest == working.digest, "saved patch failed replay")
    return result


class _Rejected(Exception):
    """A bounded agent error can be reported without exposing operator failures."""


def _accept(ok, message):
    if not ok:
        raise _Rejected(message)


def _edit_rows(edits, cap, features, classes, *, class_first=False):
    """Normalize one homogeneous request to the host's feature-first receipt format."""
    _accept(type(edits) is list and 1 <= len(edits) <= cap, "bad edit count")
    named = type(edits[0]) is dict
    rows = []
    for item in edits:
        if named:
            _accept(type(item) is dict and item.keys() == {"feature", "class", "value"},
                    "expected only feature, class and value in every edit")
            i, j, value = item["feature"], item["class"], item["value"]
        else:
            _accept(type(item) is list and len(item) == 3,
                    "use only named edits or only legacy triples")
            i, j, value = item
            if class_first:
                i, j = j, i
        _accept(_integer(i, 0, features - 1) and _integer(j, 0, classes - 1) and _number(value),
                "invalid coordinate or value")
        rows.append([i, j, value])
    return rows


class _Session:
    def __init__(self, task, limits, run, out, *, scripted=False, replay=False):
        self.task, self.limits, self.run = task, limits, run
        self.out, self.replay = out, replay
        self.scripted = scripted
        self.work = Weights({_SITE: task.weight})
        self.public = {k: f"row-{i:03d}" for i, k in enumerate(task.groups, 1)}
        self.inventory = {self.public[k]: g for k, g in task.groups.items()}
        self.actions, self.stack = [], []
        self.pending = self.decision = None
        self.cost = Counter(turns=0, tries=0, invalid_turns=0, logical_rows=0,
                            started_rows=0, completed_rows=0, failed_rows=0)

    def emit(self, action, title, note="", *, cost=None, pairs=None, **kw):
        self.cost.update(cost or {})
        safe = [dict(row, id=self.public[row["id"]]) for row in pairs] if pairs else []
        self.run.emit(action, title, note, cost=cost, pairs=safe,
                      expected=self.inventory if pairs else None, **kw)

    def score(self, role, *, exported=None):
        n = len(self.inventory)
        self.emit("inspect", "Score " + role, "Every public row is charged before evaluation.",
                  cost=dict(logical_rows=n, started_rows=n), tags={"state": self.work.digest})
        try:
            subject = self.work if exported is None else exported
            return _score(self.task, subject[_SITE])
        except FloatingPointError:
            self.emit("fail", "Invalid numerical result", cost=dict(failed_rows=n))
            raise

    def start(self):
        d, c = self.task.weight.shape
        n = len(self.inventory)
        self.emit("open", "Freeze head, assignments and limits",
                  "One classifier scores every row. The protected veto is per assignment.",
                  metrics=dict(features=d, classes=c, rows=n, **self.limits),
                  tags=dict(task=self.task.digest, base=self.work.digest))
        self.base = self.current = self.score("original head")
        report = self.report(self.base)
        self.emit("verify", "Establish the original predictions",
                  cost=dict(completed_rows=n), pairs=report["pairs"])
        return dict(features=d, classes=c, rows=n, limits=self.limits, counts=report["counts"])

    def report(self, score):
        p = predictions(self.task.groups, self.task.labels,
                        self.base.predictions, score.predictions)
        reasons = _gate(p["counts"])
        return dict(pairs=p["pairs"], counts=p["counts"], eligible=not reasons, reasons=reasons)

    def inspect(self, req):
        what, start, limit = req.get("what"), req.get("start", 0), req.get("limit", 8)
        _accept(req.keys() <= {"op", "what", "start", "limit"} and what in ("weights", "rows"),
                "inspect weights or rows")
        task = self.task
        size = len(task.weight) if what == "weights" else len(task.x)
        _accept(_integer(start, 0, size - 1) and _integer(limit, 1, 32), "bad page bounds")
        if what == "weights":
            items = self.work[_SITE][start:start + limit].tolist()
        else:
            items = [dict(id=k, group=task.groups[k], x=task.x[i].tolist(), y=task.labels[k],
                          prediction=self.current.predictions[k], margin=self.current.margins[i])
                     for i, k in enumerate(task.groups) if start <= i < start + limit]
        self.emit("inspect", "Read current " + what, metrics={"Rows displayed": len(items)})
        return dict(items=items, start=start, total=size)

    def propose(self, req):
        _accept(self.pending is None, "retain or roll back the pending result")
        _accept(req.keys() == {"op", "parent", "edits"} and req["parent"] == self.work.digest,
                "supply edits against the current parent")
        cap = self.limits["cells"]
        req["edits"] = _edit_rows(req["edits"], cap, *self.task.weight.shape)
        proposed = self.work[_SITE].copy()
        seen = set()
        for i, j, value in req["edits"]:
            _accept((i, j) not in seen and proposed[i, j] != value, "duplicate or unchanged cell")
            seen.add((i, j))
            # Restoring an original zero must restore its sign bit as well.
            proposed[i, j] = self.task.weight[i, j] if value == self.task.weight[i, j] else value
        _accept(np.count_nonzero(proposed != self.task.weight) <= cap,
                "cumulative changed cells exceed the original-head limit")
        patch = self.work.propose({_SITE: proposed})
        try:
            changes = patch.changes()
            plot = delta_heatmap("Trial minus current head", self.work[_SITE], proposed)
        except (ArithmeticError, ValueError) as exc:
            raise _Rejected("weight difference is not representable") from exc
        try:
            with self.work.branch(patch):
                self.emit("edit", "Try sparse replacements", changes=changes, plots=[plot],
                          tags=dict(parent=patch.parent, candidate=patch.result, patch=patch.digest))
                result = self.score("trial head")
        finally:
            _require(self.work.digest == patch.parent, "branch failed restoration")
            self.emit("restore", "Restore the immediate parent", tags=dict(state=patch.parent))
        report = self.report(result)
        local = predictions(self.task.groups, self.task.labels,
                            self.current.predictions, result.predictions)["counts"]["total"]
        self.emit("verify", "Trial qualifies" if report["eligible"] else "Trial misses the gate",
                  "Pairs compare the trial with the original head. " + ", ".join(report["reasons"]),
                  cost=dict(completed_rows=len(self.inventory)), pairs=report["pairs"],
                  metrics={"Fixed vs parent": local["fixed"], "Lost vs parent": local["lost"]},
                  tags=dict(candidate=patch.result, eligible=str(report["eligible"])))
        self.pending = patch, result
        return dict(candidate=patch.result, **report)

    def retain(self, req):
        _accept(req.keys() == {"op", "patch"} and self.pending is not None
                and req["patch"] == self.pending[0].digest, "name the pending patch")
        patch, score = self.pending
        self.work.apply(patch)
        self.stack.append((patch, self.current))
        self.current, self.pending = score, None
        self.emit("retain", "Keep trial as working head", "Export still requires the final gate.",
                  tags=dict(state=self.work.digest, patch=patch.digest))
        return self.report(score)

    def rollback(self):
        _accept(self.pending is not None or self.stack, "nothing to roll back")
        if self.pending is not None:
            self.pending = None
            title = "Discard the pending trial"
        else:
            patch, self.current = self.stack.pop()
            self.work.revert(patch)
            title = "Undo the last retained edit"
        self.emit("restore", title, tags=dict(state=self.work.digest))
        return self.report(self.current)

    def finish(self):
        _accept(self.pending is None, "retain or roll back the pending result")
        report = self.report(self.current)
        if report["eligible"]:
            patch = Weights({_SITE: self.task.weight}).diff(self.work)
            restored = _artifacts(self.out, patch, self.work, save=not self.replay)
            _require(restored.digest == self.work.digest, "saved model mismatch")
            fresh = self.score("reloaded export", exported=restored)
            _require(fresh == self.current and self.report(fresh)["eligible"],
                     "fresh evaluation differs from retained result")
            self.emit("verify", "Replay patch, inverse and saved head",
                      cost=dict(completed_rows=len(self.inventory)), pairs=report["pairs"],
                      changes=patch.changes(), tags=dict(patch=patch.digest, state=self.work.digest))
            self.decision = "saved"
            report["patch"] = patch.digest
        else:
            self.decision = "held"
        return report

    def action(self, req):
        op = req["op"]
        if op == "inspect":
            return self.inspect(req)
        if op == "try":
            return self.propose(req)
        if op == "retain":
            return self.retain(req)
        _accept(req.keys() == {"op"}, "unexpected fields")
        if op == "rollback":
            return self.rollback()
        if op == "finish":
            return self.finish()
        _accept(op == "abstain", "unknown operation")
        self.decision = "abstained"
        return {}

    def step(self, request):
        req = request.copy() if type(request) is dict else {}
        op = req.get("op")
        if type(op) is not str or op not in _OPS:
            op = "invalid"
        expected = self.run.head
        paid = op == "try" and self.cost["tries"] < self.limits["tries"]
        self.emit("request", "Client request · " + op, cost=dict(turns=1, tries=int(paid)))
        try:
            _accept(op != "invalid", "expected a valid JSON action")
            _accept(req.pop("head", None) == expected, "stale or missing stream head")
            _accept(op != "try" or paid, "no tries remaining")
            data = self.action(req)
        except _Rejected as exc:
            self.actions.append({"rejected": op})
            self.emit("reject", "Rejected client request", cost=dict(invalid_turns=1))
            return op, dict(ok=False, error=str(exc))
        self.actions.append(req)
        if self.decision:
            self.emit("decide", {"saved": "Export verified", "held": "Export withheld",
                                 "abstained": "Client abstained"}[self.decision],
                      tags=dict(decision=self.decision, state=self.work.digest,
                                actions=sha256(canonical(self.actions)).hexdigest()))
        return op, data

    def reply(self, op, **fields):
        msg = dict(ok=True, op=op, id=self.run.id, head=self.run.head,
                   current=self.work.digest, base=self.work.base_digest,
                   pending=self.pending[0].digest if self.pending else None, depth=len(self.stack),
                   left={k: self.limits[k] - self.cost[k] for k in ("tries", "turns")},
                   done=self.decision is not None)
        if self.decision:
            msg["decision"] = self.decision
        msg.update(fields)
        print(canonical(msg).decode("ascii"), flush=True)

    def receipt(self):
        files = {}
        if self.decision == "saved":
            for name in ("head.npz", "patch.npz"):
                files[name] = sha256(_read(self.out / name)).hexdigest()
        return dict(format=_FORMAT, id=self.run.id, head=self.run.head, task=self.task.digest,
                    scripted=self.scripted,
                    decision=self.decision, limits=self.limits, cost=dict(self.cost),
                    base=self.work.base_digest, current=self.work.digest,
                    files=files, actions=self.actions)


def serve(file, *, root, out, tries=4, turns=24, cells=8, scripted=False):
    """Run a single session on stdin/stdout. Only explicit finish can export."""
    limits = _limits(tries, turns, cells)
    meta = _metadata(scripted)
    task = _load(file)
    root, out = Path(root), Path(out)
    _require(root.resolve() != out.resolve(), "choose a separate output directory")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    run = Run(root, **meta)
    host = _Session(task, limits, run, out, scripted=scripted)
    try:
        with run:
            host.reply("open", **host.start())
            while True:
                line = sys.stdin.buffer.readline(_LINE + 1)
                if not line or len(line) > _LINE or not line.endswith(b"\n"):
                    if line:
                        host.step(None)
                    reason = "input closed or invalid line framing"
                    break
                try:
                    request = parse(line.decode("utf-8"))
                except (ValueError, RecursionError):
                    request = None
                if type(request) is dict and request.get("op") == "finish":
                    _require(sha256(_read(file)).hexdigest() == task.digest, "task file changed")
                op, result = host.step(request)
                if host.decision:
                    _require(sha256(_read(file)).hexdigest() == task.digest, "task file changed")
                    break
                if host.cost["turns"] >= turns:
                    reason = "turn budget exhausted"
                    break
                host.reply(op, **result)
            if not host.decision:
                host.emit("fail", "Session closed without a decision", reason)
                raise _Rejected(reason)
    except _Rejected as exc:
        host.decision = "failed"
        host.reply("fail", ok=False, error=str(exc))
        return
    except (ArithmeticError, ValueError, RuntimeError, OSError):
        host.decision = "failed"
        host.reply("fail", ok=False, error="session failed a numerical, file or identity check")
        return
    _new(out / "receipt.json", host.receipt())
    host.reply(op, **result)


def check(file, out, root):
    """Recompute all scored branches and validate the independent terminal receipt."""
    from .host_check import verify
    return verify(file, Path(out), Path(root))
