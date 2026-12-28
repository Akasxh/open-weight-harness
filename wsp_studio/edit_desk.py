"""Bounded editing of one operator-selected public classifier.

Return only these methods' JSON replies to a remote caller. Paths, the Python
object and the host process belong to the operator. No actor event sink.
"""

from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
import sys
from threading import Lock

from . import host
from .agent import EditorSession
from .record import inspect_run, parse


_EDIT_HELP = "Use distinct [class, feature, absolute_value] triples within the cell limit."
_FAILURE = "Session failed verification. Withhold all artifacts and start a fresh session."


def _trial(edits, cap):
    # Send a bounded, invalid trial for malformed requests so the host bills them.
    if type(edits) is not list or not 1 <= len(edits) <= cap:
        return []
    converted = []
    for item in edits:
        if type(item) is not list or len(item) != 3:
            return []
        cls, feature, value = item
        if not (host._integer(cls, 0, 63) and host._integer(feature, 0, 255)
                and host._number(value)):
            return []
        converted.append([feature, cls, value])
    return converted


class EditDesk:
    """One exclusive host session. Only explicit finish can export a patch.

    Pass the latest reply's parent to every mutation. This stream digest changes
    even on a rejected turn or inspection. The current weight digest alone cannot
    distinguish pending trials. Status is free. Scores compare with the original.
    A pending trial is restored before the reply, so inspection always reads the
    retained weights. Exiting without a decision fails the session.
    """

    def __init__(self, task, out, *, tries=4, turns=24, cells=8):
        self._source, self._out = Path(task).absolute(), Path(out).absolute()
        self._file = self._out / "task.json"
        self._root, self._operator = self._out / "display", self._out / "operator"
        self._limits = host._limits(tries, turns, cells)
        self._lock = Lock()
        self._stack = ExitStack()
        self._state = None

    def __enter__(self):
        with self._lock:
            if self._state is not None:
                raise RuntimeError("open a fresh desk")
            task = host._load(self._source)
            raw = host._read(self._source)
            if sha256(raw).hexdigest() != task.digest:
                raise ValueError("source changed during validation")
            self._out.mkdir(mode=0o700, parents=True, exist_ok=False)
            with open(self._file, "xb", opener=lambda p, f: os.open(p, f, 0o600)) as dest:
                dest.write(raw)
            self._aliases = {key: f"row-{i:03d}" for i, key in enumerate(task.groups, 1)}
            client = EditorSession(self._file, root=self._root, out=self._operator, **self._limits)
            self._client = self._stack.enter_context(client)
            try:
                reply = client.state
                self._state = dict(task_sha256=task.digest, history=[], decision=None,
                                   edit_order=["class", "feature", "absolute_value"],
                                   verification=None, verified=False, saved=False, candidate=None)
                for key in ("id", "base", "limits", "features", "classes", "rows"):
                    self._state[key] = reply[key]
                self._update(reply)
            except BaseException:
                self._stack.__exit__(*sys.exc_info())
                raise
            return self

    def __exit__(self, *exc):
        with self._lock:
            aborted = self._state is not None and not self._state["done"]
            try:
                return self._stack.__exit__(*exc)
            finally:
                if aborted:
                    self._fail("Closed without finish. No decision was approved.")

    def _fail(self, reason):
        self._state.update(ok=False, done=True, decision="failed", error=reason,
                           verification=None, verified=False, saved=False)
        history = self._state["history"]
        if history and history[-1]["op"] == "finish" and history[-1]["ok"]:
            history[-1].update(ok=False, error=reason)
        try:
            head = inspect_run(self._root, self._state["id"])["head"]
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            return
        self._state.update(head=head, parent=head)

    def _update(self, reply):
        state = self._state
        for key in ("op", "ok", "head", "current", "depth", "pending", "left", "done"):
            state[key] = reply[key]
        state["parent"] = reply["head"]
        if "counts" in reply:
            state.update(counts=reply["counts"], candidate=reply.get("candidate"),
                         eligible=reply.get("eligible", False),
                         reasons=reply.get("reasons", host._gate(reply["counts"])))
            pairs = reply.get("pairs", [])
            for group in ("target", "protected"):
                for kind, after in (("gains", True), ("losses", False)):
                    state[f"{group}_{kind}"] = [
                        self._aliases[p["id"]] for p in pairs
                        if p["group"] == group and p["after"] is after and p["before"] is not after
                    ]
            state["target_net"] = len(state["target_gains"]) - len(state["target_losses"])
        state.pop("error", None)
        if not reply["ok"]:
            message = reply.get("error", "Host rejected the request.")
            state["error"] = {
                "stale or missing stream head": "Stale parent. Use the latest parent from status().",
                "bad edit count": _EDIT_HELP,
                "invalid coordinate or value": _EDIT_HELP,
                "bad page bounds": "Use a valid zero-based offset and limit 1–32.",
            }.get(message, message)

    def _verify(self, reply):
        path = self._operator / "receipt.json"
        raw = host._read(path)
        receipt = parse(raw)
        checked = host.check(self._file, self._operator, self._root)
        public = {"status", "id", "head", "decision", "base", "current",
                  "files", "cost", "replay_rows", "counts"}
        if (set(checked) != public or host._read(path) != raw
                or checked["status"] != "verified" or checked["decision"] not in ("saved", "held")
                or any(checked[k] != reply[k] for k in ("id", "head", "current", "base", "decision", "counts"))
                or receipt["task"] != self._state["task_sha256"]
                or sha256(host._read(self._file)).hexdigest() != self._state["task_sha256"]
                or receipt["files"] != checked["files"] or receipt["cost"] != checked["cost"]
                or receipt["limits"] != self._limits or receipt["scripted"] is not False
                or checked["cost"]["turns"] != self._limits["turns"] - reply["left"]["turns"]
                or checked["cost"]["tries"] != self._limits["tries"] - reply["left"]["tries"]):
            raise ValueError("host receipt mismatch")
        saved = checked["decision"] == "saved"
        self._state.update(decision=checked["decision"], verified=True, saved=saved,
                           verification=checked, receipt_sha256=sha256(raw).hexdigest(),
                           patch=reply.get("patch"), inverse_verified=True if saved else None)

    def _snapshot(self):
        if self._state is None:
            raise RuntimeError("open the desk first")
        state = deepcopy(self._state)
        actions = []
        if not state["done"]:
            actions.append("inspect")
            if state["pending"] is not None:
                actions.extend(["retain", "rollback"])
            else:
                if state["left"]["tries"]:
                    actions.append("try_edit")
                if state["depth"]:
                    actions.append("rollback")
                actions.append("finish")
        return dict(state, allowed=actions)

    def status(self):
        """Return a detached snapshot of the last outcome and bounded turn history."""
        with self._lock:
            return self._snapshot()

    def _send(self, op, parent=None, **fields):
        with self._lock:
            if self._state is None:
                raise RuntimeError("open the desk first")
            if self._state["done"]:
                return dict(self._snapshot(), ok=False, error="Session closed. Read status().")
            if op != "inspect":
                fields["head"] = parent if type(parent) is str and len(parent) == 64 else None
            page = {}
            try:
                reply = self._client.send(op, **fields)
                self._update(reply)
                event = dict(turn=self._limits["turns"] - reply["left"]["turns"],
                             op=op, ok=reply["ok"], depth=reply["depth"])
                self._state["history"].append(event)
                if not reply["ok"]:
                    event["error"] = self._state["error"]
                elif op == "try":
                    event.update(edits=[[c, f, v] for f, c, v in fields["edits"]],
                                 candidate=reply["candidate"], eligible=reply["eligible"],
                                 target_net=self._state["target_net"],
                                 protected_lost=len(self._state["protected_losses"]))
                elif op == "inspect":
                    items = reply["items"]
                    if fields["what"] == "rows":
                        items = [dict(row, id=self._aliases[row["id"]]) for row in items]
                    page = dict(what=fields["what"], offset=reply["start"],
                                total=reply["total"], items=items)
                if reply["done"]:
                    self._stack.close()
                    if op == "finish" and reply["ok"]:
                        self._verify(reply)
                        event["decision"] = self._state["decision"]
                    else:
                        self._fail(self._state.get("error", _FAILURE))
            except Exception:
                self._stack.__exit__(*sys.exc_info())
                self._fail(_FAILURE)
            return dict(self._snapshot(), **page)

    def inspect(self, what, offset=0, limit=8):
        """Read retained rows or weights. Weight pages index features, then classes."""
        return self._send("inspect", what=what if type(what) is str and what in ("rows", "weights") else None,
                          start=offset if host._integer(offset, 0, 255) else -1,
                          limit=limit if host._integer(limit, 1, 32) else 0)

    def try_edit(self, parent, edits):
        """Score [class, feature, absolute_value] triples and restore the retained head."""
        return self._send("try", parent, edits=_trial(edits, self._limits["cells"]))

    def retain(self, parent):
        """Keep the pending trial in memory. This does not authorize export."""
        return self._send("retain", parent)

    def rollback(self, parent):
        """Discard a pending trial, otherwise undo the last retained edit."""
        return self._send("rollback", parent)

    def finish(self, parent):
        """Ask the host to save or hold the retained state, then check its receipt."""
        return self._send("finish", parent)
