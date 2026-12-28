"""Trusted Python client for local public tasks. No model provider or shell execution."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import subprocess
import sys

from .bridge import dispatch
from .record import MAX_EVENT, canonical, inspect_run, parse


def report_request(root, request):
    """User-facing JSON logging boundary. Never append to host or instrument records."""
    if isinstance(request, dict) and request.get("op") in ("emit","finish","fail"):
        state = inspect_run(root, request.get("id"))
        if state["kind"] != "Self-reported" or state["head"] != request.get("head"):
            raise ValueError("expected a self-reported run with its current receipt")
    return dispatch(root, request)


class EditorSession:
    """Talk to one trusted scoring process over JSON lines.

    Paths and budgets are chosen here by the operator. Give the actor observations,
    never this client object or filesystem access. A stale or invalid reply is not
    retried. Inspect 'ok' and 'done' on every turn. Closing early sends EOF.
    """
    def __init__(self, file, *, root, out, tries=4, turns=24, cells=8, scripted=False):
        args = [sys.executable]
        if sys.flags.isolated:
            args.append("-I")
        for value, limit in ((tries,16),(turns,96),(cells,64)):
            if type(value) is not int or not 1 <= value <= limit:
                raise ValueError("invalid editing limit")
        self._argv = [*args, "-B", "-m", "wsp_studio", "host", str(Path(file).absolute()),
                      "--root", str(Path(root).absolute()), "--out", str(Path(out).absolute()),
                      "--tries", str(tries), "--turns", str(turns), "--cells", str(cells)]
        if type(scripted) is not bool:
            raise TypeError("scripted must be a boolean")
        if scripted:
            self._argv.append("--scripted")
        self._child = None
        self._state = None

    def __enter__(self):
        if self._child is not None:
            raise RuntimeError("each editor session can only be opened once")
        self._child = subprocess.Popen(self._argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            self._receive()
            if not self._state.get("ok") or self._state.get("op") != "open":
                raise RuntimeError("scoring host did not open the task")
            return self
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise

    def __exit__(self, exc_type, exc_value, traceback):
        # EOF is a failed session unless a terminal action already completed.
        with self._child as process:
            process.stdin.close()
            for _ in process.stdout:
                pass
        if exc_type is None and (self._child.returncode or not self._state.get("done")):
            raise RuntimeError("scoring host closed without a normal decision")

    def _receive(self):
        raw = self._child.stdout.readline(MAX_EVENT+1)
        if len(raw) > MAX_EVENT or not raw.endswith(b"\n"):
            raise RuntimeError("scoring host closed or returned an oversize reply")
        result = parse(raw)
        if not isinstance(result, dict) or type(result.get("done")) is not bool or \
                type(result.get("ok")) is not bool or "head" not in result or \
                (self._state is not None and result.get("id") != self._state["id"]):
            raise RuntimeError("invalid scoring response")
        self._state = result

    @property
    def state(self):
        if self._state is None:
            raise RuntimeError("open the editor session first")
        return deepcopy(self._state)

    def send(self, op, **fields):
        """One request, including any rejected attempt. No automatic retry."""
        last = self.state
        if last["done"] or self._child.poll() is not None:
            raise RuntimeError("editor session is closed")
        fields.setdefault("head", last["head"])
        if op == "try":
            fields.setdefault("parent", last["current"])
        elif op == "retain":
            fields.setdefault("patch", last["pending"])
        payload = canonical(dict(op=op, **fields)) + b"\n"
        if len(payload) > 65536:
            raise ValueError("request exceeds client encoding limit")
        self._child.stdin.write(payload)
        self._child.stdin.flush()
        self._receive()
        return self.state
