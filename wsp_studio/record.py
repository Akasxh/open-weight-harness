"""Explicit public event streams. Raw responses and evaluator files stay separate.

One append-only, locally held JSONL file per run. Hash links detect accidental
changes relative to a trusted receipt. They are neither signatures nor a sandbox.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import stat
import uuid

MAX_EVENT = 1_048_576
MAX_RUN = 16 * MAX_EVENT
MAX_EXPORT = 32 * MAX_EVENT
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}")
_HASH = re.compile(r"[a-f0-9]{64}")
_ZERO = "0" * 64


def _require(ok, what):
    if not ok:
        raise ValueError(what)


def _text(s, n=160, empty=False):
    _require(isinstance(s, str) and (empty or s.strip()) and len(s) <= n
             and all(c.isprintable() or c == "\n" for c in s), f"expected text of up to {n} characters")
    return s


def _id(value):
    _require(type(value) is str and _ID.fullmatch(value), "expected a short slug")
    return value


def _number(x, positive=False):
    _require(type(x) in (int, float) and math.isfinite(x)
             and (not positive or x >= 0) and (type(x) is not int or abs(x) <= 2**53 - 1),
             "expected a finite number in display range")


def _shape(d, keys):
    _require(type(d) is dict and d.keys() == set(keys.split()), "wrong fields, expected " + keys)


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, ensure_ascii=True,
                      separators=(",", ":")).encode("ascii")


def _unique(pairs):
    obj = dict(pairs)
    _require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def _bad(x):
    raise ValueError("invalid JSON numeric constant")


def parse(raw):
    return json.loads(raw, object_pairs_hook=_unique, parse_constant=_bad)


def _classification(b, a):
    return "invalid" if None in (b, a) else (
        "kept" if b and a else "lost" if b else "fixed" if a else "missed")


def tally(pairs, expected=None):
    """Counts at all IDs and by group. An invalid grade remains in its denominator.

    Optionally bind ID -> group from the caller's frozen assignment inventory.
    """
    _require(type(pairs) is list and len(pairs) <= 4096, "expected at most 4096 explicit pairs")
    gold = {}
    groups = {}
    counts = Counter()
    for row in pairs:
        _shape(row, "id group before after")
        k, g, b, a = (_text(row["id"], 96), _text(row["group"], 96), row["before"], row["after"])
        _require(k not in gold, "duplicate assignment ID")
        _require(all(type(v) is bool or v is None for v in (b, a)), "expected booleans or null")
        gold[k] = g
        key = _classification(b, a)
        for c in (counts, groups.setdefault(g, Counter())):
            c[key] += 1
            c["n"] += 1
            c["before_correct"] += int(b is True)
            c["after_correct"] += int(a is True)
    if expected is not None:
        _require(type(expected) is dict and gold == expected, "assignment IDs or groups differ from manifest")

    def total(c):
        return {k: c[k] for k in ("n", "before_correct", "after_correct", "fixed", "lost",
                                    "kept", "missed", "invalid")}
    return {"total": total(counts), "groups": {g: total(c) for g, c in sorted(groups.items())}}


def _map(m, *, numeric=False, cost=False):
    _require(type(m) is dict and len(m) <= 64, "expected at most 64 named values")
    for k,v in m.items():
        _text(k, 96)
        _require(k not in {"__proto__", "constructor", "prototype"}, "reserved key")
        if numeric:
            _number(v, cost)
        else:
            _text(v, 320, empty=True)


def _validate_event(e, step):
    _shape(e, "step at action title note metrics cost changes plots pairs tags")
    _require(type(e["step"]) is int and e["step"] == step, "event sequence broken")
    _id(e["action"])
    _text(e["at"], 48)
    _text(e["title"])
    _text(e["note"], 1600, empty=True)
    _map(e["tags"])
    _map(e["metrics"], numeric=True)
    _map(e["cost"], numeric=True, cost=True)
    for k, n in (("changes",256), ("plots",12)):
        _require(type(e[k]) is list and len(e[k]) <= n, f"too many {k}")
    for c in e["changes"]:
        _shape(c, "name shape l2 relative max_abs changed before after")
        _text(c["name"], 256)
        s = c["shape"]
        _require(type(s) is list and 1 <= len(s) <= 16 and all(type(d) is int and 0 < d < 2**53 for d in s),
                 "expected positive shape")
        _require(type(c["changed"]) is int and 0 <= c["changed"] <= min(math.prod(s),2**53-1),
                 "invalid changed count")
        for k in ("l2", "max_abs", "relative"):
            if k != "relative" or c[k] is not None:
                _number(c[k], True)
        for k in ("before", "after"):
            _require(type(c[k]) is str and _HASH.fullmatch(c[k]), "expected SHA-256")
    for p in e["plots"]:
        _shape(p, "title x y z")
        _text(p["title"])
        for axis in ("x","y"):
            _require(type(p[axis]) is list and 1 <= len(p[axis]) <= 64, "invalid axis")
            for label in p[axis]:
                _text(label, 96)
        _require(type(p["z"]) is list and len(p["z"]) == len(p["y"]), "invalid heatmap height")
        for row in p["z"]:
            _require(type(row) is list and len(row) == len(p["x"]), "invalid heatmap width")
            for value in row:
                _number(value)
    tally(e["pairs"])


def _validate_meta(m):
    _shape(m, "id task title model actor kind goal started")
    _id(m["id"])
    _id(m["task"])
    for k in ("title", "model", "actor", "kind", "started"):
        _text(m[k])
    _text(m["goal"], 720)


def _encode(item, parent):
    record = {"parent":parent, **item}
    digest = sha256(canonical(record)).hexdigest()
    payload = canonical({"sha256":digest, **record}) + b"\n"
    _require(len(payload) <= MAX_EVENT, "event too large")
    return payload, digest


def _decode(raw, run_id):
    _require(raw and raw.endswith(b"\n") and len(raw) <= MAX_RUN, "incomplete or oversized run")
    head = _ZERO
    events = []
    meta = None
    status = "running"
    for line in raw.splitlines(keepends=True):
        _require(status == "running", "record follows terminal status")
        record = parse(line)
        _require(type(record) is dict and record.pop("parent", None) == head, "broken chain")
        claimed = record.pop("sha256", None)
        encoded, head = _encode(record, head)
        _require(head == claimed and encoded == line, "record digest mismatch")
        if meta is None:
            _shape(record, "meta")
            meta = record["meta"]
            _validate_meta(meta)
            _require(meta["id"] == run_id, "file and run ID differ")
        elif "event" in record:
            _shape(record, "event")
            _validate_event(record["event"], len(events)+1)
            events.append(record["event"])
        else:
            _shape(record, "status")
            status = record["status"]
            _require(status in ("completed","failed"), "invalid terminal state")
    return {**meta, "status":status, "events":events}, head


def _lock(fd, *, write, unlock=False):
    try:
        import fcntl
    except ModuleNotFoundError:
        import msvcrt
        if unlock:
            # unlock the same 1-byte region we locked
            try:
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
            return
        mode = msvcrt.LK_NBLCK if write else msvcrt.LK_NBRLCK
        msvcrt.locking(fd, mode, 1)
        return
    op = fcntl.LOCK_UN if unlock else (fcntl.LOCK_EX if write else fcntl.LOCK_SH)
    if not unlock:
        op |= fcntl.LOCK_NB
    fcntl.flock(fd, op)


@contextmanager
def _open(path, *, new=False, write=False):
    # Local operator-controlled directory. POSIX uses fcntl; Windows uses msvcrt.
    flags = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    flags |= os.O_RDWR if write else os.O_RDONLY
    if new:
        flags |= os.O_CREAT | os.O_EXCL
    fd = os.open(path, flags, 0o600)
    try:
        info = os.fstat(fd)
        _require(stat.S_ISREG(info.st_mode) and (os.name == "nt" or info.st_nlink == 1), "expected single local file")
        _lock(fd, write=write)
        yield fd
    finally:
        try:
            _lock(fd, write=write, unlock=True)
        finally:
            os.close(fd)


def _read(fd, run_id):
    size = os.fstat(fd).st_size
    _require(0 < size <= MAX_RUN, "incomplete or oversized run")
    if hasattr(os, "pread"):
        raw = os.pread(fd, size, 0)
    else:
        os.lseek(fd, 0, os.SEEK_SET)
        chunks = []
        remaining = size
        while remaining > 0:
            chunk = os.read(fd, remaining)
            _require(chunk, "short run read")
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
    _require(len(raw) == size, "short run read")
    return _decode(raw, run_id)


def _append(fd, record, head):
    raw, digest = _encode(record, head)
    size = os.fstat(fd).st_size
    _require(size + len(raw) <= MAX_RUN, "run too large")
    os.lseek(fd, size, os.SEEK_SET)
    if os.write(fd, raw) != len(raw):
        raise OSError("partial append, stop and preserve this record")
    os.fsync(fd)
    return digest


class Run:
    """Publish only fields appropriate for human inspection. No automatic log capture."""

    def __init__(self, root, *, task, title, model, actor, kind, goal, run_id=None):
        self.id = _id(uuid.uuid4().hex if run_id is None else run_id)
        self.path = Path(root) / (self.id + ".studio.jsonl")
        meta = dict(id=self.id, task=task, title=title, model=model, actor=actor,
                    kind=kind, goal=goal, started=_now())
        _validate_meta(meta)
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with _open(self.path, new=True, write=True) as fd:
            self.head = _append(fd, {"meta": meta}, _ZERO)
        self.step = 0

    @classmethod
    def attach(cls, root, run_id, *, expected):
        """Continue one public stream from its exact head. No stale parallel appends."""
        self = cls.__new__(cls)
        self.id = _id(run_id)
        self.path = Path(root) / (self.id + ".studio.jsonl")
        with _open(self.path) as fd:
            state, self.head = _read(fd, self.id)
        _require(state["status"] == "running" and self.head == expected,
                 "closed stream or stale parent")
        self.step = len(state["events"])
        return self

    def _write(self, record):
        with _open(self.path, write=True) as fd:
            state, head = _read(fd, self.id)
            _require(state["status"] == "running" and self.head == head, "closed stream or stale parent")
            self.head = _append(fd, record, head)
        return self.head

    def emit(self, action, title, note="", *, metrics=None, cost=None, changes=None,
             plots=None, pairs=None, tags=None, expected=None):
        event = dict(step=self.step + 1, at=_now(), action=action, title=title, note=note,
                     metrics={} if metrics is None else metrics, cost={} if cost is None else cost,
                     changes=[] if changes is None else changes, plots=[] if plots is None else plots,
                     pairs=[] if pairs is None else pairs, tags={} if tags is None else tags)
        _validate_event(event, self.step+1)
        if expected is not None:
            tally(event["pairs"], expected)
        self._write({"event":event})
        self.step += 1
        return self.head

    def finish(self, *, failed=False):
        _require(type(failed) is bool, "expected boolean failed")
        return self._write({"status":"failed" if failed else "completed"})

    def data(self):
        with _open(self.path) as fd:
            state, head = _read(fd, self.id)
        _require(head == self.head, "stale parent")
        return state

    def __enter__(self):
        return self

    def __exit__(self, typ, _, tb):
        # Do not publish exception strings, which can contain private data.
        if typ is None:
            self.finish()
        else:
            try:
                self.finish(failed=True)
            except (OSError, ValueError):
                pass


def inspect_run(root, run_id):
    """Return validated events plus the tip for verification against an external receipt."""
    with _open(Path(root) / (_id(run_id) + ".studio.jsonl")) as fd:
        state, head = _read(fd, run_id)
    return {**state, "head":head}


def payload(root, *, live=False):
    root = Path(root)
    if not root.is_dir():
        raise ValueError("expected a dedicated Open Weight Harness run directory")
    runs = []
    size = 0
    for path in sorted(root.glob("*.studio.jsonl")):
        size += path.lstat().st_size
        _require(size <= MAX_EXPORT and len(runs) < 128, "use a smaller display directory")
        runs.append(inspect_run(root, path.name.removesuffix(".studio.jsonl")))
    return dict(version=1, live=live, runs=sorted(runs, key=lambda r: (r["started"],r["id"])))
