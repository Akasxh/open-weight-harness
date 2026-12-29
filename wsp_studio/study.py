"""Bounded studies. Each template owns its evidence, actions, comparator and decision rule.

Only the actor packet crosses the decision boundary. The operator owns the plan, trace
and outputs. An in-process callback is trusted code, never a security boundary.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
from importlib.metadata import version
import os
from pathlib import Path
import platform
import re
import stat
from time import monotonic_ns

from .record import Run, canonical, parse, payload
from .version import VERSION
from .viewer import html


@dataclass(frozen=True)
class _Template:
    module: str
    title: str
    subject: str
    decision: str
    check: str
    guide: str


_TEMPLATES = {
    "repair": _Template(
        "study_repair", "Repair a classifier", "Linear readout",
        "Try up to two cell replacements. Commit one trial or abstain.",
        "Check strict target and variant wins, every protected hit and a one-cell search.",
        "study-repair"),
    "patch": _Template(
        "study_patch", "Localize a change in behavior", "Activation pairs and a fixed suffix",
        "Nominate one feature group from discovery pairs before seeing transfer scores.",
        "Test restoration, damage, rivals and width-matched controls on new pairs.",
        "study-patch"),
    "heads": _Template(
        "matched_heads", "Test an attention head", "Synthetic attention or a local decoder",
        "Predict the sign of the average matched ablation contrast.",
        "Substitute the source and a control separately. Disable the head, then restore it.",
        "matched-heads"),
    "unlearn": _Template(
        "study_unlearn", "Audit a removal", "Classifier with fitted preprocessing",
        "Select a cached training shortcut before the utility probes are scored.",
        "Compare fitted state, raw scores and retained hits with a fresh fit after removal.",
        "study-unlearn"),
    "pythia": _Template(
        "study_pythia", "Edit one next-token prediction", "Local Pythia-70m · sdk extra",
        "Choose one output-row edit using the request and calibration prompts.",
        "Check a new phrasing, protected winners, a constant offset and exact restoration.",
        "study-pythia"),
}

_MIB = 1 << 20
_PACKET = 4 * _MIB
_REPLY = 16_384
_TRACE = 32 * _MIB
_REPORT = 16 * _MIB
_ARTIFACT = 8 * _MIB
_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _hash(raw):
    return sha256(raw).hexdigest()


def _pin(raw, expected, name):
    _require(_hash(raw) == expected, f"{name} digest mismatch")


def _encoded(obj, limit):
    raw = canonical(obj)
    _require(len(raw) <= limit, "JSON record too large")
    return raw


def _directory(path):
    _require(stat.S_ISDIR(path.lstat().st_mode), "expected a real directory")
    return path


def _read(path, limit):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as src:
        info = os.fstat(fd)
        _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size <= limit,
                 "expected a bounded regular file with one link")
        data = src.read(limit + 1)
    _require(len(data) == info.st_size, "file length changed")
    return data


def _append(stream, data):
    stream.write(data)
    stream.flush()
    os.fsync(stream.fileno())


def _write(path, data):
    with path.open("xb") as stream:
        _append(stream, data)
    return _hash(data)


def _template(name):
    _require(type(name) is str and name in _TEMPLATES, "unknown study, see owh study list")
    return _TEMPLATES[name]


def _module(name):
    return import_module("." + _template(name).module, __package__)


def _describe(name):
    t = _template(name)
    return dict(template=name, title=t.title, subject=t.subject, decision=t.decision,
                check=t.check, guide=f"studio/docs/{t.guide}.md")


def _needs_model(spec):
    return spec["template"] == "pythia" or (
        spec["template"] == "heads" and spec["inputs"].get("backend") == "local")


def _identity(actor_id, timeout, transport):
    if actor_id is None:
        _require(timeout is None and transport is None, "a script cannot use an actor transport")
        return {"mode": "script", "id": None}
    _require(type(actor_id) is str and _ID.fullmatch(actor_id),
             "use a short public actor ID, without credentials")
    _require(timeout is None or type(timeout) is int and 1 <= timeout <= 3600,
             "use 1..3600 seconds per stdio exchange")
    if transport is None:
        transport = "python" if timeout is None else "stdio"
    _require(transport in ("python", "stdio", "mcp") and (timeout is None) == (transport == "python"),
             "stdio and MCP require an explicit timeout, Python callbacks run under caller control")
    return dict(mode="external", id=actor_id, transport=transport, timeout_seconds=timeout)


class _LineActor:
    def __init__(self, timeout):
        from .editor import _Stdio
        self.endpoint = _Stdio(timeout)
        self.timeout = timeout

    def __call__(self, packet):
        return parse(self.endpoint(canonical(packet).decode("ascii")))


def _permitted(reply, actions):
    # All choices are enumerated except the numeric arguments to repair's try action.
    # Never log arbitrary text returned by an actor.
    if type(reply) is not dict:
        return False
    if reply.get("op") == "try":
        edit = reply.get("edit")
        return (any(a["op"] == "try" for a in actions) and reply.keys() == {"op", "edit"}
                and type(edit) is dict and edit.keys() == {"feature", "class", "value"}
                and type(edit["class"]) is int and type(edit["feature"]) is int
                and type(edit["value"]) in (float, int))
    return any(canonical(reply) == canonical(legal) for legal in actions)


class InvalidAction(ValueError):
    """A dispatched action failed the template's semantic checks."""


def _failure(exc, context):
    if isinstance(exc, InvalidAction):
        return "invalid_action"
    if isinstance(exc, KeyboardInterrupt):
        return "interrupted"
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, EOFError):
        return "actor_disconnected"
    if context is not None and context.waiting:
        return "invalid_action" if isinstance(exc, (ValueError, TypeError)) else "actor_error"
    return "execution_error"


def _plan(spec, actor_id, stdio_timeout=None, transport=None):
    _require(type(spec) is dict and spec.keys() == {"template", "inputs"} and
             type(spec["inputs"]) is dict, "expected {template, inputs}")
    actor = _identity(actor_id, stdio_timeout, transport)
    name = spec["template"]
    limits = _module(name).validate(spec["inputs"])
    _require(type(limits) is dict and "turns" in limits and
             all(type(n) is int and 0 <= n < 2**53 for n in limits.values()),
             "invalid study limits")
    deps = ["numpy", "safetensors"]
    if _needs_model(spec):
        deps.extend(["tokenizers", "huggingface-hub"] if name == "pythia" else ["torch", "transformers"])
    runtime = {dep: version(dep) for dep in deps}
    runtime.update(python=platform.python_version(), owh=VERSION)
    return dict(schema="owh.study/1", spec=spec, method=_describe(name), limits=limits,
                actor=actor,
                runtime=runtime)


class _Context:
    """One execution or replay. Reserve logical work before it is performed."""

    def __init__(self, plan, model_dir, actor=None, journal=None, display=None, replay=None):
        self.limits = plan["limits"]
        self.spent = dict.fromkeys(self.limits, 0)
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.actor, self.journal, self.display = actor, journal, display
        self.replay = replay
        self.index = self.trace_bytes = self.sent = self.received = 0
        self.files, self.events, self.pending = {}, [], {}
        self.waiting = False
        self.stage = "setup"

    def _record(self, kind, data):
        entry = {kind: data}
        raw = canonical(entry) + b"\n"
        self.trace_bytes += len(raw)
        _require(self.trace_bytes <= _TRACE, "journal too large")
        if self.replay is None:
            _append(self.journal, raw)
        else:
            _require(self.index < len(self.replay) and self.replay[self.index] == raw,
                     f"replay disagrees at journal entry {self.index + 1}")
        self.index += 1

    def charge(self, **delta):
        for key, amount in delta.items():
            _require(key in self.spent and type(amount) is int and amount >= 0 and
                     self.spent[key] + amount <= self.limits[key], "study budget exceeded")
        self._record("reserve", delta)
        for key, amount in delta.items():
            self.spent[key] += amount
            self.pending[key] = self.pending.get(key, 0) + amount

    def ask(self, packet, *, default):
        self.stage = packet["stage"]
        self.charge(turns=1)
        raw = _encoded(packet, _PACKET)
        self._record("packet", packet)
        self.sent += len(raw)
        self.waiting = True
        self.event(f"Decision {self.spent['turns']}", packet["instructions"],
                   metrics={"Packet bytes": len(raw)})
        if self.actor is None:
            reply = default
        elif self.replay is None:
            reply = self.actor(parse(raw))
        else:
            _require(self.index < len(self.replay), "recorded action missing")
            reply = parse(self.replay[self.index]).get("reply")
        body = canonical(reply)
        self.received += len(body)
        _require(len(body) <= _REPLY and _permitted(reply, packet["actions"]),
                 "choose one of the actions in the packet")
        self._record("reply", reply)
        reply = parse(body)
        from .study_view import action_text
        self.event(*action_text(reply), metrics={"Action bytes": len(body)})
        self.waiting = False
        return reply

    def event(self, title, note, *, metrics=None, pairs=None, plots=None, tags=None):
        event = dict(action="score" if pairs else "observe", title=title, note=note,
                     metrics=metrics or {}, cost=self.pending, changes=[], plots=plots or [],
                     pairs=pairs or [], tags=tags or {})
        self.pending = {}
        if self.display is not None:
            self.display.emit(**event)
        self.events.append(parse(canonical(event)))

    def save(self, name, data):
        _require(type(name) is str and _ID.fullmatch(name) and name not in self.files and
                 type(data) is bytes and len(data) <= _ARTIFACT and len(self.files) < 8,
                 "invalid or duplicate artifact")
        self.files[name] = data

    def execute(self, plan):
        spec = plan["spec"]
        method = plan["method"]
        self.event("Plan frozen", method["decision"])
        result = _module(spec["template"]).execute(spec["inputs"], self)
        _require(result["verdict"] in ("supported", "refuted", "inconclusive", "abstained"),
                 "missing study verdict")
        from .study_view import outcome
        title, note, details = outcome(spec["template"], result)
        self.event(title, note, **details)
        if self.replay is not None:
            _require(self.index == len(self.replay), "unused decisions in journal")
        return dict(template=spec["template"], actor=plan["actor"], result=result,
                    spent=self.spent, packet_bytes=self.sent, reply_bytes=self.received,
                    artifacts={key: _hash(value) for key, value in self.files.items()})


def _display_args(plan):
    t = plan["method"]
    return dict(run_id="study", task=t["template"], title=t["title"], model=t["subject"],
                actor=plan["actor"]["id"] or "Scripted baseline", kind=plan["actor"]["mode"],
                goal=t["check"])


def _model(plan, model_dir):
    if _needs_model(plan["spec"]):
        _require(model_dir is not None and Path(model_dir).is_dir(),
                 "supply your local checkpoint directory with --model-dir")
    else:
        _require(model_dir is None, "this plan does not use a local checkpoint")


def _receipt(raw):
    row = parse(raw)
    fields = {"plan_sha256", "result_sha256", "report_sha256", "journal_sha256", "display_head"}
    _require(type(row) is dict and raw == canonical(row) and
             row.keys() == fields | {"schema", "elapsed_ns"} and row["schema"] == "owh.receipt/1" and
             type(row["elapsed_ns"]) is int and row["elapsed_ns"] >= 0 and
             all(type(row[k]) is str and re.fullmatch("[0-9a-f]{64}", row[k]) for k in fields),
             "invalid study receipt")
    return row


def _bound_outputs(root, receipt):
    result = _read(root / "result.json", _REPORT)
    _pin(result, receipt["result_sha256"], "result")
    page = _read(root / "report.html", 32 * _MIB)
    _pin(page, receipt["report_sha256"], "report")
    published = payload(_directory(root / "display"))
    _require(len(published["runs"]) == 1 and html(published) == page, "display differs")
    view, = published["runs"]
    _require(view["head"] == receipt["display_head"] and view["status"] == "completed",
             "display head differs")
    files = parse(result)["artifacts"]
    expected_files = {"plan.json", "journal.jsonl", "result.json", "receipt.json",
                      "report.html", "display"}
    if not files:
        _require(not (root / "artifacts").exists(), "unexpected artifact inventory")
    if files:
        expected_files.add("artifacts")
        folder = _directory(root / "artifacts")
        _require({p.name for p in folder.iterdir()} == files.keys(), "artifact inventory differs")
        for name, digest in files.items():
            _require(_ID.fullmatch(name), "invalid artifact name")
            _pin(_read(folder / name, _ARTIFACT), digest, "artifact")
    _require(expected_files <= {p.name for p in root.iterdir()}, "missing study files")
    return result, view


def _short(summary, receipt, digest):
    result = summary["result"]
    return dict(plan_sha256=receipt["plan_sha256"], receipt_sha256=digest,
                template=summary["template"], actor=summary["actor"],
                verdict=result["verdict"], summary=result["summary"], next=result["next"],
                spent=summary["spent"], elapsed_ns=receipt["elapsed_ns"],
                packet_bytes=summary["packet_bytes"], reply_bytes=summary["reply_bytes"],
                artifacts=summary["artifacts"], report="report.html", evidence="result.json")


@dataclass(frozen=True)
class Study:
    """Freeze once, run once. Keep the printed receipt digest outside the run directory."""

    root: Path
    plan_sha256: str

    @staticmethod
    def templates():
        base = f"https://github.com/Akasxh/open-weight-harness/blob/v{VERSION}/"
        return [dict(_describe(name), guide_url=base + _describe(name)["guide"]) for name in _TEMPLATES]

    @staticmethod
    def sample(name):
        """Return editable JSON. Cases and controls are operator data."""
        return dict(template=name, inputs=_module(name).sample())

    @classmethod
    def create(cls, spec, root, *, actor_id=None, stdio_timeout=None, transport=None):
        """Freeze a template name or a custom {template, inputs} mapping."""
        if type(spec) is str:
            spec = cls.sample(spec)
        normalized = parse(_encoded(spec, 4 * _MIB))
        data = _encoded(_plan(normalized, actor_id, stdio_timeout, transport), 5 * _MIB)
        root = Path(root)
        root.mkdir(mode=0o700, parents=True, exist_ok=False)
        (root / "display").mkdir(mode=0o700)
        return cls(root, _write(root / "plan.json", data))

    @classmethod
    def open(cls, root, *, expected_plan):
        obj = cls(Path(root), expected_plan)
        obj.plan()
        return obj

    def plan(self):
        raw = _read(_directory(self.root) / "plan.json", 5 * _MIB)
        _pin(raw, self.plan_sha256, "plan")
        data = parse(raw)
        actor = data["actor"]
        rebuilt = _plan(data["spec"], actor["id"], actor.get("timeout_seconds"),
                        actor.get("transport"))
        _require(canonical(rebuilt) == raw, "template, limits or runtime differ from plan")
        return rebuilt

    def run(self, *, actor=None, model_dir=None):
        """Pass a callable(packet) -> action for a named actor, or use the template script."""
        plan = self.plan()
        _require((actor is None if plan["actor"]["mode"] == "script" else callable(actor)),
                 "actor and plan disagree")
        if actor is not None:
            from .study_desk import _MCPActor
            if type(actor) is _LineActor:
                actual = _identity(plan["actor"]["id"], actor.timeout, "stdio")
            elif type(actor) is _MCPActor:
                actual = _identity(plan["actor"]["id"], actor.timeout, "mcp")
            else:
                actual = _identity(plan["actor"]["id"], None, "python")
            _require(actual == plan["actor"], "actor transport or timeout differs from plan")
        _model(plan, model_dir)
        root = self.root
        _require({p.name for p in root.iterdir()} == {"plan.json", "display"}
                 and not any(_directory(root / "display").iterdir()),
                 "directory occupied or already attempted, inspect study status")
        started = monotonic_ns()
        with (root / "journal.jsonl").open("xb") as journal:
            display = root / "display"
            ctx = None
            try:
                with Run(display, **_display_args(plan)) as stream:
                    ctx = _Context(plan, model_dir, actor, journal, stream)
                    summary = ctx.execute(plan)
                raw = _encoded(summary, _REPORT)
                if ctx.files:
                    folder = root / "artifacts"
                    folder.mkdir(mode=0o700)
                    for name, content in ctx.files.items():
                        _write(folder / name, content)
                result = _write(root / "result.json", raw)
                page = _write(root / "report.html", html(payload(display)))
                receipt = dict(schema="owh.receipt/1", plan_sha256=self.plan_sha256,
                               result_sha256=result, report_sha256=page, display_head=stream.head,
                               journal_sha256=_hash(_read(root / "journal.jsonl", _TRACE)),
                               elapsed_ns=monotonic_ns() - started)
                digest = _write(root / "receipt.json", canonical(receipt))
            except BaseException as exc:
                failure = dict(failed=True, elapsed_ns=monotonic_ns()-started,
                               reason=_failure(exc, ctx), stage=ctx.stage if ctx else "setup",
                               packet_bytes=ctx.sent if ctx else 0, reply_bytes=ctx.received if ctx else 0)
                _append(journal, canonical(failure) + b"\n")
                raise
        return _short(summary, receipt, digest)

    @staticmethod
    def status(root):
        """Inspect local progress without re-executing a model or trusting an unsigned result."""
        root = _directory(Path(root))
        raw = _read(root / "plan.json", 5 * _MIB)
        data = parse(raw)
        status = dict(status="planned", template=data["spec"]["template"], plan_sha256=_hash(raw),
                      limits=data["limits"], reserved={}, verified=False)
        journal = root / "journal.jsonl"
        if journal.exists():
            status["status"] = "unfinished"
            records = _read(journal, _TRACE + 1024)
            for line in records.splitlines(keepends=True):
                if not line.endswith(b"\n"):
                    status["partial_entry"] = True
                    break
                item = parse(line)
                if "reserve" in item:
                    for key, n in item["reserve"].items():
                        cost = status["reserved"]
                        cost[key] = cost.get(key, 0) + n
                if item.get("failed"):
                    status.update(status="failed", elapsed_ns=item["elapsed_ns"],
                                  stage=item["stage"], reason=item["reason"],
                                  packet_bytes=item["packet_bytes"], reply_bytes=item["reply_bytes"])
            receipt = root / "receipt.json"
            if receipt.exists() and status["status"] == "unfinished":
                try:
                    row = _receipt(_read(receipt, 4096))
                    _pin(raw, row["plan_sha256"], "plan")
                    _pin(records, row["journal_sha256"], "journal")
                    _bound_outputs(root, row)
                except (ValueError, TypeError, OSError, RecursionError, KeyError):
                    status["status"] = "incomplete_receipt"
                else:
                    status["status"] = "recorded"
        return status

    @classmethod
    def _replay(cls, root, expected, model_dir, *, repair_only=False):
        started = monotonic_ns()
        root = _directory(Path(root))
        raw = _read(root / "receipt.json", 4096)
        _pin(raw, expected, "receipt")
        receipt = _receipt(raw)
        plan = cls(root, receipt["plan_sha256"]).plan()
        if repair_only:
            _require(plan["spec"]["template"] == "repair", "comparison requires repair studies")
        _model(plan, model_dir)
        journal = _read(root / "journal.jsonl", _TRACE)
        _pin(journal, receipt["journal_sha256"], "journal")
        result, view = _bound_outputs(root, receipt)
        # An external actor is never called on replay. Recompute a script's actions from scratch.
        external = plan["actor"]["mode"] == "external"
        ctx = _Context(plan, model_dir, actor=True if external else None,
                       replay=journal.splitlines(keepends=True))
        summary = ctx.execute(plan)
        _require(canonical(summary) == result, "results or artifacts did not reproduce")
        actual = [{k: v for k, v in e.items() if k not in ("at", "step")} for e in view["events"]]
        _require(canonical(actual) == canonical(ctx.events), "display did not reproduce")
        check = dict(**_short(summary, receipt, expected), verified=True,
                     replay_spent=ctx.spent, replay_elapsed_ns=monotonic_ns()-started,
                     replay_actor_calls=0)
        return plan, summary, check

    @classmethod
    def check(cls, root, *, expected, model_dir=None):
        """Verify a pinned receipt and replay the template. A verified refutation is valid."""
        return cls._replay(root, expected, model_dir)[2]

    @classmethod
    def compare(cls, left, right, *, left_pin, right_pin):
        """Compare repair decisions with and without case-level feedback on the same task."""
        _require(left_pin != right_pin, "use two separate runs")
        rows, matched = {}, []
        for path, pin in ((left, left_pin), (right, right_pin)):
            plan, summary, check = cls._replay(path, pin, None, repair_only=True)
            feedback = plan["spec"]["inputs"].pop("feedback")
            matched.append(canonical(plan))
            r = summary["result"]
            rows[feedback] = dict(**check, committed=r["committed"], candidate=r["candidate"],
                                  trials=[t["edit"] for t in r["trials"]],
                                  lost_ids=[p["id"] for p in r["pairs"] if p["before"] and not p["after"]],
                                  safe_repair=r["success"], one_shot_success=r["one_shot"]["success"],
                                  search_success=r["baseline"]["success"])
        _require(matched[0] == matched[1] and rows.keys() == {"totals", "pairs"},
                 "require identical task, actor label, transport, timeout and limits with totals vs pairs")
        a, b = rows["totals"]["candidate"], rows["pairs"]["candidate"]
        return dict(arms=rows, same_candidate=None if a is None or b is None else a == b,
                    both_abstained=a is None and b is None,
                    scope="Two recorded decisions. Actor labels are supplied by the operator. "
                          "Editor compute and independence are unverified.")
