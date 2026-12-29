"""Drive one public linear-head task with a bounded JSON actor."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import os
import select
import sys
import time

from . import host
from .agent import EditorSession
from .record import Run, canonical, inspect_run, parse
from .viewer import export


_LINE = 65536
_SOURCES = {
    "local": "Local model · operator metered",
    "external": "External actor · identity and usage unverified",
    "scripted": "Scripted test · no model calls",
}
_ACTIONS = {
    "try": {"op": "try", "edits": [["feature", "class", "value"]]},
    "save": {"op": "save"},
    "abstain": {"op": "abstain"},
}
_RULES = [
    "Return exactly one allowed JSON object on one line. No prose, code or extra fields.",
    "Score x @ weight. Highest score wins, lowest class index wins ties. Margin is y minus best rival.",
    "Each try replaces 1 or 2 distinct cells of the ORIGINAL weight with new finite numbers. "
    "Use zero-based integer feature and class indices. Values are absolute, not deltas.",
    "A new try discards the pending trial. Repeating any replacement set ends the session as failed, "
    "even with reordered cells or +0 instead of -0. Unchanged cells are invalid.",
    "Save keeps only the pending trial, subject to the host gate. Abstain ends without saving.",
    "Trial pairs are [row ID, original correct, trial correct]. Calls left includes this call.",
]


class _Stop(Exception):
    """Controller-owned reason codes. Never use a provider's exception text."""


def _private(path):
    return open(path, "xb", opener=lambda p, flags: os.open(p, flags, 0o600))


def _write(stream, data):
    stream.write(data)
    stream.flush()
    os.fsync(stream.fileno())


def _action(raw, allowed, weight, seen):
    if type(raw) is not str:
        raise _Stop("invalid_action")
    line = raw.removesuffix("\r\n") if raw.endswith("\r\n") else raw.removesuffix("\n")
    try:
        if len(raw.encode()) > _LINE or "\n" in line or "\r" in line:
            raise _Stop("invalid_frame")
        action = parse(line)
    except (ValueError, RecursionError):
        raise _Stop("invalid_action") from None
    if type(action) is not dict or action.get("op") not in allowed:
        raise _Stop("illegal_action")
    op = action["op"]
    if action.keys() != _ACTIONS[op].keys():
        raise _Stop("invalid_action")
    if op == "try":
        edits = action["edits"]
        if type(edits) is not list or not 1 <= len(edits) <= 2:
            raise _Stop("invalid_edits")
        cells = {}
        for edit in edits:
            if type(edit) is not list or len(edit) != 3:
                raise _Stop("invalid_edits")
            i, j, value = edit
            if (type(i) is not int or type(j) is not int or not host._number(value)
                    or not 0 <= i < len(weight) or not 0 <= j < len(weight[i])
                    or (i, j) in cells or weight[i][j] == value):
                raise _Stop("invalid_edits")
            cells[i, j] = float(value)
        # Match float64 replacement semantics, including signed zero.
        key = tuple(sorted(cells.items()))
        if key in seen:
            raise _Stop("duplicate_trial")
        seen.add(key)
    return action


def _metadata(actor, key, default):
    """Take a private snapshot, never transport arbitrary metadata to the UI."""
    try:
        value = getattr(actor, key, default)
        if type(value) is type(default):
            return parse(canonical(value))
    except Exception:
        pass
    return default


def _trial_note(counts):
    """Describe the same paired counts in the controller without exposing private IDs."""
    target, protected = (counts["groups"][k] for k in ("target", "protected"))
    before, after = target["before_correct"], target["after_correct"]
    parts = [f"Target hits {before} → {after}."]
    lost = protected["lost"]
    if lost:
        parts.append("One protected answer became incorrect." if lost == 1 else
                     f"{lost} protected answers became incorrect.")
    elif not protected["before_correct"]:
        parts.append("No original protected hits to check.")
    elif not protected["invalid"]:
        parts.append("All previously correct protected answers stayed correct.")
    if counts["total"]["invalid"]:
        parts.append("Some rows could not be scored.")
    return " ".join(parts)


class _Driver:
    def __init__(self, actor, source, ledger, view):
        self.actor, self.source, self.ledger, self.view = actor, source, ledger, view
        self.calls, self.usage, self.trials = 0, [], []
        self.seen = set()
        self.digest = sha256()

    def log(self, event, **fields):
        data = canonical(dict(event=event, **fields)) + b"\n"
        _write(self.ledger, data)
        self.digest.update(data)

    def ask(self, weight, rows):
        pending = len(self.trials) or None
        allowed = (["try"] if len(self.trials) < 2 else []) + (["save"] if pending else []) + ["abstain"]
        observation = dict(
            turn=self.calls + 1, calls_left=3 - self.calls, tries_left=2 - len(self.trials),
            allowed=allowed, pending=pending, reply=[_ACTIONS[op] for op in allowed],
            goal="Strictly increase total correct targets vs original with zero losses of originally "
                 "correct protected rows. Other protected gains cannot offset a loss. All rows must be graded.",
            rules=_RULES, weight=weight, rows=rows, trials=self.trials,
        )
        prompt = canonical(observation).decode("ascii")
        offset = len(_metadata(self.actor, "usage", []))
        self.calls += 1
        self.log("ask", call=self.calls, text=prompt)
        self.view.emit("request", f"Actor call {self.calls} of 3",
                       "One JSON action requested. No retry on invalid output.", cost={"Actor calls": 1})
        previous = _metadata(self.actor, "last_reply", "")
        started = time.monotonic()
        error = reply = None
        try:
            reply = self.actor(prompt)
        except TimeoutError:
            error = "timeout"
        except EOFError:
            error = "eof"
        except KeyboardInterrupt:
            error = "interrupted"
        except Exception:
            error = "actor_error"
        elapsed = time.monotonic() - started
        raw = _metadata(self.actor, "last_reply", "")
        if error and raw == previous:
            raw = ""  # A wrapper may still expose the previous completed reply.
        usage = _metadata(self.actor, "usage", [])
        item = usage[-1] if len(usage) == offset + 1 and type(usage[-1]) is dict else None
        self.usage.append(item)
        self.log("return", call=self.calls, elapsed_s=elapsed, usage=item, error=error,
                 text=reply if type(reply) is str else None,
                 raw_text=raw if raw and raw != reply else None)
        cost = {"Actor seconds": elapsed}
        for field, name in (("prompt_tokens", "Prompt tokens"), ("generated_tokens", "Generated tokens")):
            value = item.get(field) if self.source == "local" and item else None
            if type(value) is int and 0 <= value <= 2**53 - 1:
                cost[name] = value
            elif self.source != "scripted":
                cost[name + " unknown (calls)"] = 1
        self.view.emit("measure", f"Call {self.calls} ended" if error else f"Call {self.calls} returned",
                       _SOURCES[self.source], cost=cost)
        if error:
            raise _Stop(error)
        return _action(reply, allowed, weight, self.seen)

    def drive(self, session):
        state = session.state
        base = state["base"]

        def send(op, **kwargs):
            result = session.send(op, **kwargs)
            if not result["ok"] or result["done"] != (op in ("abstain", "finish")):
                raise _Stop("host_rejected")
            return result

        def inspect(what, count):
            result = []
            for start in range(0, count, 32):
                result.extend(send("inspect", what=what, start=start, limit=32)["items"])
            return result

        weight = inspect("weights", state["features"])
        rows = inspect("rows", state["rows"])
        ordinals = {r["id"]: i for i, r in enumerate(rows, 1)}
        for i, row in enumerate(rows, 1):
            row["id"] = i
        for _ in range(3):
            action = self.ask(weight, rows)
            if action["op"] == "abstain":
                return send("abstain")
            if action["op"] == "save":
                send("retain")
                return send("finish")
            if session.state["pending"] is not None:
                send("rollback")
            if session.state["current"] != base:
                raise _Stop("parent_changed")
            result = send("try", parent=base, edits=action["edits"])
            pairs = [[ordinals[p["id"]], p["before"], p["after"]] for p in result["pairs"]]
            trial = dict(id=len(self.trials) + 1, edits=action["edits"], eligible=result["eligible"],
                         reasons=result["reasons"], pairs=pairs)
            self.trials.append(trial)
            self.log("trial", trial=trial, head=result["head"])
            public = [dict(id=f"row-{i:03d}", group=rows[i - 1]["group"], before=b, after=a)
                      for i, b, a in pairs]
            counts = result["counts"]["groups"]
            self.view.emit(
                "score", f"Trial {len(self.trials)} " + ("passed checks" if result["eligible"] else "failed checks"),
                _trial_note(result["counts"]),
                tags={"comparison": "Original → pending", "Host": state["id"]},
                metrics={"Target gains": counts["target"]["fixed"], "Target losses": counts["target"]["lost"],
                         "Protected losses": counts["protected"]["lost"]},
                pairs=public)
        raise _Stop("call_limit")


def _execute(out, actor, source, task):
    file, root, operator = out / "task.json", out / "display", out / "operator"
    # Each inspection reads at most 32 rows. Reserve exactly enough additional
    # turns for two attempts, a rollback, a retain and the final decision.
    turns = (len(task.weight) + 31) // 32 + (len(task.x) + 31) // 32 + 5
    session = EditorSession(file, root=root, out=operator, tries=2, turns=turns, cells=2,
                            scripted=source == "scripted")
    view = Run(root, task="editor", kind="Controller", title="Classifier edits",
               actor=_SOURCES[source], model="Public linear head",
               goal="Up to two trials and three calls. The host verifies the edit before saving.")
    with _private(out / "ledger.jsonl") as ledger:
        driver = _Driver(actor, source, ledger, view)
        identity = _metadata(actor, "identity", {})
        driver.log("open", format="wsp.editor.v1", source=source, identity=identity,
                   task_sha256=task.digest, actor_id=view.id)
        final = verified = failure = host_id = None
        try:
            with session:
                host_id = session.state["id"]
                driver.log("host", id=host_id, head=session.state["head"])
                view.emit("open", "Read the original head and public rows",
                          "Each trial starts from the original weights and replaces the pending trial. "
                          "Token totals exclude unknown counts.",
                          tags={"Host": host_id, "Source": _SOURCES[source]})
                final = driver.drive(session)
            verified = host.check(file, operator, root)
            if (verified["status"] != "verified" or verified["head"] != final["head"]
                    or verified["decision"] != final["decision"] or verified["id"] != host_id
                    or verified["cost"]["tries"] != len(driver.trials)):
                raise _Stop("verification_failed")
        except _Stop as exc:
            failure = str(exc)
        except KeyboardInterrupt:
            failure = "interrupted"
        except Exception:
            failure = "verification_failed" if final else "host_error"

        if failure:
            verified = None
        decision = verified["decision"] if verified else "failed"
        if host_id is None:
            # A numerical failure can close the host during the greeting.
            try:
                host_id = session.state["id"]
            except (KeyError, RuntimeError):
                pass
        stream = inspect_run(root, host_id) if host_id else None
        costs = Counter()
        for event in stream["events"] if stream else ():
            costs.update(event["cost"])
        messages = {
            "saved": "Host verified the saved head and inverse patch.",
            "held": "The pending edit failed the host checks. Nothing was exported.",
            "abstained": "The actor explicitly ended without saving.",
            "failed": "The session stopped without a verified decision. Withhold any artifacts.",
        }
        tags = {"Decision": decision, "Host": host_id or "Unavailable"}
        if failure:
            tags["Stopped by"] = failure
        view.emit("fail" if failure else "decide", "Editor decision · " + decision, messages[decision],
                  cost={"Host check rows": verified["replay_rows"]} if verified else {},
                  metrics={"Calls made": driver.calls, "Trials scored": len(driver.trials)}, tags=tags)
        view.finish(failed=bool(failure))
        result = dict(format="wsp.editor.v1", task_sha256=task.digest, decision=decision, failure=failure,
                      calls=driver.calls, trials=len(driver.trials), source=source,
                      actor_id=view.id, actor_head=view.head, host_id=host_id,
                      host_head=stream["head"] if stream else None,
                      host_status=stream["status"] if stream else None, host_cost=dict(costs),
                      verified=verified, usage=driver.usage)
        driver.log("terminal", **result)
    result["ledger_sha256"] = driver.digest.hexdigest()
    result["report"] = export(root, out / "report.html")
    result["report"]["file"] = "report.html"
    host._new(out / "summary.json", result)
    return result


@contextmanager
def _watch(root, enabled):
    if not enabled:
        yield None
        return
    from threading import Thread
    import webbrowser
    from .parallel import server
    with server(root, 0) as httpd:
        thread = Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{httpd.server_port}/"
            print("Open Weight Harness", url, file=sys.stderr, flush=True)
            try:
                webbrowser.open(url, new=2)
            except (webbrowser.Error, OSError):
                pass
            yield thread
        finally:
            httpd.shutdown()
            thread.join()


def run(task, out, actor, *, source="external", watch=False):
    """Run a trusted callable on compact JSON strings. The actor owns its deadline.

    Supplying a local actor is an operator assertion. Only its measured token
    counts, never arbitrary actor metadata, can enter the display.
    """
    if not callable(actor) or source not in _SOURCES or type(watch) is not bool:
        raise ValueError("expected an actor, source and watch flag")
    raw = host._read(task)
    out = Path(out)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    file, root = out / "task.json", out / "display"
    with _private(file) as f:
        _write(f, raw)
    checked = host._load(file)
    root.mkdir(mode=0o700)
    with _watch(root, watch) as thread:
        result = _execute(out, actor, source, checked)
        if thread is not None:
            print("Decision", result["decision"], "· Ctrl-C to stop the viewer.", file=sys.stderr, flush=True)
            try:
                thread.join()
            except KeyboardInterrupt:
                pass
    return result


class _Stdio:
    """One deadline covers writing the observation and reading the complete line."""
    identity = {"transport": "stdio", "identity": "external/unverified", "usage": "unknown"}

    def __init__(self, timeout):
        self.timeout, self.buffer, self.last_reply = timeout, b"", None

    def __call__(self, prompt):
        self.last_reply = None
        until = time.monotonic() + self.timeout
        src, dst = sys.stdin.fileno(), sys.stdout.fileno()
        data = memoryview(prompt.encode("ascii") + b"\n")
        blocking = os.get_blocking(dst)
        try:
            os.set_blocking(dst, False)
            while data:
                left = until - time.monotonic()
                if left <= 0 or not select.select([], [dst], [], left)[1]:
                    raise TimeoutError
                try:
                    data = data[os.write(dst, data):]
                except BlockingIOError:
                    continue
        finally:
            os.set_blocking(dst, blocking)
        while b"\n" not in self.buffer:
            self.last_reply = self.buffer.decode("utf8", "surrogateescape") or None
            if len(self.buffer) >= _LINE:
                raise ValueError("action line too long")
            left = until - time.monotonic()
            if left <= 0 or not select.select([src], [], [], left)[0]:
                raise TimeoutError
            piece = os.read(src, min(4096, _LINE - len(self.buffer)))
            if not piece:
                raise EOFError
            self.buffer += piece
        line, _, self.buffer = self.buffer.partition(b"\n")
        self.last_reply = (line + b"\n").decode("utf8", "surrogateescape")
        return self.last_reply


class _Parser(ArgumentParser):
    def error(self, message):
        self.exit(2, "Invalid editor arguments. Use --help for the required flags.\n")


def main(argv=None):
    parser = _Parser(prog="owh editor", description=__doc__, allow_abbrev=False)
    parser.add_argument("task", type=Path)
    parser.add_argument("out", type=Path, help="new private run directory")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stdio", action="store_true", help="exchange one JSON line per turn")
    mode.add_argument("--llama-bin", type=Path, help="trusted local llama.cpp binary directory")
    parser.add_argument("--gguf", type=Path, help="local Qwen3 GGUF file")
    parser.add_argument("--timeout", type=int, default=120, help="transport timeout in seconds, 1–900")
    parser.add_argument("--watch", action="store_true", help="open a read-only loopback viewer")
    args = parser.parse_args(argv)
    if (args.llama_bin is None) != (args.gguf is None) or not 1 <= args.timeout <= 900:
        parser.error("invalid actor or deadline")
    try:
        if args.stdio:
            result = run(args.task, args.out, _Stdio(args.timeout), watch=args.watch)
        else:
            from .local_editor import LocalActor
            with LocalActor(args.llama_bin, args.gguf, timeout=args.timeout) as actor:
                result = run(args.task, args.out, actor, source="local", watch=args.watch)
        summary = {k: result[k] for k in ("decision", "failure", "calls", "trials", "host_id", "actor_id")}
        print(canonical(summary).decode(), file=sys.stderr if args.stdio else sys.stdout, flush=True)
        return int(result["decision"] != "saved")
    except (Exception, KeyboardInterrupt):
        print("Editor setup or recording failed. Withhold any artifacts.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
