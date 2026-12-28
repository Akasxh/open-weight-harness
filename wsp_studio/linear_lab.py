"""Search one small linear classifier, then ask the local host to verify a sparse edit."""
from __future__ import annotations

from argparse import ArgumentParser
from hashlib import sha256
import math
from pathlib import Path
import sys

from . import host, linear_search
from .agent import EditorSession
from .editor import _private, _watch, _write
from .record import MAX_EXPORT, Run, canonical, inspect_run, parse, payload, tally
from .tensors import Weights
from .viewer import html


_FORMAT = "wsp.solve.v1"
_META = dict(task="solve", title="Search sparse classifier edits", model="Linear classifier",
             actor="Scripted affine search · no model calls", kind="Controller",
             goal="Improve target hits without losing any originally correct protected row.")
_LIMITS = dict(tries=1, turns=3)


def _require(ok, message="solver verification failed"):
    if not ok:
        raise ValueError(message)


def _sha(raw):
    return sha256(raw).hexdigest()


def _input(task, cells):
    _require(type(cells) is int and cells in (1, 2), "choose one or two cells")
    raw = host._read(task)
    obj = parse(raw.decode("utf8"))
    linear_search._task(obj)  # Enforce the smaller search limits before creating any files.
    return raw, obj


def _open_event(obj, cells):
    return dict(action="open", title="Freeze the original classifier and all assignments",
                note="Consider every allowed coordinate set and target subset, including the empty sets.",
                metrics={"Rows": len(obj["rows"]), "Features": len(obj["weight"]),
                         "Classes": len(obj["weight"][0]), "Cell limit": cells})


def _search_event(result):
    cost = result["cost"]
    return dict(action="measure", title="Intersect the exact score constraints",
                note="Each feasible region supplies one witness. Charge cached and discarded witnesses. "
                     "Accept a float64 grade only when the two scoring methods agree.",
                cost=cost, metrics={"Coordinate sets": cost["supports"], "Systems": cost["systems"],
                                    "Feasible systems": cost["feasible_systems"],
                                    "Proposed cells": len(result["edits"])})


def _decision_event(proof, pairs):
    saved = proof["decision"] == "saved"
    groups = proof["counts"]["groups"]
    return dict(action="decide", title="Verified the saved patch and its inverse" if saved
                else "Abstained after checking the original classifier",
                note="Each line compares the same assignment with its original prediction. "
                     "The host stream accounts for trial and export scoring separately.",
                tags={"Decision": proof["decision"], "Host": proof["host"]["id"]},
                cost=proof["cost"]["verification"], pairs=pairs,
                metrics={"Target gain": groups["target"]["after_correct"] - groups["target"]["before_correct"],
                         "Protected losses": groups["protected"]["lost"]},
                plots=[dict(title="Correct predictions by assignment · 1 correct, 0 wrong",
                            x=["Original", "Saved" if saved else "Unchanged"],
                            y=[r["id"] for r in pairs],
                            z=[[int(r["before"]), int(r["after"])] for r in pairs])])


def _submit(out, cells, edits):
    with EditorSession(out / "task.json", root=out / "display", out=out / "operator",
                       **_LIMITS, cells=cells, scripted=True) as session:
        if edits:
            trial = session.send("try", edits=edits)
            _require(trial["ok"] and not trial["done"] and trial["eligible"], "host refused the trial")
            kept = session.send("retain")
            _require(kept["ok"] and not kept["done"] and kept["current"] == trial["candidate"])
        end = session.send("finish" if edits else "abstain")
        _require(end["ok"] and end["done"])
        return end


def _predictions(obj, weight):
    """Recount with scalar dot products in assignment order, including low-index ties."""
    result = {}
    columns = list(zip(*weight.tolist(), strict=True))
    for row in obj["rows"]:
        logits = [math.fsum(float(x) * w for x, w in zip(row["x"], col, strict=True))
                  for col in columns]
        _require(all(map(math.isfinite, logits)))
        result[row["id"]] = logits.index(max(logits))
    return result


def _work(search, verification, host_cost=None):
    extra = sum(verification.values())
    cost = dict(search=search, verification=verification,
                logical_rows=search["logical_rows"] + extra,
                physical_rows=search["physical_rows"] + extra)
    if host_cost is not None:
        cost.update(host=host_cost, logical_rows=cost["logical_rows"] + host_cost["logical_rows"],
                    physical_rows=cost["physical_rows"] + host_cost["started_rows"])
    return cost


def _proof(out, raw, obj, cells, result):
    """Bind the host action log to the selected witness and regrade the on-disk head."""
    file, operator, root = out / "task.json", out / "operator", out / "display"
    _require(host._read(file) == raw, "task snapshot changed")
    replay = host.check(file, operator, root)
    log = host._read(operator / "receipt.json")
    receipt = parse(log)
    edits = result["edits"]
    saved = bool(edits)
    decision = "saved" if saved else "abstained"
    _require(replay["status"] == "verified" and replay["decision"] == decision
             and result["status"] == ("proposed" if saved else "abstained"))
    _require(receipt["scripted"] is True and receipt["limits"] == dict(_LIMITS, cells=cells))
    base = Weights({host._SITE: host._load(file).weight})
    _require(base.digest == replay["base"])
    before = _predictions(obj, base[host._SITE])
    after = before
    actions = [dict(op="abstain")]
    if saved:
        proposed = base[host._SITE].copy()
        for i, j, value in edits:
            proposed[i, j] = value
        patch = base.propose({host._SITE: proposed})
        actions = [dict(op="try", parent=base.digest, edits=edits),
                   dict(op="retain", patch=patch.digest), dict(op="finish")]
        head = Weights.load(operator / "head.npz")
        _require(patch.result == head.digest == replay["current"])
        after = _predictions(obj, head[host._SITE])
    _require(canonical(receipt["actions"]) == canonical(actions) and result["predictions"] == after)
    pairs = [dict(id=f"row-{i:03d}", group=r["group"], before=before[r["id"]] == r["y"],
                  after=after[r["id"]] == r["y"]) for i, r in enumerate(obj["rows"], 1)]
    counts = tally(pairs)
    targets, protected = (counts["groups"][k] for k in ("target", "protected"))
    _require(counts == replay["counts"] and not protected["lost"]
             and (targets["after_correct"] > targets["before_correct"]) == saved
             and targets["after_correct"] == result["target"]
             and protected["after_correct"] == result["protected"])
    verification = dict(host_replay_rows=replay["replay_rows"], recount_rows=len(pairs) * (1 + saved))
    proof = dict(format=_FORMAT, task_sha256=_sha(raw), scripted=True, cells=cells, decision=decision,
                 edits=edits, counts=counts, cost=_work(result["cost"], verification, replay["cost"]),
                 base=base.digest, current=replay["current"],
                 host=dict(id=replay["id"], head=replay["head"], receipt_sha256=_sha(log)),
                 files=replay["files"])
    return proof, pairs


def _complete(out, proof, solver_id, events, *, write):
    """Check every solver event and rebuild the standalone report from both streams."""
    root, page = out / "display", out / "report.html"
    stream = inspect_run(root, solver_id)
    _require(stream["status"] == "completed" and all(stream[k] == v for k, v in _META.items()))
    actual = [{k: v for k, v in event.items() if k not in ("at", "step")} for event in stream["events"]]
    wanted = [dict(dict(note="", metrics={}, cost={}, pairs=[], changes=[], plots=[], tags={}), **event)
              for event in events]
    _require(canonical(actual) == canonical(wanted), "solver event mismatch")
    data = payload(root)
    _require({r["id"]: r["head"] for r in data["runs"]} ==
             {solver_id: stream["head"], proof["host"]["id"]: proof["host"]["head"]})
    raw = html(data)
    if write:
        with _private(page) as f:
            _write(f, raw)
    _require(host._read(page, cap=MAX_EXPORT) == raw, "report mismatch")
    return dict(proof, solver=dict(id=solver_id, head=stream["head"]), report_sha256=_sha(raw))


def _summary(proof, receipt):
    return dict(proof, verified=True, status="verified", receipt_sha256=_sha(receipt))


def run(task, out, *, cells=2, watch=False):
    """Run one scripted search and host verification in a fresh private directory."""
    _require(type(watch) is bool, "watch must be a boolean")
    raw, obj = _input(task, cells)
    out = Path(out)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    root = out / "display"
    phase, result = "snapshot", None
    try:
        root.mkdir(mode=0o700)
        with _private(out / "task.json") as f:
            _write(f, raw)
        with _watch(root, watch) as thread:
            with Run(root, **_META) as view:
                events = [_open_event(obj, cells)]
                view.emit(**events[0])
                phase = "search"
                result = linear_search.search(obj, cells=cells)
                events.append(_search_event(result))
                view.emit(**events[-1])
                _require(result["status"] != "invalid_parent", "unverified parent grade")
                phase = "host"
                end = _submit(out, cells, result["edits"])
                phase = "verification"
                proof, pairs = _proof(out, raw, obj, cells, result)
                _require(all(proof["host"][k] == end[k] for k in ("id", "head"))
                         and proof["decision"] == end["decision"])
                events.append(_decision_event(proof, pairs))
                view.emit(**events[-1])
            phase = "receipt"
            proof = _complete(out, proof, view.id, events, write=True)
            _require(host._read(task) == raw, "source changed during search")
            host._new(out / "receipt.json", proof)
            receipt = host._read(out / "receipt.json")
            _require(receipt == canonical(proof) + b"\n")
            if thread is not None:
                print("Decision", proof["decision"], "· Ctrl-C to stop the viewer.",
                      file=sys.stderr, flush=True)
                try:
                    thread.join()
                except KeyboardInterrupt:
                    pass
        return _summary(proof, receipt)
    except BaseException:
        try:
            host._new(out / "failure.json", dict(phase=phase, search=result["cost"] if result else None))
        except OSError:
            pass
        raise


def check(task, out, *, expected=None):
    """Read-only replay. Supply an independently retained receipt SHA-256 to pin the run."""
    out = Path(out)
    failed = out / "failure.json"
    _require(not failed.exists() and not failed.is_symlink(), "failed solver run")
    _require(all(p.is_dir() and not p.is_symlink() for p in (out, out / "operator", out / "display")))
    receipt = host._read(out / "receipt.json")
    _require(expected is None or _sha(receipt) == expected, "receipt differs from supplied digest")
    saved = parse(receipt)
    _require(type(saved) is dict and saved.get("format") == _FORMAT, "invalid solver receipt")
    cells = saved.get("cells")
    raw, obj = _input(task, cells)
    _require(_sha(raw) == saved.get("task_sha256"), "source differs from receipt")
    result = linear_search.search(obj, cells=cells)
    proof, pairs = _proof(out, raw, obj, cells, result)
    events = [_open_event(obj, cells), _search_event(result), _decision_event(proof, pairs)]
    proof = _complete(out, proof, saved["solver"]["id"], events, write=False)
    _require(receipt == canonical(proof) + b"\n" and host._read(task) == raw,
             "solver receipt failed replay")
    extra = _work(result["cost"], proof["cost"]["verification"])
    return dict(_summary(proof, receipt), check_cost=extra)


def main(argv=None):
    parser = ArgumentParser(prog="weightloom solve", description=__doc__, allow_abbrev=False)
    parser.add_argument("task", type=Path, metavar="FILE", help="small v1 linear classifier task")
    parser.add_argument("out", type=Path, metavar="OUT", help="new run folder, or previous folder for --check")
    parser.add_argument("--cells", type=int, choices=(1, 2), help="replacement limit (default 2)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--watch", action="store_true", help="open a read-only loopback viewer")
    mode.add_argument("--check", action="store_true", help="recount an existing run without writing")
    parser.add_argument("--receipt-sha256", metavar="HASH", help="trusted solver receipt digest for --check")
    args = parser.parse_args(argv)
    if args.check and args.cells is not None:
        parser.error("--check uses the recorded cell limit")
    if not args.check and args.receipt_sha256 is not None:
        parser.error("--receipt-sha256 requires --check")
    try:
        if args.check:
            summary = check(args.task, args.out, expected=args.receipt_sha256)
        else:
            summary = run(args.task, args.out, cells=args.cells or 2, watch=args.watch)
        print(canonical(summary).decode("ascii"))
        return 0 if summary["decision"] == "saved" else 1
    except (Exception, KeyboardInterrupt):
        print("Solver or verification failed. Withhold any artifacts.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
