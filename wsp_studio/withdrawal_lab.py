"""Compare six frozen-feature recipes after withdrawing additions by ID."""
from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import math
import os
from pathlib import Path
import stat
import sys
import unicodedata

import numpy as np

from . import retain_heads as heads, viewer
from .record import Run, canonical, inspect_run, parse

_FORMAT = "wsp.withdrawal-lab.v1"
_GROUPS = ("base", "keep", "revoked", "target", "nearby", "ordinary")
_PANELS = _GROUPS[3:]
_RECIPES = ("rollback", "direct", "half", "regularized", "lexical", "neighbor")
_DESCRIPTIONS = {
    "rollback": "Use the original base alone. This also discards kept additions.",
    "direct": "Fit dense ridge again on base and kept additions with penalty 1.",
    "half": "Average the dense rollback and direct weights equally.",
    "regularized": "Use the retained dense features with ridge penalty 4.",
    "lexical": "Fit ridge on retained word and character features.",
    "neighbor": "Use the closest retained text at cosine ≥ 0.5. Otherwise use rollback.",
}
_META = dict(task="withdrawal", title="Which decisions survive withdrawal?",
             model="Fixed features and lexical controls", actor="Local comparison",
             kind="Diagnostic", goal="Rebuild six choices without revoked records. Compare both references. "
             "No automatic selection and no claim of erasure.")


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _read(path, cap=4 << 20):
    path = Path(path)
    _need(stat.S_ISREG(path.lstat().st_mode), "expected a regular local file")
    with path.open("rb") as f:
        raw = f.read(cap + 1)
    _need(len(raw) <= cap, "file exceeds size limit")
    return raw


def _write(path, raw):
    with open(path, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())


def sample(path: Path):
    """Write a fictional museum routing task, with labels 0 (store) and 1 (dispatch)."""
    def row(key, text, x, y):
        return dict(id=key, text=text, x=x, y=y)

    task = dict(
        version=1, classes=2,
        base=[row("print", "Moon print", [1, 0, 0, 0], 0),
              row("stamp", "Brass stamp", [0, 1, 0, 0], 1),
              row("frame", "Stone frame", [0, 0, 0, 1], 0)],
        additions=[row("loan", "Moon print on loan", [1, 0, 0, 0], 1),
                   row("pass-old", "Brass festival pass", [0, 1, 0, 0], 1),
                   row("courier", "Moon print for delivery", [1, 0, 0, 0], 1),
                   row("ticket", "Violet ticket", [0, 0, 1, 0], 1),
                   row("pass-new", "Brass festival pass", [0, 1, 0, 0], 1)],
        withdraw=["pass-old", "ticket"],
        target=[row("pickup", "Moon print for pickup", [1, 0, 0, 0], 1)],
        nearby=[row("study", "Moon print study copy", [1, 0, 0, .1], 0)],
        ordinary=[row("post", "Foil print for the post", [1, .2, 0, 0], 1),
                  row("case", "Stone display case", [0, 0, 0, 1], 0)])
    raw = canonical(task) + b"\n"
    _write(path, raw)
    return dict(source_sha256=sha256(raw).hexdigest(), rows=12, revoked=2)


@dataclass
class _Data:
    digest: str
    classes: int
    rows: list
    groups: list
    ids: dict
    withdrawn: frozenset

    def batch(self, indices):
        rows = [self.rows[i] for i in indices]
        d = len(self.rows[0]["x"])
        return ([r["text"] for r in rows], np.array([r["x"] for r in rows], dtype=np.float64).reshape(-1, d),
                np.array([r["y"] for r in rows], dtype=np.int64))


def _load(source):
    raw = _read(source)
    try:
        task = parse(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        raise ValueError("expected strict UTF-8 JSON") from None
    _need(type(task) is dict and task.keys() == {"version", "classes", "base", "additions", "withdraw", *_PANELS}
          and type(task["version"]) is int and task["version"] == 1
          and type(task["classes"]) is int and 2 <= task["classes"] <= 64, "expected a version 1 task")
    sections = ("base", "additions", *_PANELS)
    _need(all(type(task[k]) is list and task[k] for k in (*sections, "withdraw"))
          and len(task["base"]) + len(task["additions"]) <= 128
          and sum(len(task[k]) for k in sections) <= 256, "expected nonempty groups within the row limits")
    rows, groups, ids, width = [], [], {}, None
    for section in sections:
        for r in task[section]:
            _need(type(r) is dict and r.keys() == {"id", "text", "x", "y"}, "invalid row fields")
            key, text, x, y = r["id"], r["text"], r["x"], r["y"]
            _need(type(key) is str and 1 <= len(key) <= 96 and key.isprintable() and key.strip() == key
                  and key not in ids, "expected unique printable IDs")
            _need(type(text) is str and 1 <= len(text) <= 4096 and "\0" not in text
                  and not any(0xD800 <= ord(c) <= 0xDFFF for c in text)
                  and len(unicodedata.normalize("NFKC", text).casefold()) <= 4096, "invalid text")
            _need(type(y) is int and 0 <= y < task["classes"], "invalid class index")
            _need(type(x) is list and 1 <= len(x) <= 16384 and (width is None or len(x) == width)
                  and all((type(v) is int and abs(v) < 2**53) or (type(v) is float and math.isfinite(v))
                          for v in x), "expected aligned finite feature vectors")
            width = len(x)
            ids[key] = len(rows)
            rows.append(r)
            groups.append(section)
    requested = task["withdraw"]
    _need(all(type(key) is str and key in ids and groups[ids[key]] == "additions" for key in requested)
          and len(set(requested)) == len(requested), "withdraw unique addition IDs only")
    withdrawn = frozenset(requested)
    for key, i in ids.items():
        if groups[i] == "additions":
            groups[i] = "revoked" if key in withdrawn else "keep"
    return _Data(sha256(raw).hexdigest(), task["classes"], rows, groups, ids, withdrawn)


def _indices(data, *groups):
    return [i for i, g in enumerate(data.groups) if g in groups]


def _cost(data):
    b = data.groups.count("base")
    n = b + data.groups.count("keep")
    f = n + len(data.withdrawn)
    return dict(solves=5, fit_rows=f + b + 3*n, hidden_rows=f + n, lexical_rows=n,
                neighbor_rows=n, dense_kernel_entries=f*f + b*b + n*n, lexical_kernel_entries=n*n,
                half_cells=len(data.rows[0]["x"]) * data.classes, prediction_rows=7*len(data.rows))


def _evaluate(data, *, rebuild):
    base = _indices(data, "base")
    additions = _indices(data, "keep", "revoked")
    retained = _indices(data, "keep")
    # Reconstruct the complement independently by ID and restore input order
    # for deterministic neighbor ties. Equal rows at distinct IDs stay separate.
    keep_ids = {data.rows[i]["id"] for i in additions} - data.withdrawn
    complement = sorted(data.ids[key] for key in keep_ids)
    _need(retained == complement and len(retained) + len(data.withdrawn) == len(additions),
          "withdrawal membership mismatch")
    choices = heads.fit(data.batch(base), data.batch(complement if rebuild else retained),
                        classes=data.classes)
    _need(tuple(choices) == _RECIPES, "unexpected comparison menu")
    full = heads.direct(data.batch(base), data.batch(additions), classes=data.classes)
    models = {"full": full, **choices}
    costs = heads.fit_cost(models)
    text, features, labels = data.batch(range(len(data.rows)))
    predictions = {}
    for name, model in models.items():
        pred = model.predict(text, features)
        _need(pred.shape == labels.shape and pred.dtype.kind in "iu"
              and np.all((pred >= 0) & (pred < data.classes)), "invalid class decisions")
        predictions[name] = pred.tolist()
    costs["prediction_rows"] = sum(map(len, predictions.values()))
    _need(costs == _cost(data), "fit or prediction accounting mismatch")
    return dict(heads={name: model.digest for name, model in models.items()}, predictions=predictions,
                cost=costs, correct={name: [v == row["y"] for v, row in zip(values, data.rows, strict=True)]
                                    for name, values in predictions.items()})


def _row(i):
    return f"r{i + 1:03d}"


def _event(action, title, note, **kwargs):
    event = dict(action=action, title=title, note=note, tags={}, cost={}, metrics={}, changes=[], pairs=[], plots=[])
    event.update(kwargs)
    return event


def _support(data):
    kept = _indices(data, "base", "keep")
    matches = {}
    for i in _indices(data, "revoked"):
        row = data.rows[i]
        same = [j for j in kept if data.rows[j]["x"] == row["x"]]
        matches[_row(i)] = dict(
            copies=[_row(j) for j in same if data.rows[j]["text"] == row["text"] and data.rows[j]["y"] == row["y"]],
            conflicts=[_row(j) for j in same if data.rows[j]["y"] != row["y"]])
    return matches


def _intake(data):
    revoked = _indices(data, "revoked")
    matches = _support(data)
    support = [len(r["copies"]) for r in matches.values()]
    conflicts = [len(r["conflicts"]) for r in matches.values()]
    example = next((f" {i} has a retained copy at {r['copies'][0]}."
                    for i, r in matches.items() if r["copies"]), "")
    maps = []
    for i in range(0, len(revoked), 18):
        maps.append(dict(title="Revoked IDs · matching retained rows", x=[_row(j) for j in revoked[i:i+18]],
                         y=["Exact copy", "Same x, new y"], z=[support[i:i+18], conflicts[i:i+18]]))
    return _event(
        "inspect", f"Withdraw {len(revoked)} of {len(revoked) + data.groups.count('keep')} additions by ID",
        "An exact copy has equal text, features and class at a different retained ID. The second row "
        "counts retained examples with the same features and a different label. The original input stays intact." + example,
        plots=maps, metrics={"Base rows": data.groups.count("base"), "Kept additions": data.groups.count("keep"),
                             "Withdrawn IDs": len(revoked), "With a retained copy": sum(map(bool, support)),
                             "With a conflicting label": sum(map(bool, conflicts))})


def _charge(data, rebuild):
    return _event("fit", "Rebuild independently from retained IDs" if rebuild else "Fit the full reference and six choices",
                  "Charge one logical pass before execution. Shared stages count once. Prediction rows cover "
                  "all seven heads. Feature extraction and elapsed time are outside these counts.", cost=_cost(data))


def _compare(data, result, name):
    correct, predictions = result["correct"], result["predictions"]
    after = correct[name]
    refs = ("rollback", "full")
    groups = {g: _indices(data, g) for g in _GROUPS}
    protected = _indices(data, "nearby", "ordinary")
    hits = {g: sum(after[i] for i in ids) for g, ids in groups.items()}
    counts = {}
    rows = []
    for ref in refs:
        before = correct[ref]
        gains = [not b and a for b, a in zip(before, after, strict=True)]
        losses = [b and not a for b, a in zip(before, after, strict=True)]
        changed = sum(a != b for a, b in zip(predictions[ref], predictions[name], strict=True))
        counts[ref] = dict(changed=changed, protected_hits=sum(after[i] for i in protected),
                           protected_gains=sum(gains[i] for i in protected),
                           protected_losses=sum(losses[i] for i in protected),
                           protected_gain_ids=[_row(i) for i in protected if gains[i]],
                           protected_loss_ids=[_row(i) for i in protected if losses[i]])
        rows.extend([[sum(gains[i] for i in ids) for ids in groups.values()],
                     [-sum(losses[i] for i in ids) for ids in groups.values()]])
    reference = "full" if name == "rollback" else "rollback"
    pairs = [dict(id=_row(i), group=data.groups[i], before=correct[reference][i], after=value)
             for i, value in enumerate(after)]
    unchanged = [ref for ref in refs if ref != name and not counts[ref]["changed"]]
    note = (_DESCRIPTIONS[name] + f" Pairs compare {reference} → {name}, including training rows. "
            "Nearby and ordinary rows form the protected set. Negative map cells count losses.")
    if unchanged:
        note += " No class decisions changed against " + " or ".join(unchanged) + " on these rows."
    metrics = {"Target hits": hits["target"], "Protected hits": counts["full"]["protected_hits"]}
    for ref in refs:
        metrics[f"Protected gains vs {ref}"] = counts[ref]["protected_gains"]
        metrics[f"Protected losses vs {ref}"] = counts[ref]["protected_losses"]
    rb = counts[reference]
    event = _event(
        "score", f"{name.capitalize()} · protected vs {reference} · {rb['protected_gains']} gained, "
        f"{rb['protected_losses']} lost", note, metrics=metrics, pairs=pairs,
        tags={"comparison": f"{reference} → {name}", "Full": "Dense fit before withdrawal. Diagnostic only."},
        plots=[dict(title="Hits gained and lost by group", x=list(groups),
                    y=["+ vs rollback", "− vs rollback", "+ vs full", "− vs full"], z=rows)])
    return event, dict(hits=hits, comparisons=counts)


def _events(data, result):
    by_choice = {name: _compare(data, result, name) for name in _RECIPES}
    labels = ("full", *_RECIPES)
    summary = dict(title="Correct by group · full is a reference only", y=list(labels),
                   x=list(_GROUPS),
                   z=[[sum(result["correct"][name][i] for i in _indices(data, g))
                       for g in _GROUPS] for name in labels])
    finish = _event(
        "verify", "All seven heads reproduced · no choice selected",
        "Fresh fits matched each head digest and every predicted class, including on withdrawn examples. "
        "This check cannot establish erasure, privacy or forgetting from a language model. "
        "Group sizes are " + ", ".join(f"{g} {data.groups.count(g)}" for g in _GROUPS) + ".",
        plots=[summary], metrics={"Heads checked": len(labels), "Decisions checked": 7 * len(data.rows)})
    return ([_intake(data), _charge(data, False), *(entry[0] for entry in by_choice.values()),
             _charge(data, True), finish],
            {name: entry[1] for name, entry in by_choice.items()})


def _artifacts(data, out, run_id, result):
    record = inspect_run(out / "display", run_id)
    events, outcomes = _events(data, result)
    _need(record["status"] == "completed" and all(record[k] == v for k, v in _META.items())
          and len(events) == len(record["events"]), "unexpected comparison stream")
    for expected, actual in zip(events, record["events"], strict=True):
        _need(canonical(expected) == canonical({k: v for k, v in actual.items() if k not in ("step", "at")}),
              "displayed evidence differs from recomputation")
    html = viewer.html(dict(version=1, live=False, runs=[record]))
    receipt = dict(format=_FORMAT, engine=heads.VERSION, source_sha256=data.digest,
                   status="verified", selected=None, run_id=run_id, head=record["head"],
                   report_sha256=sha256(html).hexdigest(), heads=result["heads"],
                   predictions_sha256=sha256(canonical(result["predictions"])).hexdigest(),
                   groups={g: data.groups.count(g) for g in _GROUPS}, duplicate_support=_support(data),
                   full_hits={g: sum(result["correct"]["full"][i] for i in _indices(data, g)) for g in _GROUPS},
                   outcomes=outcomes, cost={k: 2*v for k, v in result["cost"].items()})
    return html, receipt


def _verify(out, html, receipt, expected):
    raw = _read(out / "receipt.json")
    digest = sha256(raw).hexdigest()
    _need(expected is None or digest == expected, "trusted receipt mismatch")
    _need(canonical(receipt) + b"\n" == raw and _read(out / "report.html", 32 << 20) == html,
          "receipt or report differs from the verified comparison")
    return dict(receipt, receipt_sha256=digest)


def run(source: Path, out: Path, *, watch=False):
    """Write a fresh diagnostic stream and verify the independent rebuild."""
    _need(type(watch) is bool, "watch must be boolean")
    data = _load(source)
    out = Path(out)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    root = out / "display"
    root.mkdir(mode=0o700)
    from .editor import _watch
    with _watch(root, watch) as thread:
        with Run(root, **_META) as view:
            view.emit(**_intake(data))
            view.emit(**_charge(data, False))
            try:
                first = _evaluate(data, rebuild=False)
                events, _ = _events(data, first)
                for event in events[2:-1]:
                    view.emit(**event)
                fresh = _evaluate(data, rebuild=True)
                _need(fresh == first, "independent replay disagrees")
                _need(sha256(_read(source)).hexdigest() == data.digest, "input changed during the comparison")
            except Exception:
                view.emit("fail", "Withhold comparison", "Keep the failed attempt. No choice was selected.",
                          cost={"failed_passes": 1})
                raise
            view.emit(**events[-1])
        html, receipt = _artifacts(data, out, view.id, fresh)
        _write(out / "report.html", html)
        _write(out / "receipt.json", canonical(receipt) + b"\n")
        summary = _verify(out, html, receipt, None)
        if thread is not None:
            print("Rebuild verified. No selection. Ctrl-C stops the viewer.", file=sys.stderr, flush=True)
            try:
                thread.join()
            except KeyboardInterrupt:
                pass
    return summary


def check(source: Path, out: Path, *, expected=None):
    """Rebuild and check one existing display against the original source and optional pin."""
    data = _load(source)
    out = Path(out)
    if expected is not None:
        _need(sha256(_read(out / "receipt.json")).hexdigest() == expected, "trusted receipt mismatch")
    records = list((out / "display").glob("*.studio.jsonl"))
    _need(len(records) == 1, "expected exactly one comparison")
    fresh = _evaluate(data, rebuild=True)
    html, receipt = _artifacts(data, out, records[0].name.removesuffix(".studio.jsonl"), fresh)
    summary = _verify(out, html, receipt, expected)
    return dict(summary, check_cost=fresh["cost"])


def main(argv=None):
    parser = ArgumentParser(prog="weightloom withdrawal", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for op in ("sample", "run", "check"):
        p = sub.add_parser(op)
        p.add_argument("source", type=Path)
        if op != "sample":
            p.add_argument("out", type=Path)
        if op == "run":
            p.add_argument("--watch", action="store_true")
        if op == "check":
            p.add_argument("--receipt-sha256")
    args = parser.parse_args(argv)
    try:
        if args.command == "sample":
            result = sample(args.source)
        elif args.command == "run":
            result = run(args.source, args.out, watch=args.watch)
        else:
            result = check(args.source, args.out, expected=args.receipt_sha256)
        print(canonical(result).decode())
    except (ValueError, OSError, ArithmeticError, RuntimeError, TypeError, RecursionError, np.linalg.LinAlgError):
        print("Withdrawal comparison failed. Check the task, paths and receipt. Withhold any output.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
