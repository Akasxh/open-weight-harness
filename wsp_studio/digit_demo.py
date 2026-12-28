"""A reproducible classifier deletion example on UCI handwritten digit features.

This module never fetches data, edits the archive, authorizes deployment or
claims data erasure. A receipt check reads committed bytes, without retraining.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import re
import stat
import sys

import numpy as np

from . import digit_data, impact, tensors, unlearn
from .record import Run, canonical, inspect_run, parse
from .viewer import export

KEYS = tuple(f"D{i:02d}" for i in range(1, 49))
HEADS = ("parent", *KEYS)
TOLERANCE = 1e-8
_FORMAT = "wsp.digit-impact.v1"


def _need(value, reason):
    if not value:
        raise ValueError(reason)


def _hash(data):
    return sha256(data).hexdigest()


def _write(path, raw):
    with open(path, "xb", opener=lambda name, flags: os.open(name, flags | os.O_NOFOLLOW, 0o600)) as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return _hash(raw)


def _read(path, limit):
    info = path.lstat()
    _need(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and 0 < info.st_size <= limit,
          "invalid artifact")
    with open(path, "rb", opener=lambda name, flags: os.open(name, flags | os.O_NOFOLLOW)) as stream:
        _need(os.path.samestat(info, os.fstat(stream.fileno())), "artifact changed")
        raw = stream.read(limit+1)
    _need(len(raw) == info.st_size, "artifact size changed")
    return raw


def _features(records):
    pixels = np.asarray([r["pixels"] for r in records], dtype=np.float64)
    return np.column_stack((pixels / 16.0, np.ones(len(records))))


def _store(folder, key, weight):
    _need(weight.dtype == np.float64 and weight.shape == (65, 10) and np.isfinite(weight).all(),
          "invalid head")
    stream = BytesIO()
    np.save(stream, weight, allow_pickle=False)
    name = folder / (key + ".npy")
    pin = _write(name, stream.getvalue())
    raw = _read(name, 8192)
    _need(_hash(raw) == pin, "head changed")
    saved = np.load(BytesIO(raw), allow_pickle=False)
    _need(saved.shape == weight.shape and saved.dtype == weight.dtype and
          weight.tobytes() == saved.tobytes(), "stored values changed")
    return saved, pin


def _verify(weight, fresh, tx, labels):
    _need(fresh.shape == weight.shape and np.isfinite(fresh).all(), "invalid reference")
    candidate = tx @ weight
    ref = tx @ fresh
    w_error = float(np.max(np.abs(weight - fresh)))
    s_error = float(np.max(np.abs(candidate - ref)))
    _need(w_error <= TOLERANCE and s_error <= TOLERANCE, "retained-only fit mismatch")
    a, b = impact.facts(candidate, labels), impact.facts(ref, labels)
    _need(all(a[k] == b[k] for k in ("winners", "hits", "ties")),
          "winner, strict correctness or first tie changed")
    return candidate, w_error, s_error, a


def _frozen(x):
    out = x.view()
    out.flags.writeable = False
    return out


def _measure(inputs, requests, store, trace, bill, observer):
    train, test = inputs
    x, tx = _features(train), _features(test)
    y = np.eye(10)[[r["label"] for r in train]]
    ty = np.asarray([r["label"] for r in test])
    ids = [r["id"] for r in test]
    indices = {r["id"]: i for i, r in enumerate(train)}
    _need(len(train) == len(indices) == 384 and len(test) == len(set(ids)) == 160 and
          [len(r) for r in requests] == [1]*16+[4]*16+[19]*16 and
          [i for row in requests for i in row] == list(indices), "unexpected population")
    if observer is not None:
        observer.freeze(inputs, requests)
    bill("parent", "prepare", statistics_rows=len(x), gram_solves=1)
    gram = x.T @ x
    cross = x.T @ y
    parent = np.linalg.solve(gram + np.eye(x.shape[1]), cross)
    bill("parent", "save", serializations=1, reloads=1)
    initial, parent_pin = _store(store, "parent", parent)
    bill("parent", "reference", reference_rows=len(x), reference_fits=1)
    reference = unlearn.ridge_fit(x, y)
    bill("parent", "score", saved_test_rows=len(test), reference_test_rows=len(test))
    scores, we, se, flags = _verify(initial, reference, tx, ty)
    trace.emit("inspect", "Start with the same classifier each time",
               "A strict hit must beat every other digit. Each request removes a different set of "
               "training rows. The 160 test images are shared by all requests.",
               metrics={"Correct":sum(flags["hits"]), "Ties":sum(flags["ties"])},
               cost={"Fit rows":2*len(x), "Scored rows":2*len(test), "Saved heads":1},
               tags={"Parent file":parent_pin, "Source":"UCI Optical Recognition of Handwritten Digits"})
    data = dict(format=_FORMAT, train=train, test=test,
                parent=dict(weights=initial.tolist(), scores=scores.tolist()), requests=[])
    pinned = {"parent":parent_pin}
    counts = []
    for key, group in zip(KEYS, requests, strict=True):
        subset = [indices[i] for i in group]
        fx, fy = x[subset], y[subset]
        keep = np.ones(len(x), dtype=bool)
        keep[subset] = False
        if observer is not None:
            observer.before(key, *map(_frozen,(gram,initial,fx,fy,tx,ty)), ids.copy(), parent=_frozen(scores))
        bill(key, "subtract", removed_rows=len(group), gram_solves=1)
        candidate = unlearn.subtract_rows(gram, cross, fx, fy)
        bill(key, "save", serializations=1, reloads=1)
        saved, pinned[key] = _store(store, key, candidate)
        bill(key, "reference", reference_rows=int(keep.sum()), reference_fits=1)
        fresh = unlearn.ridge_fit(x[keep], y[keep])
        bill(key, "score", saved_test_rows=len(test), reference_test_rows=len(test),
             parent_comparisons=len(test))
        post, w_error, s_error, _ = _verify(saved, fresh, tx, ty)
        result = impact.compare(scores, post, ty, ids, after_ids=ids)
        gain, lost = len(result["gains"]), len(result["losses"])
        _need(result["after_correct"] - result["before_correct"] == gain-lost, "wrong net change")
        if observer is not None:
            observer.after(key, _frozen(post), _frozen(ty), ids.copy(), result)
        row = dict(id=key, removed=group, weights=saved.tolist(), scores=post.tolist(),
                   gains=result["gains"], losses=result["losses"], weight_error=w_error,
                   score_error=s_error, patch_sha256=pinned[key])
        data["requests"].append(row)
        state = "Hidden regression" if result["hidden"] else "Regression" if lost else "No strict loss observed"
        pairs = [dict(id="test-"+str(i), group="Digit "+str(label), before=a, after=b)
                 for i, label, a, b in zip(ids, ty, flags["hits"], result["after"]["hits"], strict=True)]
        expected = {"test-"+str(r["id"]):"Digit "+str(r["label"]) for r in test}
        trace.emit("verify", f"{key} · {state}",
                   f"Removed {len(group)} training rows from the parent. The saved head agrees with "
                   "an independent retained-only fit. Gains and losses refer to the parent, not the preceding step.",
                   metrics={"Correct":result["after_correct"], "Gains":gain,"Losses":lost,
                            "Ties":sum(result["after"]["ties"]), "New winner":len(result["changed"])},
                   tags={"Saved file":pinned[key],"Independent fit":"passed"},
                   cost={"Fit rows":len(x), "Scored rows":2*len(test),
                         "Saved heads":1, "Reused parent rows":len(test)},
                   changes=[tensors.change("ridge.weight", initial, saved)], pairs=pairs, expected=expected,
                   plots=[tensors.delta_heatmap("Pixel coefficients by digit, signed change from parent",
                                                initial[:-1], saved[:-1], rows=64, cols=10)])
        counts.append(dict(key=key, verified=True, size=len(group), correct=result["after_correct"],
                           losses=result["losses"], gains=result["gains"], hidden=result["hidden"],
                           ties=[i for i,t in zip(ids, result["after"]["ties"], strict=True) if t],
                           wrong_to_wrong=result["wrong_to_wrong"]))
    trace.emit("observe","Check the losses behind the total",
               "These are 48 separate branches of one classifier. The test panel is shared. "
               "Agreement with a refit cannot establish erasure, privacy or safe deployment.",
               metrics={"Verified requests":len(counts),
                        "Requests with losses":sum(bool(r["losses"]) for r in counts),
                        "Hidden regressions":sum(r["hidden"] for r in counts)})
    summary = dict(parent_correct=sum(flags["hits"]), parent_weight_error=we,
                   parent_score_error=se, parent_ties=[i for i,t in zip(ids,flags["ties"],strict=True) if t],
                   requests=counts)
    return data, pinned, summary


def _overview(receipt, pin):
    outcomes = receipt["result"]["requests"]
    return dict(status="verified", receipt_sha256=pin, verified=len(outcomes),
                harmful=sum(bool(k["losses"]) for k in outcomes),
                hidden=sum(k["hidden"] for k in outcomes), stream=receipt["stream"],
                work=receipt["work"])


def produce(archive, out, *, observer=None):
    """Create a fresh example. observer is for trusted local Python instrumentation."""
    from .digit_plot import render
    folder = Path(out)
    folder.mkdir(mode=0o700)
    (folder/"heads").mkdir(mode=0o700)
    work = Counter()

    def bill(key, stage, **cost):
        if observer is not None:
            observer.charge(key,stage,**cost)
        work.update(cost)

    with Run(folder/"display", run_id="digits", title="What changed after removing training rows?",
             task="removal", model="65 × 10 ridge classifier", actor="Row subtraction",
             kind="Scripted", goal="Check the saved classifier and expose every new error.") as trace:
        bill("source", "read", source_rows=5620)
        inputs = digit_data.load(archive)
        groups = digit_data.groups(inputs[0])
        data, heads, result = _measure(inputs, groups, folder/"heads", trace, bill, observer)
        report = _write(folder/"data.json", canonical(data))
        page = _write(folder/"digits.html", render(data).encode("utf-8"))
    timeline = export(folder/"display", folder/"timeline.html")
    receipt = dict(format=_FORMAT, archive=digit_data.SHA256, heads=heads, result=result, stream=trace.head,
                   data=report, page=page, timeline=timeline["sha256"], work=dict(work))
    pin = _write(folder/"receipt.json", canonical(receipt))
    return check(folder, pin)


def check(out, expected):
    """Check bytes against an external receipt pin. Never re-train or re-score."""
    _need(type(expected) is str and re.fullmatch("[0-9a-f]{64}", expected),
          "supply the original receipt SHA-256")
    folder = Path(out)
    for directory in (folder, folder/"heads", folder/"display"):
        _need(stat.S_ISDIR(directory.lstat().st_mode), "expected output folder")
    raw = _read(folder/"receipt.json", 1 << 20)
    _need(_hash(raw) == expected, "receipt pin differs")
    r = parse(raw)
    _need(r["format"] == _FORMAT and digit_data.SHA256 == r["archive"] and
          set(r["heads"]) == set(HEADS) and [x["key"] for x in r["result"]["requests"]] == list(KEYS)
          and all(x["verified"] is True for x in r["result"]["requests"]), "invalid receipt")
    _need({p.name for p in (folder/"heads").iterdir()} == {k + ".npy" for k in HEADS}, "changed inventory")
    _need([p.name for p in (folder/"display").iterdir()] == ["digits.studio.jsonl"], "changed streams")
    for key in HEADS:
        _need(_hash(_read(folder/"heads"/(key+".npy"), 8192)) == r["heads"][key], "head differs")
    for name, key in (("digits.html","page"), ("data.json","data"), ("timeline.html","timeline")):
        _need(_hash(_read(folder/name, 16<<20)) == r[key], "report differs")
    trace = inspect_run(folder/"display","digits")
    _need(trace["head"] == r["stream"] and trace["status"] == "completed"
          and len(trace["events"]) == 50, "timeline differs")
    return _overview(r,expected)


def main(argv=None):
    p = argparse.ArgumentParser(prog="weightloom digits", description=__doc__)
    sub = p.add_subparsers(dest="op", required=True)
    sub.add_parser("source", help="Show the public archive address and checksum. Never downloads.")
    run = sub.add_parser("run", help="Fit and verify the public example in a fresh folder")
    run.add_argument("archive", type=Path, help="Pinned UCI Optical Recognition of Handwritten Digits ZIP")
    run.add_argument("out", type=Path)
    verify = sub.add_parser("check", help="Check files against the original receipt SHA-256")
    verify.add_argument("out", type=Path)
    verify.add_argument("--expected", required=True)
    a = p.parse_args(argv)
    try:
        if a.op == "run":
            report = produce(a.archive,a.out)
        elif a.op == "source":
            report = dict(url=digit_data.URL, sha256=digit_data.SHA256, license="CC BY 4.0",
                          citation="Alpaydin & Kaynak, UCI (1998), https://doi.org/10.24432/C50P49")
        else:
            report = check(a.out,a.expected)
        print(canonical(report).decode())
        return 0
    except (Exception, KeyboardInterrupt):
        print("Digit check stopped. Check the original UCI ZIP, new output folder or trusted receipt. "
              "Withhold incomplete files.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
