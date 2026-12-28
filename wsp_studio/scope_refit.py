"""Operator-only verification of a specified subset of eight training records.

The caller establishes authorization and resolves the requested IDs. This
module binds that exact selection and the whole ledger, including metadata.
It retains private copies of all training and probe text, IDs and labels.
Behavioral agreement on these rows cannot demonstrate information erasure.
"""

from __future__ import annotations

import csv
from hashlib import sha256
import io
from pathlib import Path
import re
import unicodedata

import numpy as np

from . import deletion, removal, text_lab
from .record import canonical, inspect_run, parse
from .removal import _read, _require, _sha, _write
from .tensors import Weights


FORMAT = "wsp.scope-refit.v1"
_WIDTH = 64
_POOL = "ABCDEFGH"
_INVENTORY = dict(records=tuple(_POOL), retained=tuple(f"K{i}" for i in range(1, 5)),
                  probes=tuple(f"P{i}" for i in range(1, 9)))
_GROUPS = ("retain", "forget", "fresh")


def _input(ledger, selection):
    _require(type(selection) is str and selection and selection == "".join(k for k in _POOL if k in selection),
             "select a nonempty sorted subset of A through H without duplicates")
    _require(type(ledger) is dict and set(ledger) == {"id", "classes", *_INVENTORY}
             and type(ledger["id"]) is str and ledger["id"].strip(), "invalid scope ledger")
    labels = ledger["classes"]
    _require(type(labels) is list and len(labels) == 2
             and all(type(x) is str and x.isalpha() and x.islower() and len(x) <= 96 for x in labels)
             and labels[0] != labels[1], "provide two distinct lowercase class names in column order")
    ordered = []
    for section, ids in _INVENTORY.items():
        entries = ledger[section]
        fields = {"id", "text", "label"}
        if section == "records":
            fields.update(("source", "date", "batch", "replaces"))
        _require(type(entries) is list and len(entries) == len(ids), "incomplete ID inventory")
        lookup = {}
        for row in entries:
            _require(type(row) is dict and set(row) == fields and row["id"] in ids
                     and row["id"] not in lookup and row["label"] in labels,
                     "unknown or repeated ID, class or field")
            _require(type(row["text"]) is str and 1 <= len(row["text"]) <= 4096
                     and "\0" not in row["text"], "invalid text")
            lookup[row["id"]] = row
        ordered.extend(lookup[k] for k in ids)

    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(("id", "role", "label", "text"))
    for row in ordered:
        key = row["id"]
        role = "probe" if key in _INVENTORY["probes"] else "forget" if key in selection else "train"
        writer.writerow((key, role, row["label"], row["text"]))
    return ordered, labels.copy(), stream.getvalue().encode("utf-8"), _sha(canonical(ledger))


def _features(rows, labels):
    # Independent reconstruction from the ledger, never the stored labels or split.
    words = [tuple(re.findall(r"\w+", unicodedata.normalize("NFKC", r["text"]).casefold()))
             for r in rows]
    _require(all(words) and set(words[:12]).isdisjoint(words[12:]),
             "empty token sequence or a probe repeated in training")
    x = np.zeros((20, _WIDTH))
    y = np.zeros((20, 2))
    for i, tokens in enumerate(words):
        for word in tokens:
            x[i, int.from_bytes(sha256(word.encode()).digest()[:8], "big") % _WIDTH] += 1
        y[i, labels.index(rows[i]["label"])] = 1
    x /= np.sqrt((x*x).sum(axis=1, keepdims=True))
    return x, y, words


def _fit(x, y, ids):
    design = np.vstack((x[ids], np.eye(_WIDTH)))
    response = np.vstack((y[ids], np.zeros((_WIDTH, 2))))
    weight, _, rank, _ = np.linalg.lstsq(design, response, rcond=None)
    _require(rank == _WIDTH and np.isfinite(weight).all(), "invalid direct fit")
    return weight


def _weights(op, result):
    path = op / "removal" / "head.npz"
    if result["status"] == "held":
        _require(not path.exists() and not path.is_symlink() and result["digest"] is None
                 and result["sha256"] is None, "unexpected head on hold")
        return None
    _require(_sha(_read(path)) == result["sha256"], "different exported bytes")
    model = Weights.load(path)
    _require(model.names == ("ridge.weight",) and model.digest == result["digest"]
             and _sha(_read(path)) == result["sha256"], "wrong head digest or tensor inventory")
    weight = model["ridge.weight"]
    _require(weight.dtype == np.dtype("<f8") and weight.shape == (_WIDTH, 2)
             and np.isfinite(weight).all(), "wrong classifier shape or dtype")
    return weight


def _summary(rows, exported):
    def select(field, value):
        return [r["id"] for r in rows if r[field] is value]

    flips = select("changed", True)
    lost = [r["id"] for r in rows if r["before"] and r["changed"]]
    fixed = [r["id"] for r in rows if not r["before"] and r["changed"]]
    _require(not exported or all((r["before"] != r["after"]) == r["changed"] for r in rows),
             "unreconciled binary outcomes")
    return dict(n=len(rows), ids=[r["id"] for r in rows],
                before_correct=len(select("before", True)),
                after_correct=len(select("after", True)) if exported else None,
                changed=len(flips) if exported else None, flipped_ids=flips if exported else None,
                lost=len(lost) if exported else None, lost_ids=lost if exported else None,
                fixed=len(fixed) if exported else None, fixed_ids=fixed if exported else None,
                max_score_drift=max((r["score_drift"] for r in rows), default=0.) if exported else None)


def _copies(source, words, x, removed, keep, outcomes, exported):
    # Count each surviving ID once in subgroup totals even when several
    # selected IDs share its text. Pair counts intentionally keep multiplicity.
    exact, tokens, features = [], [], []
    for i in removed:
        for j in keep:
            pair = dict(withdrawn=source[i]["id"], retained=source[j]["id"],
                        same_label=source[i]["label"] == source[j]["label"])
            if source[i]["text"] == source[j]["text"]:
                exact.append(pair)
            elif words[i] == words[j]:
                tokens.append(pair)
            elif np.array_equal(x[i], x[j]):
                features.append(pair)
    withdrawn = {p["withdrawn"] for p in exact}
    survivors = {p["retained"] for p in exact}
    return dict(pairs=exact, token_only_pairs=tokens, feature_only_pairs=features,
                withdrawn_with_copy=_summary([r for r in outcomes if r["id"] in withdrawn], exported),
                withdrawn_without_copy=_summary([outcomes[i] for i in removed
                                                 if outcomes[i]["id"] not in withdrawn], exported),
                retained_copies=_summary([r for r in outcomes if r["id"] in survivors], exported))


def _cost(n, exported, nested):
    k = 12 - n
    producer = dict(fit_rows=12+k, deletion_rows=2*n, solves=3, probe_rows=80)
    verification = dict(fit_rows=k if exported else k+12, deletion_rows=0 if exported else n,
                        solves=1 if exported else 2, probe_rows=40)
    _require(canonical(nested) == canonical(dict(producer=producer, verification=verification)),
             "unexpected removal work")
    independent = dict(fit_rows=12+k, deletion_rows=0, solves=2, probe_rows=60 if exported else 40)
    check_only = {key: verification[key] + independent[key] for key in verification}
    run_total = {key: producer[key] + check_only[key] for key in producer}
    return dict(producer=producer, verification=verification, independent=independent,
                run_total=run_total, check_only=check_only)


def _regrade(ledger, selection, out, root, prepared, result):
    source, labels, csv_bytes, ledger_hash = prepared
    op = out / "operator"
    _require(result["verified"] is True and result["status"] in ("exported", "held")
             and result["width"] == _WIDTH and result["penalty"] == 1.
             and result["class_count"] == 2, "unexpected text fit")
    exported = result["status"] == "exported"
    comparison = result["comparison"]
    _require(comparison["matches_reference"] is exported and comparison["rows"] == 20
             and comparison["scores"] == 40 and comparison["weights"] == 2 * _WIDTH,
             "wrong comparison coverage or decision")
    text_receipt = _read(op / "receipt.json")
    _require(_sha(text_receipt) == result["receipt_sha256"] and parse(text_receipt)["classes"] == labels,
             "different class order or text receipt")
    _require(_sha(csv_bytes) == result["csv_sha256"] and _read(out / "source.csv") == csv_bytes
             and _read(op / "source.csv") == csv_bytes, "different selected rows or CSV snapshot")

    x, y, words = _features(source, labels)
    removed = [i for i in range(8) if source[i]["id"] in selection]
    keep = [i for i in range(12) if i not in removed]
    _require("".join(source[i]["id"] for i in removed) == selection, "different requested IDs")
    bundle = op / "source.npz"
    _require(removal._source(bundle) == result["source_sha256"], "different numeric bundle")
    saved = deletion._load(bundle)
    expected = dict(features=x[:12], targets=y[:12], forget_indices=np.asarray(removed, dtype="<i8"),
                    fresh_features=x[12:], fresh_targets=y[12:])
    _require(saved.keys() == expected.keys() and all(
        saved[k].dtype == a.dtype and np.array_equal(saved[k], a) for k, a in expected.items()),
        "per-ID reconstruction disagrees with stored data")

    # Match the producer's full-head solver. An augmented fit can break an
    # exact score tie differently even when the weights agree to tolerance.
    train = x[:12]
    original = np.linalg.solve(train.T @ train + np.eye(_WIDTH), train.T @ y[:12])
    reference = _fit(x, y, keep)
    head = _weights(op, result)

    # Score the producer's batch layout, then scatter back to ledger IDs.
    order = keep + removed + list(range(12, len(x)))
    probes = x[order]

    def scores(weight):
        values = np.empty_like(y)
        values[order] = probes @ weight
        _require(np.isfinite(values).all(), "nonfinite regrade scores")
        return values

    before, retained = scores(original), scores(reference)
    after = None if head is None else scores(head)
    if exported:
        _require(np.allclose(head, reference, rtol=1e-10, atol=1e-12)
                 and np.allclose(after, retained, rtol=1e-10, atol=1e-12)
                 and np.array_equal(after.argmax(1), retained.argmax(1)),
                 "independent retained-only fit disagrees with the saved head")

    outcomes = []
    for i, row in enumerate(source):
        group = "fresh" if i >= 12 else "forget" if i in removed else "retain"
        best = int(before[i].argmax())
        correct = int(y[i].argmax())
        winner = int(after[i].argmax()) if exported else None
        outcomes.append(dict(id=row["id"], group=group, before=best == correct,
                             after=winner == correct if exported else None,
                             changed=winner != best if exported else None,
                             reference_correct=int(retained[i].argmax()) == correct,
                             score_drift=float(np.abs(after[i] - before[i]).max()) if exported else None))
    groups = {g: _summary([r for r in outcomes if r["group"] == g], exported) for g in _GROUPS}
    _require({g: s["n"] for g, s in groups.items()} == result["groups"]
             and groups["forget"]["ids"] == list(selection)
             and sum(s["n"] for s in groups.values()) == 20, "wrong ID coverage")
    if root is not None and exported:
        public = inspect_run(root, result["run"]["id"])
        plot = public["events"][1]["plots"][0]
        _require(plot["y"] == list(_GROUPS) and plot["x"] == ["Fixed", "Lost", "Wrong to wrong"]
                 and plot["z"] == [[s["fixed"], s["lost"], 0] for s in groups.values()],
                 "display differs from independent regrade")
    copies = _copies(source, words, x, removed, keep, outcomes, exported)
    _require(ledger_hash == _sha(canonical(ledger)) and _read(out / "source.csv") == csv_bytes
             and _read(op / "source.csv") == csv_bytes and _read(op / "receipt.json") == text_receipt
             and removal._source(bundle) == result["source_sha256"], "input changed during regrade")
    return dict(format=FORMAT, selection=selection, ledger_sha256=ledger_hash, csv_sha256=_sha(csv_bytes),
                text_receipt_sha256=result["receipt_sha256"], head_sha256=result["sha256"],
                status=result["status"], verified=True, run=result["run"], width=_WIDTH, penalty=1.,
                groups=groups, rows=outcomes, copies=copies, **_summary(outcomes, exported),
                cost=_cost(len(removed), exported, result["cost"]), feature_rows_per_call=40,
                retention="Private copies include all IDs, labels and text, including withdrawn rows.")


def _receipt(summary):
    return canonical(dict(summary, checksum=_sha(canonical(summary)))) + b"\n"


def run(ledger, selection, out, *, root=None):
    """Fit a fresh private operator and regrade all 20 IDs. Never replace an existing output.

    cost.run_total includes the nested producer, its saved-head verification
    and the independent per-ID comparison. Optional display events describe
    the nested removal work only. before and after are correctness booleans
    for the full and saved heads. changed compares their top classes and
    score_drift is the largest absolute change across the two raw scores.
    A held result has no exported predictions. Copy pairs refer to exact
    text matches. Token-only and remaining feature matches are separate.
    """
    out = Path(out)
    if root is not None:
        a, b = out.resolve(), Path(root).resolve()
        _require(not a.is_relative_to(b) and not b.is_relative_to(a),
                 "keep the private operator separate from the display")
    prepared = _input(ledger, selection)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    try:
        _write(out / "source.csv", prepared[2])
        result = text_lab.run(out / "source.csv", classes=prepared[1], out=out / "operator",
                              width=_WIDTH, penalty=1., root=root)
        summary = _regrade(ledger, selection, out, root, prepared, result)
        raw = _receipt(summary)
        _write(out / "receipt.json", raw)
        _require(_read(out / "receipt.json") == raw, "scope receipt write mismatch")
        return dict(summary, receipt_sha256=_sha(raw))
    except BaseException:
        try:
            _write(out / "failure.json", b'{"status":"failed"}\n')
        except OSError:
            pass
        raise


def check(ledger, selection, out, *, root=None, expected=None):
    """Read-only replay using the original ledger, exact selection and optional external pin.

    The result reproduces run's receipt. Charge only cost.check_only for each
    additional check, plus the separately reported feature transformations.
    Use status == 'exported' before consuming any scores or predictions.
    """
    out = Path(out)
    failure = out / "failure.json"
    _require(not failure.exists() and not failure.is_symlink(), "failed scope attempt")
    raw = _read(out / "receipt.json")
    _require(expected is None or expected == _sha(raw), "receipt differs from trusted digest")
    record = parse(raw)
    prepared = _input(ledger, selection)
    _require(type(record) is dict and record.get("format") == FORMAT
             and record.get("ledger_sha256") == prepared[3] and record.get("selection") == selection
             and type(record.get("text_receipt_sha256")) is str, "different ledger or selection")
    result = text_lab.check(out=out / "operator", root=root, expected=record["text_receipt_sha256"])
    summary = _regrade(ledger, selection, out, root, prepared, result)
    _require(_receipt(summary) == raw == _read(out / "receipt.json"),
             "scope receipt differs from independent replay")
    return dict(summary, receipt_sha256=_sha(raw))
