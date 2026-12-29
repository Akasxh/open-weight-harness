"""Check row removal for a local text classifier with fixed hashed token counts."""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import io
from pathlib import Path
import re
import sys
import unicodedata
from zipfile import BadZipFile

import numpy as np

from . import deletion, removal
from .record import canonical, parse
from .removal import _read, _require, _sha, _write
from .tensors import Weights

FORMAT = "wsp.text.v2"
_LEGACY = "wsp.text.v1"
_MAX_CSV = 4 << 20
_MAX_TEXT = 4096
_PRIVATE = "Keeps a private source.csv copy of all text and IDs including forget rows, plus source.npz features."
_SAMPLE = b"""id,role,label,text
t1,train,billing,invoice payment
t2,train,access,password login
p1,probe,billing,refund payment
d1,forget,billing,login login password
t3,train,billing,refund invoice
t4,train,access,reset password
d2,forget,billing,password login
p2,probe,access,reset login
"""


def sample(file):
    """Write a new synthetic CSV, including duplicate text under two distinct IDs."""
    _write(Path(file), _SAMPLE)
    return dict(status="created", classes=["billing", "access"], sha256=_sha(_SAMPLE))


def _transform(width):
    _require(type(width) is int and 1 <= width <= 256, "choose an integer width from 1 to 256")
    return dict(width=width, unicode=unicodedata.unidata_version, tokens="NFKC-casefold-word-v1",
                bucket="sha256-utf8-first8-big-endian-mod-width", values="counts-l2-float64")


def _tokens(text):
    _require(type(text) is str and 1 <= len(text) <= _MAX_TEXT and "\0" not in text,
             "use 1 to 4096 characters of text without NUL")
    tokens = re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())
    _require(tokens, "each text must include at least one word character")
    return tokens


def _vector(tokens, width):
    counts = np.zeros(width, dtype=np.float64)
    for token in tokens:
        bucket = int.from_bytes(sha256(token.encode("utf-8")).digest()[:8], "big") % width
        counts[bucket] += 1
    return counts / np.linalg.norm(counts)


def features(text, *, width=128):
    """Featurize a single row, independently of every other record."""
    _transform(width)
    return _vector(_tokens(text), width)


def _name(s):
    return type(s) is str and 1 <= len(s) <= 96 and s == s.strip() and s.isprintable()


def _inventory(classes):
    _require(type(classes) in (list, tuple) and 2 <= len(classes) <= 64
             and all(_name(c) for c in classes) and len(set(classes)) == len(classes),
             "supply 2 to 64 distinct, nonempty class names in column order")
    return list(classes)


def _arrays(raw, classes, width):
    try:
        rows = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        _require(next(rows, None) == ["id", "role", "label", "text"],
                 "expected CSV header id,role,label,text")
        ids, training, probes = set(), set(), set()
        x, y, forget, fresh, labels = [], [], [], [], []
        target = dict(zip(classes, np.eye(len(classes)), strict=True))
        for row in rows:
            _require(len(row) == 4 and len(ids) < 4096, "expected four fields and at most 4096 rows")
            key, role, label, text = row
            _require(_name(key) and key not in ids, "expected distinct stable IDs across all roles")
            ids.add(key)
            _require(role in ("train", "forget", "probe"), "unknown row role")
            _require(label in target, "label outside the supplied class inventory")
            tokens = _tokens(text)
            signature = _sha(" ".join(tokens).encode("utf-8"))
            if role == "probe":
                probes.add(signature)
                fresh.append(_vector(tokens, width))
                labels.append(target[label])
            else:
                training.add(signature)
                if role == "forget":
                    forget.append(len(x))
                x.append(_vector(tokens, width))
                y.append(target[label])
    except (UnicodeError, csv.Error):
        raise ValueError("expected valid UTF-8 CSV") from None
    _require(0 < len(forget) < len(x) and fresh, "include train, forget and probe rows")
    _require(training.isdisjoint(probes), "a probe repeats a training token sequence")
    return dict(features=np.stack(x), targets=np.stack(y), forget_indices=np.array(forget, dtype="<i8"),
                fresh_features=np.stack(fresh), fresh_targets=np.stack(labels))


def _probe_vector_audit(arrays):
    # Keys never leave memory. The transform emits finite, nonnegative float64
    # counts with positive zeros, so byte equality is exact vector equality.
    removed = set(arrays["forget_indices"].tolist())
    forget, retain = set(), set()
    for i, row in enumerate(arrays["features"]):
        (forget if i in removed else retain).add(row.tobytes())
    probes = [row.tobytes() for row in arrays["fresh_features"]]
    unique = set(probes)
    n = len(probes)
    f = sum(row in forget for row in probes)
    r = sum(row in retain for row in probes)
    both = sum(row in forget and row in retain for row in probes)
    matched = f + r - both
    return dict(probe_rows=n, matching_forget_rows=f, matching_retain_rows=r,
                matching_both_rows=both, matching_training_rows=matched,
                duplicate_probe_rows=n - len(unique), distinct_unseen_vectors=len(unique - forget - retain),
                has_training_overlap=matched > 0, has_duplicate_probes=n > len(unique),
                all_probes_overlap=matched == n)


def _validate_pinned_audit(record):
    # Source-free prediction authenticates the counts via the external pin.
    # Check their shape and arithmetic here. Only full replay can recount them.
    audit = record["probe_vector_audit"]
    n = record["removal"]["groups"]["fresh"]
    counts = ("probe_rows", "matching_forget_rows", "matching_retain_rows", "matching_both_rows",
              "matching_training_rows", "duplicate_probe_rows", "distinct_unseen_vectors")
    flags = ("has_training_overlap", "has_duplicate_probes", "all_probes_overlap")
    _require(type(audit) is dict and set(audit) == {*counts, *flags}
             and type(n) is int and 1 <= n <= 4094
             and all(type(audit[k]) is int and 0 <= audit[k] <= n for k in counts),
             "invalid probe vector audit")
    _, f, r, both, matched, duplicates, unseen = (audit[k] for k in counts)
    distinct_matches = n - duplicates - unseen
    _require(audit["probe_rows"] == n and both <= min(f, r) and matched == f + r - both
             and sum((f > both, r > both, both > 0)) <= distinct_matches <= matched
             and unseen <= n - matched and (unseen == 0) == (matched == n)
             and audit["has_training_overlap"] is (matched > 0)
             and audit["has_duplicate_probes"] is (duplicates > 0)
             and audit["all_probes_overlap"] is (matched == n),
             "inconsistent probe vector audit")


def _probe_fields(record, *, pinned=False):
    a = record.get("probe_vector_audit")
    if a is None:
        summary = "Legacy wsp.text.v1 receipt has no probe vector audit. Run in a new directory to audit."
    else:
        prefix = "Pinned receipt counts only. " if pinned else ""
        summary = (f"{prefix}Training vectors match {a['matching_training_rows']}/{a['probe_rows']} "
                   f"probe rows ({a['matching_forget_rows']} withdrawn, "
                   f"{a['matching_retain_rows']} retained, {a['matching_both_rows']} both). "
                   f"Duplicate probe rows total {a['duplicate_probe_rows']}. "
                   f"Distinct vectors unseen in training total {a['distinct_unseen_vectors']}. "
                   "These counts do not establish generalization.")
    return dict(probe_vector_audit=a, probe_vector_summary=summary)


def _receipt(record):
    return canonical(dict(record, checksum=_sha(canonical(record)))) + b"\n"


def _summary(record):
    result = record["removal"]
    return dict(result, format=record["format"], receipt_sha256=_sha(_receipt(record)),
                removal_receipt_sha256=result["receipt_sha256"], csv_sha256=record["csv_sha256"],
                width=record["transform"]["width"], class_count=len(record["classes"]),
                retention=_PRIVATE, **_probe_fields(record))


def _verify_files(out, record):
    result = record["removal"]
    _require(_sha(_read(out / "source.csv", _MAX_CSV)) == record["csv_sha256"]
             and removal._source(out / "source.npz") == result["source_sha256"],
             "input copy has changed")
    _require(_sha(_read(out / "removal" / "receipt.json")) == result["receipt_sha256"],
             "different removal receipt")


def run(file, *, classes, out, width=128, penalty=1.0, root=None):
    """Create a private CSV snapshot, numeric bundle and independently checked ridge result."""
    file, out = Path(file), Path(out)
    transform, classes = _transform(width), _inventory(classes)
    penalty = removal._penalty(penalty)
    if root is not None:
        a, b = out.resolve(), Path(root).resolve()
        _require(not a.is_relative_to(b) and not b.is_relative_to(a),
                 "keep the private directory separate from the display root")
    raw = _read(file, _MAX_CSV)
    data = io.BytesIO()
    arrays = _arrays(raw, classes, width)
    audit = _probe_vector_audit(arrays)
    np.savez(data, **arrays)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    try:
        _write(out / "source.csv", raw)
        _write(out / "source.npz", data.getvalue())
        result = removal.run(out / "source.npz", out=out / "removal", root=root, penalty=penalty)
        record = dict(format=FORMAT, transform=transform, classes=classes, csv_sha256=_sha(raw),
                      removal=result, probe_vector_audit=audit)
        _require(raw == _read(file, _MAX_CSV) and _sha(data.getvalue()) == result["source_sha256"],
                 "input changed during removal")
        _verify_files(out, record)
        _write(out / "receipt.json", _receipt(record))
        _require(_read(out / "receipt.json") == _receipt(record), "text receipt write mismatch")
        return _summary(record)
    except BaseException:
        try:
            _write(out / "failure.json", b'{"status":"failed"}\n')
        except OSError:
            pass
        raise


def _open(out, expected):
    for parent in (out, out / "removal"):
        failure = parent / "failure.json"
        _require(not failure.exists() and not failure.is_symlink(), "failed text or removal attempt")
    raw = _read(out / "receipt.json")
    _require(expected is None or _sha(raw) == expected, "text receipt differs from trusted digest")
    record = parse(raw)
    _require(type(record) is dict and record.get("format") in (FORMAT, _LEGACY),
             "expected a text receipt")
    fields = {"format", "transform", "classes", "csv_sha256", "removal", "checksum"}
    if record["format"] == FORMAT:
        fields.add("probe_vector_audit")
    _require(set(record) == fields and type(record["transform"]) is dict
             and type(record["removal"]) is dict, "wrong fields for text receipt version")
    record.pop("checksum")
    _require(raw == _receipt(record), "invalid text receipt checksum")
    _inventory(record["classes"])
    _require(record["transform"] == _transform(record["transform"].get("width")),
             "unsupported feature mapping or Unicode version")
    return record


def _checked(out, root, expected):
    record = _open(out, expected)
    _verify_files(out, record)
    actual = deletion._load(out / "source.npz")
    regenerated = _arrays(_read(out / "source.csv", _MAX_CSV), record["classes"],
                          record["transform"]["width"])
    _require(actual.keys() == regenerated.keys() and all(
        v.shape == actual[k].shape and v.dtype == actual[k].dtype and v.tobytes() == actual[k].tobytes()
        for k, v in regenerated.items()), "CSV and feature bundle differ")
    if record["format"] == FORMAT:
        _require(canonical(_probe_vector_audit(regenerated)) == canonical(record["probe_vector_audit"]),
                 "probe vector audit differs from regenerated features")
    result = removal.check(out / "source.npz", out=out / "removal", root=root,
                           expected=record["removal"]["receipt_sha256"])
    _require(canonical(result) == canonical(record["removal"]), "different removal result")
    _verify_files(out, record)
    _require(_read(out / "receipt.json") == _receipt(record), "receipt changed during check")
    return record


def check(*, out, root=None, expected=None):
    """Regenerate all rows from the snapshot and verify against a fresh retained-only fit."""
    return _summary(_checked(Path(out), root, expected))


def predict(text, *, out, root=None, expected=None):
    """Score one query without saving it. A trusted receipt pin permits head-only replay."""
    out = Path(out)
    pinned = expected is not None and root is None
    record = _open(out, expected) if pinned else _checked(out, root, expected)
    if pinned and record["format"] == FORMAT:
        _validate_pinned_audit(record)
    result = record["removal"]
    _require(result["status"] == "exported" and result["verified"] is True
             and result["comparison"]["matches_reference"] is True, "no approved text head")
    _require(_sha(_read(out / "removal" / "receipt.json")) == result["receipt_sha256"],
             "different removal receipt")
    path = out / "removal" / "head.npz"
    _require(_sha(_read(path)) == result["sha256"], "different head bytes")
    model = Weights.load(path)
    width, classes = record["transform"]["width"], record["classes"]
    _require(model.names == ("ridge.weight",) and model.digest == result["digest"]
             and _sha(_read(path)) == result["sha256"], "different head tensors")
    weight = model["ridge.weight"]
    _require(weight.dtype == np.dtype("<f8") and weight.shape == (width, len(classes)),
             "wrong text head shape or type")
    scores = features(text, width=width) @ weight
    _require(np.isfinite(scores).all(), "nonfinite scores")
    winner = int(scores.argmax())
    return dict(status="predicted", label=classes[winner], index=winner, score=float(scores[winner]),
                tie=bool((scores == scores[winner]).sum() > 1), receipt_sha256=_sha(_receipt(record)),
                verification="pinned_head" if pinned else "full_check",
                extra_check_cost=None if pinned else result["cost"]["verification"],
                **_probe_fields(record, pinned=pinned))


def tour(directory):
    """Create and recheck a synthetic CSV example and export a local report."""
    from .viewer import export
    directory = Path(directory)
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    source, out, root = directory / "example.csv", directory / "operator", directory / "display"
    classes = sample(source)["classes"]
    first = run(source, classes=classes, out=out, root=root)
    result = check(out=out, root=root, expected=first["receipt_sha256"])
    report = export(root, directory / "report.html")
    return dict(result, report=dict(file="report.html", sha256=report["sha256"]),
                extra_check_cost=result["cost"]["verification"])


def main(argv=None):
    parser = argparse.ArgumentParser(prog="owh text", description=__doc__ + " " + _PRIVATE)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("sample", help="Write a synthetic CSV.").add_argument("file")
    commands.add_parser("tour", help="Build a synthetic example and report.").add_argument("directory")
    for name, description in (("run", "Use a new private directory. " + _PRIVATE),
                              ("check", "Rebuild features, recount probe vector overlap and check the classifier."),
                              ("predict", "Score one local text without saving it.")):
        p = commands.add_parser(name, help=description, description=description)
        p.add_argument("--out", required=True, help="private operator directory")
        p.add_argument("--root", help="separate Open Weight Harness display directory, if used")
        if name == "run":
            p.add_argument("file", help="UTF-8 CSV with id,role,label,text and train, forget, probe roles")
            p.add_argument("--classes", required=True, nargs="+", help="ordered label inventory")
            p.add_argument("--width", type=int, default=128, help="hash buckets, 1 to 256 (default 128)")
            p.add_argument("--penalty", type=float, default=1.0, help="positive ridge penalty (default 1)")
        else:
            p.add_argument("--receipt-sha256", dest="expected",
                           help="trusted text receipt digest. Predict skips refit with pin and no --root.")
        if name == "predict":
            source = p.add_mutually_exclusive_group(required=True)
            source.add_argument("--text", help="query visible in command line history")
            source.add_argument("--stdin", action="store_true", help="read one query until EOF")
    options = vars(parser.parse_args(argv))
    command = options.pop("command")
    try:
        if options.pop("stdin", False):
            options["text"] = sys.stdin.read(_MAX_TEXT + 1)
        result = {"run": run, "check": check, "sample": sample, "tour": tour,
                  "predict": predict}[command](**options)
        print(canonical(result).decode("ascii"))
        return 1 if result["status"] == "held" else 0
    except (ArithmeticError, OSError, ValueError, RuntimeError, TypeError, KeyError, BadZipFile,
            np.linalg.LinAlgError) as exc:
        message = str(exc) if type(exc) is ValueError else "check local inputs, output and receipt"
        print(canonical(dict(status="error", type=type(exc).__name__, error=message)).decode(),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
