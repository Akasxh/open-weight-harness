"""Compare precomputed multiclass scores on a frozen CSV manifest."""

import argparse
import csv
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import io
import math
import os
from pathlib import Path
import re
import stat
import sys

from . import impact, viewer
from .record import Run, canonical


_MAX_BYTES = 16 << 20
_MAX_ROWS = 4096
_MAX_CLASSES = 128
_MAX_NAME = 96
_MAX_SCORE = 64
_ASSERTION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,95}")
_CHANGED = "A CSV changed during comparison. Keep the inputs fixed."
_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?")


def _name(value):
    return 1 <= len(value) <= _MAX_NAME and value == value.strip() and value.isprintable()


def _score(text):
    if len(text) > _MAX_SCORE or not _DECIMAL.fullmatch(text):
        raise ValueError("expected a finite decimal score")
    number = float(text)
    # Do not silently round distinct input scores into an artificial tie.
    if not math.isfinite(number) or Decimal(text) != Decimal(str(number)):
        raise ValueError("score does not round-trip through float64")
    return number


def _stamp(info, role):
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"{role} must be a regular file")
    if info.st_size > _MAX_BYTES:
        raise ValueError(f"{role} exceeds 16 MiB")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _read(file, role, *, expected=None, inputs=None):
    path = Path(file)
    if expected is None:
        expected = _stamp(path.lstat(), role)
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(path, flags), "rb") as stream:
        info = os.fstat(stream.fileno())
        if _stamp(info, role) != expected:
            raise ValueError(_CHANGED)
        raw = stream.read(info.st_size + 1)
        if len(raw) != info.st_size or _stamp(os.fstat(stream.fileno()), role) != expected:
            raise ValueError(_CHANGED)
    if inputs is not None:
        # Hash the very bytes decoded below, including a BOM and original line endings.
        inputs[role] = dict(bytes=len(raw), sha256=sha256(raw).hexdigest())
    try:
        reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        header = next(reader, [])
        if role == "labels":
            if header != ["id", "group", "label"]:
                raise ValueError("labels must start with id,group,label")
        elif (not 3 <= len(header) <= _MAX_CLASSES + 1 or header[0] != "id"
              or len(set(header)) != len(header) or not all(map(_name, header))):
            raise ValueError(f"{role} requires id followed by 2–128 distinct class names")
        records = {}
        for n, row in enumerate(reader, 2):
            if len(records) >= _MAX_ROWS:
                raise ValueError(f"{role} exceeds 4096 rows")
            if len(row) != len(header):
                raise ValueError(f"{role} record {n} has the wrong number of fields")
            if not _name(row[0]) or row[0] in records:
                raise ValueError(f"{role} record {n} has an invalid or duplicate ID")
            if role == "labels":
                if not all(map(_name, row[1:])):
                    raise ValueError(f"invalid group or label in labels record {n}")
                records[row[0]] = row[1:]
            else:
                try:
                    records[row[0]] = [_score(s) for s in row[1:]]
                except (ValueError, InvalidOperation):
                    raise ValueError(f"{role} record {n} needs finite decimals that "
                                     "round-trip through float64") from None
    except (UnicodeError, csv.Error):
        raise ValueError(f"{role} must be valid UTF-8 CSV") from None
    if not records:
        raise ValueError(f"{role} contains no data")
    return header[1:], records


def compare(labels, before, after, *, out=None, provenance=False, before_checkpoint=None,
            after_checkpoint=None, evaluator_revision=None):
    """Return strict transitions and true-class margins in manifest order.

    The before header fixes the tie-breaking order for both tables. A top tie
    always misses under strict scoring. Inputs are neither modified nor copied.
    Enable provenance to record CSV hashes and optional unverified operator IDs.
    """
    return _compare(labels, before, after, out=out, provenance=provenance, fail_on_loss=False,
                    before_checkpoint=before_checkpoint, after_checkpoint=after_checkpoint,
                    evaluator_revision=evaluator_revision)


def _compare(labels, before, after, *, out, provenance, fail_on_loss, **assertions):
    asserted = {k: v for k, v in assertions.items() if v is not None}
    if type(provenance) is not bool or (asserted and not provenance):
        raise ValueError("Enable --provenance to include checkpoint or evaluator IDs.")
    if any(type(v) is not str or not _ASSERTION.fullmatch(v) for v in asserted.values()):
        raise ValueError("Use short checkpoint and evaluator IDs without paths or spaces.")

    paths = dict(labels=Path(labels), before=Path(before), after=Path(after))
    stamps = {role: _stamp(path.lstat(), role) for role, path in paths.items()}
    inputs = {} if provenance else None
    (_, manifest), (classes, prior), (later, post) = (
        _read(path, role, expected=stamps[role], inputs=inputs) for role, path in paths.items()
    )
    if manifest.keys() != prior.keys() or manifest.keys() != post.keys():
        raise ValueError("both score files must contain every manifest ID exactly once and no others")
    if set(classes) != set(later):
        raise ValueError("score files have different class names")
    index = {name: i for i, name in enumerate(classes)}
    if any(label not in index for group, label in manifest.values()):
        raise ValueError("a manifest label has no score column")
    ids = list(manifest)
    order = [later.index(c) for c in classes]
    diff = impact.compare([prior[k] for k in ids], [[row[j] for j in order] for row in post.values()],
                          [index[label] for group, label in manifest.values()], ids, after_ids=list(post))

    def facts(side, i):
        data = diff[side]
        return dict(winner=classes[data["winners"][i]], margin=data["margins"][i],
                    hit=data["hits"][i], tie=data["ties"][i])

    rows, groups = [], {}
    for i, (key, (group, label)) in enumerate(manifest.items()):
        groups.setdefault(group, []).append(i)
        rows.append(dict(id=key, group=group, label=label, before=facts("before", i), after=facts("after", i)))

    changes = {k: set(diff[k]) for k in ("losses", "gains", "changed", "wrong_to_wrong")}

    def summary(positions):
        data = {k: [ids[i] for i in positions if ids[i] in members] for k, members in changes.items()}
        for side in ("before", "after"):
            for field in ("hits", "ties"):
                data[field + "_" + side] = [ids[i] for i in positions if diff[side][field][i]]
            data[side + "_correct"] = len(data["hits_" + side])
        net = data["after_correct"] - data["before_correct"]
        return dict(n=len(positions), net=net, hidden=bool(data["losses"] and net >= 0), **data)

    report = dict(classes=classes, total=summary(range(len(ids))),
                  groups={k: summary(v) for k, v in groups.items()}, rows=rows)
    if any(_stamp(path.lstat(), role) != stamps[role] for role, path in paths.items()):
        raise ValueError(_CHANGED)
    if provenance:
        report["provenance"] = dict(
            schema="owh.scores.provenance.v1", inputs=inputs, operator_asserted=asserted,
            flags=dict(fail_on_loss=fail_on_loss, export=out is not None),
            limits=dict(max_bytes_per_csv=_MAX_BYTES, max_rows=_MAX_ROWS, max_classes=_MAX_CLASSES,
                        max_name_chars=_MAX_NAME, max_score_chars=_MAX_SCORE))
    if out is not None:
        _export(Path(out), report)
    return report


def _write(path, raw):
    with open(path, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as dest:
        dest.write(raw)


def _export(out, report):
    out.mkdir(mode=0o700)
    root, total = out / "display", report["total"]
    with Run(root, task="scores", title="Compare strict class predictions", model="Imported scores",
             actor="CSV comparison", kind="Local analysis",
             goal="Find lost strict wins even when gains offset them.") as run:
        title = "Flat or higher accuracy hides lost wins" if total["hidden"] else "Match the same cases and classes"
        run.emit("inspect", title,
                 "The original class order breaks greedy ties. A tied top score cannot earn a strict hit.",
                 metrics={"Cases": total["n"], "Classes": len(report["classes"]), "Groups": len(report["groups"]),
                          "Strict hits before": total["before_correct"], "Strict hits after": total["after_correct"],
                          "Gains": len(total["gains"]), "Losses": len(total["losses"]),
                          "Top ties before": len(total["ties_before"]), "Top ties after": len(total["ties_after"]),
                          "Changed winners": len(total["changed"]), "Changed on two misses": len(total["wrong_to_wrong"]),
                          "Groups with hidden losses": sum(g["hidden"] for g in report["groups"].values())})
        # Under 1 MiB even with 96 non-BMP characters in every ID and group.
        rows = report["rows"]
        for start in range(0, len(rows), 384):
            chunk = rows[start:start+384]
            pairs = [dict(id=r["id"], group=r["group"], before=r["before"]["hit"], after=r["after"]["hit"])
                     for r in chunk]
            run.emit("score", f"Strict results for cases {start+1}–{start+len(chunk)}",
                     "Inspect individual losses alongside gains. The JSON report includes winners and margins.",
                     pairs=pairs, expected={r["id"]: r["group"] for r in chunk})
    html = out / "report.html"
    exported = viewer.export(root, html)
    html.chmod(0o600)
    report["run"] = dict(id=run.id, head=run.head, html_sha256=exported["sha256"])
    _write(out / "report.json", canonical(report) + b"\n")


def sample(directory):
    """Write a tiny example with a hidden strict loss and shuffled score columns."""
    root = Path(directory)
    root.mkdir(mode=0o700)
    tables = {
        "labels.csv": "id,group,label\n01,protected,red\n1,protected,blue\n03,review,green\n4,review,green\n",
        "before.csv": "id,red,blue,green\n1,5,1,0\n03,4,1,0\n4,1,0,4\n01,3,2,0\n",
        "after.csv": "id,green,blue,red\n03,0,4,1\n01,1,3,3\n1,0,5,2\n4,5,0,0\n",
    }
    for name, table in tables.items():
        _write(root / name, table.encode())
    return dict(files=list(tables), rows=4)


class _Assertion(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest) is not None:
            raise ValueError("Supply each checkpoint or evaluator ID only once.")
        setattr(namespace, self.dest, values)


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # Unexpected arguments can include private paths and operator-provided values.
        raise ValueError("Check the scores arguments. Use --help for usage.")


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    parser = _Parser(prog="owh scores", allow_abbrev=False,
        description="Compare named score columns by ID. Create an example with 'scores sample NEW_DIR'.")
    create = args[:1] == ["sample"]
    if create:
        parser.prog += " sample"
        parser.add_argument("directory", type=Path)
    else:
        for name in ("labels", "before", "after"):
            parser.add_argument(name, type=Path)
        parser.add_argument("--fail-on-loss", action="store_true", help="exit 1 for any lost strict hit")
        parser.add_argument("--out", type=Path, help="new directory for private JSON, timeline and HTML")
        parser.add_argument("--provenance", action="store_true", help="include CSV hashes, limits and flags in JSON")
        for name in ("before-checkpoint", "after-checkpoint", "evaluator-revision"):
            parser.add_argument("--" + name, metavar="ID", action=_Assertion,
                                help="operator assertion only, requires --provenance")
    try:
        opts = parser.parse_args(args[1:] if create else args)
        result = sample(opts.directory) if create else _compare(**vars(opts))
        print(canonical(result).decode())
        return int(not create and opts.fail_on_loss and bool(result["total"]["losses"]))
    except FileExistsError:
        print("Choose a new output directory.", file=sys.stderr)
    except OSError:
        print("Check local file permissions and the input and output paths.", file=sys.stderr)
    except (ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
