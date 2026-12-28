"""Compare precomputed multiclass scores on a frozen CSV manifest."""

import argparse
import csv
from decimal import Decimal, InvalidOperation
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
_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?")


def _name(value):
    return 1 <= len(value) <= 96 and value == value.strip() and value.isprintable()


def _score(text):
    if len(text) > 64 or not _DECIMAL.fullmatch(text):
        raise ValueError("expected a finite decimal score")
    number = float(text)
    # Do not silently round distinct input scores into an artificial tie.
    if not math.isfinite(number) or Decimal(text) != Decimal(str(number)):
        raise ValueError("score does not round-trip through float64")
    return number


def _read(file, role):
    path = Path(file)
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"{role} must be a regular file")
    with path.open("rb") as stream:
        raw = stream.read(_MAX_BYTES + 1)
    if len(raw) > _MAX_BYTES:
        raise ValueError(f"{role} exceeds 16 MiB")
    try:
        reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        header = next(reader, [])
        if role == "labels":
            if header != ["id", "group", "label"]:
                raise ValueError("labels must start with id,group,label")
        elif (not 3 <= len(header) <= 129 or header[0] != "id"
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


def compare(labels, before, after, *, out=None):
    """Return strict transitions and true-class margins in manifest order.

    The before header fixes the tie-breaking order for both tables. A top tie
    always misses under strict scoring. Inputs are neither modified nor copied.
    """
    _, manifest = _read(labels, "labels")
    classes, prior = _read(before, "before")
    later, post = _read(after, "after")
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


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    parser = argparse.ArgumentParser(prog="weightloom scores",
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
    opts = parser.parse_args(args[1:] if create else args)
    try:
        result = sample(opts.directory) if create else compare(opts.labels, opts.before, opts.after, out=opts.out)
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
