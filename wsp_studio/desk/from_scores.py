"""Build one development panel job from trusted local Open Weight Harness score tables.

Stop any writers first and use trusted directories. Final symlinks are refused. File
identity, timestamps and SHA-256 checks detect changes during conversion.
They cannot lock paths against hostile substitutions. No CSV is staged.
Candidate hashes follow command-line order. The default rival is a free hold.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import stat
import sys

from . import panel


_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.:/-]{0,95}")
_CSV_BYTES = 16 << 20  # Open Weight Harness's per-table limit
_CHANGED = "An input changed during conversion. Keep all score files and labels fixed."


class _Invalid(ValueError):
    """Only fixed messages from this module are safe to display."""


def _require(ok, message=_CHANGED):
    if not ok:
        raise _Invalid(message)


def _name(key):
    _require(type(key) is str and _NAME.fullmatch(key), "Use anonymous panel IDs from Data/FORMAT.md.")


def _identity(info):
    _require(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= _CSV_BYTES,
             "Use nonempty regular CSV files up to 16 MiB each, without symbolic links.")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _digest(path, expected):
    flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW
    with os.fdopen(os.open(path, flags), "rb") as stream:
        start = os.fstat(stream.fileno())
        _require(_identity(start) == expected)
        raw = stream.read(start.st_size + 1)
        _require(len(raw) == start.st_size and _identity(os.fstat(stream.fileno())) == expected)
    return sha256(raw).hexdigest()


def _unchanged(inputs, *, rehash=False):
    if rehash:
        for path, expected, digest in inputs:
            _require(_digest(path, expected) == digest)
    for path, expected, _ in inputs:
        _require(_identity(path.lstat()) == expected)


def _hit(side, label):
    hit, tie, margin = side["hit"], side["tie"], side["margin"]
    _require(type(hit) is bool and type(tie) is bool and math.isfinite(margin)
             and hit == (margin > 0) and hit == (not tie and side["winner"] == label),
             "Open Weight Harness returned inconsistent strict hits.")
    return int(hit)


def _masks(report):
    parent, after = {}, {}
    for row in report["rows"]:
        key, role, label = row["id"], row["group"], row["label"]
        _name(key)
        _require(key not in parent and role in ("target", "protected"),
                 "Expected unique cases grouped as target or protected.")
        previous = row["before"]
        parent[key] = (role, label, _hit(previous, label), previous["winner"],
                       previous["margin"], previous["tie"])
        after[key] = _hit(row["after"], label)
    _require(2 <= len(parent) <= 4096 and {r[0] for r in parent.values()} == {"target", "protected"},
             "Include both target and protected cases, at most 4096 in total.")
    return parent, after


def _convert(labels, before, candidates):
    from wsp_studio import score_tables

    _require(type(candidates) is dict and len(candidates) <= 64, "Supply up to 64 named candidates.")
    names = list(candidates)
    for name in names:
        _name(name)
    paths = [Path(labels), Path(before), *(Path(candidates[k]) for k in names)]
    # Establish the complete inventory before Open Weight Harness processes even the first option.
    stamps = [_identity(path.lstat()) for path in paths]
    inputs = [(path, stamp, _digest(path, stamp)) for path, stamp in zip(paths, stamps)]
    baseline = None
    actions = {}
    # A zero-action job still needs strict parent hits and both role masks.
    for index, name in enumerate(names or [None], 2):
        files = [inputs[0], inputs[1], inputs[index if name is not None else 1]]
        _unchanged(files)
        report = score_tables.compare(*(source[0] for source in files))
        _unchanged(files)
        parent, after = _masks(report)
        identity = (tuple(report["classes"]), parent)
        if baseline is None:
            baseline = identity
        _require(baseline == identity, "Candidates must share one parent, class order, roles and labels.")
        if name is not None:
            actions[name] = after
        del report
    masks = {"target": {}, "protected": {}, "actions": actions}
    for key, facts in baseline[1].items():
        role, _, hit = facts[:3]
        masks[role][key] = hit
    return masks, inputs


def job(labels: Path, before: Path, candidates: dict[str, Path]) -> dict:
    """Return target and protected parent hits and each option's complete strict hit map."""
    masks, inputs = _convert(labels, before, candidates)
    _unchanged(inputs, rehash=True)
    return masks


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse errors can contain personal file names or argument values.
        raise _Invalid("Check the command arguments. Use --help for usage.")


def _save(path, raw):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    with os.fdopen(os.open(path, flags, 0o600), "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def main(argv: list[str] | None = None) -> int:
    cli = _Parser(prog="owh-from-scores", description=__doc__, allow_abbrev=False)
    cli.add_argument("labels", type=Path, help="id,group,label CSV with target and protected groups")
    cli.add_argument("before", type=Path, help="shared parent score CSV")
    cli.add_argument("candidate", nargs="*", metavar="NAME=AFTER.csv")
    cli.add_argument("--job", default="demo", help="anonymous job ID (default demo)")
    cli.add_argument("--min-gain", type=int, default=1, help="minimum net gain (default 1)")
    cli.add_argument("--out", required=True, type=Path, help="new private panel JSON file")
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        cli.print_help()
        return 0
    try:
        args = cli.parse_args(argv)
        _name(args.job)
        _require(1 <= args.min_gain <= 4096, "Choose --min-gain from 1 to 4096.")
        candidates = {}
        for assignment in args.candidate:
            name, _, path = assignment.partition("=")
            _require(name not in candidates and path, "Supply distinct NAME=AFTER.csv options.")
            candidates[name] = Path(path)
        masks, inputs = _convert(args.labels, args.before, candidates)
        task = dict(schema="owh-panel-1", independent=True, min_gain=args.min_gain, sign_test=False,
                    jobs={args.job: masks}, rivals={"hold": {"hits": [], "margin": 1}})
        raw = (json.dumps(task, separators=(",", ":"), sort_keys=True) + "\n").encode("ascii")
        _require(len(raw) <= panel.MAX_BYTES, "This job exceeds the 8 MiB panel limit.")
        panel.audit(panel.loads(raw))
        _unchanged(inputs, rehash=True)
        _save(args.out, raw)
        labels, parent, *options = [record[2] for record in inputs]
        print(json.dumps(dict(created=True, actions=len(options),
                              input_sha256=dict(labels=labels, before=parent, candidates=options)),
                         separators=(",", ":")))
        return 0
    except _Invalid as exc:
        message = str(exc)
    except ImportError:
        message = "Install Open Weight Harness in this Python environment."
    except FileExistsError:
        message = "Choose a new output file. Existing files are never replaced."
    except OSError:
        message = "Check local input files and permissions for the new output."
    except (ValueError, RuntimeError):
        message = "Check CSV headers, scores, labels, case coverage and panel constraints."
    print(message, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
