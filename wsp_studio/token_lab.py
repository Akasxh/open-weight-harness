"""Compare a named token pair with the highest-scoring token in a full vocabulary."""
from __future__ import annotations

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import sys

import numpy as np

from . import token_audit as audit


def _bytes(data):
    return (json.dumps(data, ensure_ascii=True, allow_nan=False, sort_keys=True,
                       separators=(",", ":")) + "\n").encode("ascii")


def _sha(raw):
    return sha256(raw).hexdigest()


def sample(out):
    """Tiny, complete vectors. Tokens 0 and 1 are the requested and earlier answers."""
    cases = [
        ("01", "target",  [1, 2, 4, 0], [3, 2, 4, 0]),  # Pair only
        ("1", "target",   [1, 2, 4, 0], [3, 2, 2.5, 0]),
        ("tie", "target", [1, 2, 4, 0], [3, 2, 3, 0]),  # Greedy, tied
        ("top", "target", [3, 2, 4, 0], [5, 2, 4, 0]),  # Pair was already correct
        ("lost", "target",[4, 2, 1, 0], [2, 3, 1, 0]),
        ("move", "protect", [1, 2, 4, 0], [1, 2, 0, 4]),
        ("old", "protect", [1, 3, 2, 0], [3, 3, 2, 0]),
        ("double", "protect", [1, 0, 3, 3], [1, 0, 3, 2]),
    ]
    out = Path(out)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for i, name in enumerate(("before.json", "after.json"), 2):
        rows = [audit.reduce_logits(np.array(r[i], dtype=np.float64), case_id=r[0],
                                    role=r[1], new_id=0, old_id=1) for r in cases]
        if i == 3:
            rows.reverse()  # IDs must stay distinct even for 01 and 1.
        audit.write(out/name, dict(format=1, vocabulary="synthetic-4", rows=rows))
    return dict(status="created", cases=len(cases), model_calls=0)


def _write(path, raw):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), "wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())


def _same(path, raw):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
        mode = os.fstat(f.fileno())
        if not stat.S_ISREG(mode.st_mode) or mode.st_size != len(raw) or f.read(len(raw)+1) != raw:
            raise ValueError("Output changed")


def _build(before, after):
    from .token_plot import render

    left, right = audit.load(before), audit.load(after)
    report = audit.compare(left, right)
    pages = {"report.json": _bytes(report), "report.html": render(report).encode("utf-8")}
    receipt = dict(format=1, before=_sha(_bytes(left)), after=_sha(_bytes(right)),
                   artifacts={name: _sha(raw) for name, raw in pages.items()})
    pages["receipt.json"] = _bytes(receipt)
    return pages, dict(counts=report["counts"], release_authorized=False,
                       receipt_sha256=_sha(pages["receipt.json"]),
                       coverage="asserted_by_source", model_calls=0)


def run(before, after, out):
    pages, summary = _build(before, after)
    folder = Path(out)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, raw in pages.items():
        _write(folder/name, raw)
    return dict(summary, status="diagnostic")


def check(before, after, out, expected):
    if type(expected) is not str or not re.fullmatch("[a-f0-9]{64}", expected):
        raise ValueError("An external receipt digest is required")
    folder = Path(out)
    if not folder.is_dir() or folder.is_symlink():
        raise ValueError("Invalid report directory")
    pages, summary = _build(before, after)
    if expected != summary["receipt_sha256"] or {p.name for p in folder.iterdir()} != set(pages):
        raise ValueError("Verification failed")
    for name, raw in pages.items():
        _same(folder/name, raw)
    return dict(summary, status="replayed")


def main(argv=None):
    p = ArgumentParser(prog="weightloom tokens", description=__doc__, allow_abbrev=False)
    subs = p.add_subparsers(dest="action", required=True)
    s = subs.add_parser("sample", help="Create eight synthetic cases", allow_abbrev=False)
    s.add_argument("folder", type=Path, help="New private input directory")
    for action, title in (("compare", "Compare snapshots and write an offline report"),
                          ("check", "Recreate the report and check its independently saved receipt")):
        sub = subs.add_parser(action, help=title, allow_abbrev=False)
        sub.add_argument("before", type=Path)
        sub.add_argument("after", type=Path)
        sub.add_argument("folder", type=Path, help="New output folder" if action == "compare" else "Original report folder")
        if action == "check":
            sub.add_argument("--expected", required=True, help="Trusted SHA-256 recorded during compare")
    args = p.parse_args(argv)
    try:
        if args.action == "sample":
            result = sample(args.folder)
        elif args.action == "compare":
            result = run(args.before, args.after, args.folder)
        else:
            result = check(args.before, args.after, args.folder, args.expected)
        print(_bytes(result).decode().rstrip())
        return 0
    except FileExistsError:
        print("Choose a fresh folder. Existing files are preserved.", file=sys.stderr)
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, RuntimeError):
        print("Withhold the result. Check both snapshots, IDs, vocabulary, token indices and receipt.",
              file=sys.stderr)
    except KeyboardInterrupt:
        print("Interrupted. Withhold incomplete results.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
