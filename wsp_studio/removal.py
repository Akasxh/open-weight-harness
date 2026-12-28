"""Verify a saved fixed-feature ridge head against a separate retained-only fit."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import sha256
import math
import os
from pathlib import Path
import stat
import sys
from zipfile import BadZipFile

import numpy as np

from . import deletion
from .record import Run, _encode, canonical, inspect_run, parse
from .tensors import Weights

FORMAT = "wsp.removal.v1"
_NAME = "ridge.weight"
_OBJECTIVE = dict(loss="sum_squared_residuals", penalty="squared_frobenius",
                  intercept=False, dtype="float64", tie="lowest_class_index",
                  rtol=1e-10, atol=1e-12)
_META = dict(task="unlearn", title="Check the saved ridge head", actor="NumPy",
             model="Fixed-feature ridge classifier", kind="Local data",
             goal="Compare every weight, row score and class with a retained-only fit.")


def _require(value, message):
    if not value:
        raise ValueError(message)


def _read(path, cap=1 << 20):
    _require(stat.S_ISREG(path.lstat().st_mode), "expected a regular local file")
    with path.open("rb") as f:
        raw = f.read(cap + 1)
    _require(len(raw) <= cap, "oversized local file")
    return raw


def _write(path, raw):
    with open(path, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())


def _sha(raw):
    return sha256(raw).hexdigest()


def _penalty(x):
    _require(type(x) in (int, float) and 0 < x < math.inf, "expected a positive finite penalty")
    try:
        return float(x)
    except OverflowError as exc:
        raise ValueError("penalty exceeds float64") from exc


@dataclass
class _Data:
    digest: str
    x: np.ndarray
    y: np.ndarray
    requested: list[int]
    indices: dict[str, list[int]]
    probes: np.ndarray

    @property
    def sizes(self):
        return {k: len(v) for k, v in self.indices.items()}


def _source(file):
    return _sha(_read(file, 16 << 20))


def _data(file):
    digest = _source(file)
    # Share the bounded NPZ reader and one-hot checks. Construct the split
    # separately so replay never relies on the producer's assignment order.
    arrays = deletion._load(file)
    x, y = deletion._rows(arrays)
    ids = arrays["forget_indices"]
    _require(ids.ndim == 1 and ids.dtype.kind in "iu" and 0 < len(ids) < len(x),
             "expected a nonempty proper subset of integer row positions")
    requested = ids.tolist()
    removed = set(requested)
    _require(len(removed) == len(requested) and min(removed) >= 0 and max(removed) < len(x),
             "invalid or repeated removal index")
    indices = dict(retain=[i for i in range(len(x)) if i not in removed], forget=sorted(removed))
    blocks = [x[indices["retain"]], x[indices["forget"]]]
    if "fresh_features" in arrays:
        fresh, labels = deletion._rows(arrays, "fresh_")
        _require(len(x) + len(fresh) <= 4096 and fresh.shape[1] == x.shape[1]
                 and labels.shape[1] == y.shape[1], "incompatible fresh probes")
        indices["fresh"] = list(range(len(fresh)))
        blocks.append(fresh)
    return _Data(digest, x, y, requested, indices, np.vstack(blocks))


def _refit(data, penalty):
    """Build the augmented system directly, with exactly one row per retained position."""
    keep = data.indices["retain"]
    n, d = len(keep), data.x.shape[1]
    design = np.zeros((n + d, d), dtype=np.float64)
    response = np.zeros((n + d, data.y.shape[1]), dtype=np.float64)
    design[:n], response[:n] = data.x[keep], data.y[keep]
    np.fill_diagonal(design[n:], math.sqrt(penalty))
    result, _, rank, _ = np.linalg.lstsq(design, response, rcond=None)
    _require(rank == d, "retained-only system is numerically rank deficient")
    return result


def _held_candidate(data, penalty):
    # A hold has no file. Reproduce the rejected calculation in memory only.
    x, y = data.x, data.y
    removed = data.indices["forget"]
    a, b = x[removed], y[removed]
    gram = x.T @ x - a.T @ a
    gram += penalty * np.eye(x.shape[1])
    return np.linalg.solve(gram, x.T @ y - a.T @ b)


def _gap(actual, reference):
    gap = np.abs(actual - reference)
    close = gap <= _OBJECTIVE["atol"] + _OBJECTIVE["rtol"] * np.abs(reference)
    return bool(close.all()), float(gap.max())


def _compare(data, weight, penalty):
    reference = _refit(data, penalty)
    actual, expected = data.probes @ weight, data.probes @ reference
    _require(all(np.isfinite(t).all() for t in (weight, reference, actual, expected)),
             "nonfinite head or score")
    weights_close, max_weight_gap = _gap(weight, reference)
    scores_close, max_score_gap = _gap(actual, expected)
    different = actual.argmax(axis=1) != expected.argmax(axis=1)
    groups = {}
    start = 0
    for group, n in data.sizes.items():
        part = slice(start, start + n)
        _, gap = _gap(actual[part], expected[part])
        groups[group] = dict(rows=n, max_score_gap=gap,
                             class_disagreements=int(different[part].sum()))
        start += n
    _require(start == len(data.probes), "group coverage mismatch")
    return dict(matches_reference=weights_close and scores_close and not bool(different.any()),
                weights_close=weights_close, scores_close=scores_close,
                max_weight_gap=max_weight_gap, max_score_gap=max_score_gap,
                class_disagreements=int(different.sum()), groups=groups,
                weights=weight.size, scores=actual.size, rows=len(different))


def _work(data, held):
    n, kept, removed = len(data.probes), len(data.indices["retain"]), len(data.requested)
    return dict(producer=dict(fit_rows=len(data.x) + kept, deletion_rows=2 * removed,
                              solves=3, probe_rows=4 * n),
                verification=dict(fit_rows=kept + (len(data.x) if held else 0),
                                  deletion_rows=removed if held else 0,
                                  solves=1 + int(held), probe_rows=2 * n))


def _proof(data, out, penalty, status):
    _require(status in ("exported", "held"), "unknown deletion verdict")
    head = out / "head.npz"
    held = status == "held"
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        if held:
            _require(not head.exists() and not head.is_symlink(), "unexpected output on hold")
            weight = _held_candidate(data, penalty)
            digest = file_hash = None
        else:
            file_hash = _sha(_read(head))
            model = Weights.load(head)
            _require(model.names == (_NAME,), "unexpected saved tensors")
            weight, digest = model[_NAME], model.digest
            _require(weight.dtype == np.dtype("<f8")
                     and weight.shape == (data.x.shape[1], data.y.shape[1]),
                     "wrong saved ridge shape or type")
            _require(file_hash == _sha(_read(head)), "saved head changed while loading")
        comparison = _compare(data, weight, penalty)
    _require(comparison["matches_reference"] == (not held),
             "independent comparison disagrees with the deletion verdict")
    return dict(format=FORMAT, status=status, source_sha256=data.digest, penalty=penalty,
                objective=_OBJECTIVE, groups=data.sizes, forget_indices=data.requested,
                assignments=[dict(group=k, table="fresh" if k == "fresh" else "training", indices=ids)
                             for k, ids in data.indices.items()],
                digest=digest, sha256=file_hash, comparison=comparison, cost=_work(data, held))


def _verify_producer(result, proof):
    for key in ("status", "digest", "sha256", "groups", "penalty"):
        _require(result[key] == proof[key], "producer and saved artifact differ")
    _require(result["tolerance"] == {k: _OBJECTIVE[k] for k in ("rtol", "atol")},
             "different producer tolerance")
    sub, ours = result["arms"]["subtract"], proof["comparison"]
    for key in ("matches_reference", "weights_close", "scores_close"):
        _require(sub[key] == ours[key], "producer and independent checks differ")
    for group, measurements in ours["groups"].items():
        _require(sub["groups"][group]["reference_disagreements"]
                 == measurements["class_disagreements"], "class disagreement recount differs")


def _decision(trace, proof):
    c = proof["comparison"]
    exported = proof["status"] == "exported"
    trace.emit("decide", "Saved head matches the independent fit" if exported else "Head withheld",
               "Every supplied row was checked. This test cannot establish information erasure.",
               metrics={"Max weight gap": c["max_weight_gap"], "Max score gap": c["max_score_gap"],
                        "Class disagreements": c["class_disagreements"], "Rows checked": c["rows"]},
               tags=dict(decision=proof["status"], proof=_sha(canonical(proof))))


def _impact(result):
    groups = result["arms"]["subtract"]["groups"]
    return dict(title="Label outcomes after subtraction vs the original fit",
                x=["Fixed", "Lost", "Wrong to wrong"], y=list(groups),
                z=[[r["fixed"], r["lost"], r["wrong_to_wrong"]] for r in groups.values()])


def _receipt(proof, stream):
    record = dict(proof, run=stream)
    return canonical(dict(record, checksum=_sha(canonical(record)))) + b"\n"


def _summary(proof, stream, raw):
    return {k: v for k, v in proof.items() if k not in ("assignments", "forget_indices")} | dict(
        verified=True, run=stream, receipt_sha256=_sha(raw))


def run(file, *, out, penalty=1.0, root=None):
    """Produce one new result, recording success only after reading back the head."""
    file, out = Path(file), Path(out)
    penalty = _penalty(penalty)
    _require(root is None or out.resolve() != Path(root).resolve(), "separate display and output")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    phase, verdict = "input", None
    try:
        data = _data(file)
        manager = Run(root, **_META) if root is not None else nullcontext()
        with manager as trace:
            if trace:
                trace.emit("inspect", "Freeze inputs and fit all four branches",
                           "Training rows and optional probes are grouped by role.",
                           metrics=dict(data.sizes, penalty=penalty),
                           cost=_work(data, False)["producer"])
            phase = "deletion"
            result = deletion.evaluate(file, output=out / "head.npz", penalty=penalty, root=None)
            verdict = result["status"]
            phase = "verification"
            if trace:
                trace.emit("verify", "Check the on-disk head" if verdict == "exported"
                           else "Reconstruct the withheld result without writing a head",
                           "Compare every score and class against a fresh retained-only solution.",
                           plots=[_impact(result)],
                           cost=_work(data, verdict == "held")["verification"])
            proof = _proof(data, out, penalty, verdict)
            _verify_producer(result, proof)
            _require(data.digest == _source(file), "source changed during removal")
            phase = "receipt"
            stream = None
            if trace:
                _decision(trace, proof)
                # A failed receipt write must leave a failed stream. Bind the next
                # deterministic terminal link now, then check the actual link on exit.
                _, terminal = _encode({"status": "completed"}, trace.head)
                stream = dict(id=trace.id, head=terminal, steps=trace.step)
            raw = _receipt(proof, stream)
            _write(out / "receipt.json", raw)
            _require(_read(out / "receipt.json") == raw, "receipt write mismatch")
        if trace:
            _require(trace.head == stream["head"], "terminal stream mismatch")
        return _summary(proof, stream, raw)
    except BaseException:
        # A partial directory remains evidence of the attempt and cannot be reused.
        try:
            _write(out / "failure.json", canonical(dict(phase=phase, producer=verdict)) + b"\n")
        except OSError:
            pass
        raise


def check(file, *, out, root=None, expected=None):
    """Read-only verification. An optional externally held SHA-256 pins the receipt."""
    file, out = Path(file), Path(out)
    failure = out / "failure.json"
    _require(not failure.exists() and not failure.is_symlink(), "failed removal attempt")
    raw = _read(out / "receipt.json")
    _require(expected is None or _sha(raw) == expected, "receipt differs from trusted digest")
    receipt = parse(raw)
    _require(type(receipt) is dict and receipt.get("format") == FORMAT, "unknown receipt")
    data = _data(file)
    _require(data.digest == receipt.get("source_sha256"), "different source bytes")
    proof = _proof(data, out, _penalty(receipt.get("penalty")), receipt.get("status"))
    stream = receipt.get("run")
    _require(raw == _receipt(proof, stream), "receipt differs from independent calculation")
    _require((root is None) == (stream is None), "supply the recorded display root only")
    if stream is not None:
        _require(type(stream) is dict, "invalid display receipt")
        record = inspect_run(root, stream.get("id"))
        _require(record["status"] == "completed" and all(record[k] == v for k, v in _META.items())
                 and stream == dict(id=record["id"], head=record["head"], steps=len(record["events"]))
                 and len(record["events"]) == 3 and record["events"][-1]["tags"] ==
                 dict(decision=proof["status"], proof=_sha(canonical(proof))),
                 "different or stale display")
    _require(data.digest == _source(file), "source changed during verification")
    return _summary(proof, stream, raw)


def tour(directory):
    """Create and recheck one fully synthetic three-class example."""
    from .viewer import export
    directory = Path(directory)
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    source, out, root = directory / "source.npz", directory / "operator", directory / "display"
    deletion.sample(source)
    first = run(source, out=out, root=root)
    result = check(source, out=out, root=root, expected=first["receipt_sha256"])
    report = export(root, directory / "report.html")
    return dict(result, report=dict(file="report.html", sha256=report["sha256"]),
                extra_check_cost=result["cost"]["verification"])


def main(argv=None):
    parser = argparse.ArgumentParser(prog="weightloom-unlearn", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("run", "Remove selected training rows into a new directory."),
                            ("check", "Check a prior result against the original bundle.")):
        p = commands.add_parser(name, help=help_text)
        p.add_argument("file", type=Path)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--root", type=Path)
        if name == "run":
            p.add_argument("--penalty", type=float, default=1.0)
        else:
            p.add_argument("--receipt-sha256", dest="expected")
    commands.add_parser("tour", help="Create a synthetic example and report.").add_argument("directory")
    options = vars(parser.parse_args(argv))
    command = options.pop("command")
    try:
        result = {"run": run, "check": check, "tour": tour}[command](**options)
        print(canonical(result).decode("ascii"))
        return 0 if result["status"] == "exported" else 1
    except (ArithmeticError, OSError, ValueError, RuntimeError, TypeError, KeyError, BadZipFile,
            np.linalg.LinAlgError, RecursionError) as exc:
        print(canonical(dict(status="error", type=type(exc).__name__, error=str(exc))).decode(),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
