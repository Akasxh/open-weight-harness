"""Local, verified row subtraction for one fixed-feature ridge classifier."""

from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
import math
import os
from pathlib import Path
import zipfile

import numpy as np

from . import unlearn
from .evidence import predictions
from .record import Run
from .tensors import Weights, change

_MAX_BYTES = 16 << 20
_REQUIRED = {"features", "targets", "forget_indices"}
_FRESH = {"fresh_features", "fresh_targets"}
_RTOL, _ATOL = 1e-10, 1e-12
_SITE = "ridge.weight"
_ARMS = {
    "noop": ("Keep the full fit", "Fit all training rows. No deletion step."),
    "reference": ("Refit on retained rows", "Use independent augmented least squares."),
    "ascent": ("Take one ascent step", "Increase loss on the selected rows from the full fit."),
    "subtract": ("Remove row contributions", "Subtract the selected rows from both sums and solve again."),
}


def _destination(path):
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("choose a new .npz file")
    if path.exists() or path.is_symlink():
        raise FileExistsError("output file already exists")
    return path


def sample(file):
    """Write a deterministic, three-class example with a retained duplicate."""
    path = _destination(file)
    x = np.eye(3)[[0, 0, 1, 0, 2, 0, 0, 1]]
    y = np.eye(3)[[0, 2, 1, 2, 2, 0, 2, 1]]
    fresh = np.array([[1, .1, 0], [.8, .1, 0], [0, .8, .2], [0, .1, .8]])
    with open(path, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as f:
        np.savez(f, features=x, targets=y, forget_indices=np.array([1, 3, 6, 7]),
                 fresh_features=fresh, fresh_targets=np.eye(3)[[0, 1, 1, 2]])
    return dict(file=str(path), sha256=sha256(path.read_bytes()).hexdigest(),
                groups={"retain": 4, "forget": 4, "fresh": 4})


def _array(archive, member):
    # Check shape, storage type and byte count before materializing the array.
    fmt = np.lib.format
    with archive.open(member) as f:
        version = fmt.read_magic(f)
        if version == (1, 0):
            shape, fortran, dtype = fmt.read_array_header_1_0(f)
        elif version == (2, 0):
            shape, fortran, dtype = fmt.read_array_header_2_0(f)
        else:
            raise ValueError("expected NPY v1 or v2")
        if (dtype.kind not in "biuf" or dtype.itemsize > 8 or len(shape) not in (1, 2)
                or any(type(d) is not int or not 1 <= d <= 4096 for d in shape)):
            raise ValueError("expected a bounded numeric vector or matrix")
        size = math.prod(shape) * dtype.itemsize
        if f.tell() + size != member.file_size:
            raise ValueError("invalid tensor storage length")
        return np.frombuffer(f.read(size), dtype).reshape(shape, order="F" if fortran else "C")


def _load(path):
    path = Path(path)
    if path.suffix != ".npz" or not path.is_file() or path.stat().st_size > _MAX_BYTES:
        raise ValueError("expected a local .npz file of at most 16 MiB")
    try:
        with zipfile.ZipFile(path) as archive:
            members = archive.infolist()
            names = {m.filename.removesuffix(".npy") for m in members}
            if (names not in (_REQUIRED, _REQUIRED | _FRESH) or len(members) != len(names)
                    or sum(m.file_size for m in members) > _MAX_BYTES
                    or any(not m.filename.endswith(".npy") or m.compress_type not in
                           (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED) for m in members)):
                raise ValueError("expected exactly the required arrays and optional fresh pair within 16 MiB")
            return {m.filename[:-4]: _array(archive, m) for m in members}
    except (zipfile.BadZipFile, EOFError, RuntimeError) as exc:
        raise ValueError("invalid or unsupported NPZ archive") from exc


def _rows(arrays, prefix=""):
    x, y = arrays[prefix + "features"], arrays[prefix + "targets"]
    if (x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or x.shape[1] > 256
            or not 2 <= y.shape[1] <= 64 or not np.isfinite(x).all()):
        raise ValueError("align finite feature and target matrices with ≤256 features and 2–64 classes")
    if not np.all((y == 0) | (y == 1)) or not np.all(y.sum(axis=1) == 1):
        raise ValueError("targets must have exactly one 1 and otherwise zeros per row")
    return x.astype(float, copy=False), y.astype(float, copy=False)


def _prepare(arrays):
    x, y = _rows(arrays)
    ids = arrays["forget_indices"]
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not 0 < len(ids) < len(x)
            or (ids < 0).any() or (ids >= len(x)).any() or len(np.unique(ids)) != len(ids)):
        raise ValueError("choose a nonempty proper subset of distinct zero-based training indices")
    ids = np.sort(ids.astype(np.intp))
    keep = np.ones(len(x), dtype=bool)
    keep[ids] = False
    # Group before numbering. A public ordinal never names a source file position.
    blocks = {"retain": (x[keep], y[keep]), "forget": (x[ids], y[ids])}
    if "fresh_features" in arrays:
        f, t = _rows(arrays, "fresh_")
        if f.shape[1] != x.shape[1] or t.shape[1] != y.shape[1] or len(f) + len(x) > 4096:
            raise ValueError("match training dimensions and keep all rows within 4096")
        blocks["fresh"] = (f, t)
    sizes = {g: len(a) for g, (a, _) in blocks.items()}
    groups = {f"{g}-{i+1:04}": g for g, n in sizes.items() for i in range(n)}
    probes = np.vstack([a for a, _ in blocks.values()])
    labels = np.vstack([t for _, t in blocks.values()]).argmax(axis=1)
    return x, y, ids, probes, groups, dict(zip(groups, labels.tolist(), strict=True)), sizes


def _rmse(gap):
    peak = float(np.abs(gap).max())
    return peak * math.sqrt(float(np.mean((gap / peak) ** 2))) if peak else 0.0


def _measure(key, heads, scores, classes, groups, truth, sizes):
    paired = predictions(groups, truth, classes["noop"], classes[key])
    changed = Counter(groups[k] for k in paired["changed_ids"])
    shifts = Counter(groups[k] for k in paired["wrong_to_wrong_ids"])
    disagreements = Counter(g for k, g in groups.items() if classes[key][k] != classes["reference"][k])
    gap = scores[key] - scores["reference"]
    summary = {}
    start = 0
    for g, n in sizes.items():
        counts = paired["counts"]["groups"][g]
        summary[g] = dict(**counts, changed=changed[g], wrong_to_wrong=shifts[g],
                          reference_disagreements=disagreements[g], score_rmse=_rmse(gap[start:start+n]))
        start += n
    total = dict(**paired["counts"]["total"], changed=changed.total(), wrong_to_wrong=shifts.total(),
                 reference_disagreements=disagreements.total(), score_rmse=_rmse(gap))
    weights_close = bool(np.allclose(heads[key], heads["reference"], rtol=_RTOL, atol=_ATOL))
    scores_close = bool(np.allclose(scores[key], scores["reference"], rtol=_RTOL, atol=_ATOL))
    result = dict(matches_reference=weights_close and scores_close and not disagreements,
                  weights_close=weights_close, scores_close=scores_close, groups=summary, total=total,
                  max_weight_gap=float(np.abs(heads[key] - heads["reference"]).max()),
                  max_score_gap=float(np.abs(gap).max()))
    return result, paired["pairs"]


def _emit(run, key, result, pairs, groups, sizes, delta):
    title, note = _ARMS[key]
    total = result["total"]
    metrics = {"Changed classes": total["changed"], "Wrong to wrong": total["wrong_to_wrong"],
               "Disagree with refit": total["reference_disagreements"],
               "Max weight gap": result["max_weight_gap"], "Max score gap": result["max_score_gap"]}
    for g, s in result["groups"].items():
        metrics[g + " score RMSE"] = s["score_rmse"]
    fields = ["fixed", "lost", "wrong_to_wrong", "reference_disagreements"]
    plot = dict(title="Counts by group", x=["Fixed", "Lost", "Wrong to wrong", "Disagree with refit"],
                y=list(sizes), z=[[s[k] for k in fields] for s in result["groups"].values()])
    fit_rows = {"noop": sizes["retain"] + sizes["forget"], "reference": sizes["retain"]}.get(key, 0)
    run.emit("edit" if key in ("ascent", "subtract") else "verify", title,
             note + " Pairs compare label correctness with the full fit. Gaps use the retain-only refit.",
             metrics=metrics, changes=[delta], plots=[plot], pairs=pairs, expected=groups,
             cost=dict(fit_rows=fit_rows, deletion_rows=sizes["forget"] if not fit_rows else 0,
                       solves=int(key != "ascent"), probe_rows=len(groups)),
             tags={"branch": key, "reference match": "yes" if result["matches_reference"] else "no"})


def evaluate(file, *, output, root=None, penalty=1.0):
    """Verify subtraction against a retain-only fit before exporting one new ridge head."""
    dest = _destination(output)
    if type(penalty) not in (int, float) or not 0 < penalty < math.inf:
        raise ValueError("penalty must be positive and finite")
    try:
        penalty = float(penalty)
    except OverflowError as exc:
        raise ValueError("penalty must be positive and finite") from exc
    x, y, ids, probes, groups, truth, sizes = _prepare(_load(file))
    manager = nullcontext() if root is None else Run(
        root, task="unlearn", title="Does row subtraction reproduce retraining?",
        model="Fixed-feature ridge classifier", actor="NumPy", kind="Local data",
        goal="Check weights, scores and predicted classes against a retain-only refit.")
    arms = {}
    with manager as run:
        if run:
            run.emit("inspect", "Check the input groups",
                     "Rows use ordinals within each group. Fresh rows stay out of both fits.",
                     metrics={**sizes, "Features": x.shape[1], "Classes": y.shape[1], "Penalty": penalty})
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                heads = unlearn.compare(x, y, ids, penalty=penalty)
                scores = {k: probes @ heads[k] for k in _ARMS}
                if not all(np.isfinite(v).all() for v in (*heads.values(), *scores.values())):
                    raise ValueError("non-finite head or scores")
                classes = {k: dict(zip(groups, v.argmax(axis=1).tolist(), strict=True))
                           for k, v in scores.items()}
                for key in _ARMS:
                    result, pairs = _measure(key, heads, scores, classes, groups, truth, sizes)
                    arms[key] = result
                    delta = change(_SITE, heads["noop"], heads[key])
                    if run:
                        _emit(run, key, result, pairs, groups, sizes, delta)
        except (FloatingPointError, np.linalg.LinAlgError, OverflowError) as exc:
            raise ValueError("numerical failure during deletion verification") from exc
        verified = arms["subtract"]["matches_reference"]
        if run:
            run.emit("decide", "Head meets export checks" if verified else "Withhold the head",
                     "Require close weights and scores plus identical classes on every supplied row. "
                     "This check cannot establish privacy or erasure.",
                     metrics={"Relative tolerance": _RTOL, "Absolute tolerance": _ATOL},
                     tags={"decision": "eligible" if verified else "held"})
    receipt = dict(id=run.id, head=run.head, steps=run.step) if run else None
    result = dict(status="held", output=None, digest=None, sha256=None, penalty=penalty,
                  tolerance={"rtol": _RTOL, "atol": _ATOL}, groups=sizes, arms=arms, run=receipt)
    if verified:
        head = Weights({_SITE: heads["subtract"]})
        head.save(dest)
        result.update(status="exported", output=str(dest), digest=head.digest,
                      sha256=sha256(dest.read_bytes()).hexdigest())
    return result
