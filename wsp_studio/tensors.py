"""Bounded NumPy weight edits. No model, network, or pickled objects."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import zipfile
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path

import numpy as np

_MAX_ELEMENTS = 1 << 22
_MAX_BYTES = 64 << 20
_MAX_TENSORS = 256
_MANIFEST_BYTES = 128 << 10
_FLOATS = (np.dtype("<f2"), np.dtype("<f4"), np.dtype("<f8"))
_FORMAT = "wsp.patch.v1"


def _name(name):
    if (not isinstance(name, str) or name == "__metadata__"
            or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.:-]{0,255}", name)):
        raise ValueError("expected a short tensor name such as layer.1.proj")
    return name


def _number(x):
    if isinstance(x, bool) or not isinstance(x, Real):
        raise ValueError("expected a finite number")
    try:
        x = float(x)
    except OverflowError as exc:
        raise ValueError("expected a finite number") from exc
    if not math.isfinite(x):
        raise ValueError("expected a finite number")
    return x


def _integer(x, lo, hi):
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or not lo <= x <= hi:
        raise ValueError(f"expected an integer in [{lo}, {hi}]")
    return int(x)


def _size(shape, dtype):
    if dtype not in _FLOATS or dtype.metadata:
        raise ValueError("weights must be little-endian float16, float32 or float64")
    if not 1 <= len(shape) <= 8 or min(shape) < 1 or math.prod(shape) > _MAX_ELEMENTS:
        raise ValueError("expected a nonempty tensor of 1–8 dimensions and ≤4,194,304 values")
    return math.prod(shape) * dtype.itemsize


def _array(x, *, integers=False):
    a = np.asarray(x)
    if integers and a.dtype.kind in "iu":
        _size(a.shape, np.dtype("<f8"))
        a = a.astype(np.float64)
    _size(a.shape, a.dtype)
    if not np.isfinite(a).all():
        raise ValueError("tensor contains NaN or infinity")
    return a


def _pair(before, after):
    a, b = _array(before), _array(after)
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError("tensor shapes and dtypes must match exactly")
    return a, b


def _delta(a, b):
    with np.errstate(over="ignore"):
        return _array(np.subtract(b, a, dtype=np.float64))


def _norm(x):
    peak = float(np.max(np.abs(x), initial=0))
    if peak == 0:
        return 0.0
    scaled = x.astype(np.float64, copy=False) / peak
    return _number(peak * math.sqrt(float(np.sum(scaled ** 2))))


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


@dataclass(frozen=True, slots=True)
class _Tensor:
    shape: tuple
    dtype: str
    data: bytes = field(repr=False)
    digest: str = field(init=False)

    def __post_init__(self):
        h = hashlib.sha256(_json([self.shape, self.dtype]) + b"\0")
        h.update(self.data)
        object.__setattr__(self, "digest", h.hexdigest())

    def view(self):
        # Fresh array metadata and immutable backing bytes, even after setflags.
        return np.frombuffer(self.data, dtype=self.dtype).reshape(self.shape)

    @classmethod
    def capture(cls, value):
        a = _array(value)
        return cls(a.shape, a.dtype.str, a.tobytes(order="C"))


def _state_digest(tensors):
    return hashlib.sha256(_json({k: v.digest for k, v in tensors.items()})).hexdigest()


def _change(name, before, after):
    a, b = _pair(before.view(), after.view())
    delta = _delta(a, b)
    norm, base = _norm(delta), _norm(a)
    return {
        "name": _name(name), "shape": list(a.shape), "l2": norm,
        "relative": _number(norm / base) if base else None,
        "max_abs": float(np.abs(delta).max()),
        "changed": int(np.count_nonzero(a != b)),
        "before": before.digest, "after": after.digest,
    }


def change(name, before, after):
    """Summarize equal-shape, equal-dtype floating arrays for Run.emit(changes=...)."""
    return _change(name, _Tensor.capture(before), _Tensor.capture(after))


def stats(a):
    """Population moments, zeros, and norms in the tensor's original units."""
    dtype = str(np.asarray(a).dtype)
    a = _array(a, integers=True)
    peak = float(np.abs(a).max())
    scaled = a.astype(np.float64, copy=False) / (peak or 1.0)
    return {
        "shape": list(a.shape), "dtype": dtype, "size": a.size,
        "zeros": int(a.size - np.count_nonzero(a)), "min": float(a.min()), "max": float(a.max()),
        "mean": float(scaled.mean()) * peak, "std": float(scaled.std()) * peak,
        "rms": math.sqrt(float(np.mean(scaled ** 2))) * peak,
        "l2": _norm(a), "max_abs": peak,
    }


def protected_norm(before, after, mask):
    """L2 of the delta restricted to True entries. No mask broadcasting."""
    a, b = _pair(before, after)
    mask = np.asarray(mask)
    if mask.shape != a.shape or mask.dtype != bool:
        raise ValueError("expected a boolean mask of the same shape")
    return _norm(_delta(a, b)[mask])


def _svd_input(a):
    a = _array(a)
    if a.ndim != 2 or min(a.shape) > 512 or a.size * min(a.shape) > 1 << 27:
        raise ValueError("SVD needs a smaller matrix (see docs/tensors.md)")
    return a.astype(np.float64, copy=False)


def spectrum(a, k=8):
    """Top k singular values and their fraction of squared Frobenius norm."""
    a = _svd_input(a)
    k = _integer(k, 1, 512)
    s = _array(np.linalg.svd(a, compute_uv=False))
    rel = s / s[0] if s[0] else s
    energy = rel ** 2
    return {
        "singular_values": s[:k].tolist(),
        "rank": int(np.count_nonzero(rel > max(a.shape) * np.finfo(np.float64).eps)),
        "energy": float(energy[:k].sum() / energy.sum()) if s[0] else None,
    }


def _bins(n, limit, labels):
    if labels is None:
        labels = range(n)
    if isinstance(labels, str) or len(labels) != n:
        raise ValueError("provide one label per original axis entry")
    count = min(n, _integer(limit, 1, 64))
    intervals = [(i * n // count, (i + 1) * n // count) for i in range(count)]
    ticks = [str(labels[a]) if a + 1 == b else f"{labels[a]}–{labels[b-1]}" for a, b in intervals]
    if any(not t.strip() or len(t) > 96 or not t.isprintable() for t in ticks):
        raise ValueError("plot labels must have 1–96 characters")
    return intervals, ticks


def heatmap(title, matrix, *, x=None, y=None, rows=16, cols=24, reduction="mean"):
    """Pool rectangular tiles by mean or signed peak, with inclusive axis labels."""
    a = _array(matrix, integers=True)
    if (not isinstance(title, str) or not title.strip()
            or len(title) > 160 or not title.isprintable() or a.ndim != 2):
        raise ValueError("expected a title of 1–160 characters and a 2D matrix")
    if reduction not in ("mean", "peak"):
        raise ValueError("choose 'mean' or 'peak'")
    yy, yt = _bins(a.shape[0], rows, y)
    xx, xt = _bins(a.shape[1], cols, x)
    z = []
    for r, end_r in yy:
        row = []
        for c, end_c in xx:
            tile = a[r:end_r, c:end_c]
            if reduction == "peak":
                row.append(float(tile.flat[np.abs(tile).argmax()]))
            else:
                peak = float(np.abs(tile).max())
                row.append(float((tile.astype(np.float64) / peak).mean()) * peak if peak else 0.0)
        z.append(row)
    return {"title": title, "x": xt, "y": yt, "z": z}


def delta_heatmap(title, before, after, **kwargs):
    """Show after minus before. Default to signed peaks to preserve sparse edits."""
    kwargs.setdefault("reduction", "peak")
    return heatmap(title, _delta(*_pair(before, after)), **kwargs)


def _cast(a, value):
    with np.errstate(over="ignore", invalid="ignore"):
        return _array(value.astype(a.dtype, copy=False))


def rank1(a, left, right, scale=1.0):
    """Add scale * outer(left, right) to a 2D weight matrix."""
    a = _array(a)
    u, v = _array(left, integers=True), _array(right, integers=True)
    if u.ndim != 1 or v.ndim != 1 or a.shape != (u.size, v.size):
        raise ValueError("expected vectors matching the matrix rows and columns")
    with np.errstate(over="ignore", invalid="ignore"):
        return _cast(a, a + _number(scale) * np.outer(u.astype(float), v.astype(float)))


def interpolate(a, b, alpha=0.5):
    """Return (1-alpha)*a + alpha*b for alpha in [0, 1]."""
    a, b = _pair(a, b)
    alpha = _number(alpha)
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    return _cast(a, (1 - alpha) * a.astype(float) + alpha * b.astype(float))


def task_vector(a, source, target, scale=1.0):
    """Apply the directed difference between two compatible donor tensors."""
    a, source = _pair(a, source)
    _, target = _pair(a, target)
    with np.errstate(over="ignore", invalid="ignore"):
        return _cast(a, a + _number(scale) * _delta(source, target))


def ablate(a, indices, axis=0):
    """Zero whole slices along a nonnegative axis."""
    a = _array(a)
    axis = _integer(axis, 0, a.ndim - 1)
    if isinstance(indices, (int, np.integer)):
        indices = [indices]
    if not isinstance(indices, (list, tuple, range, np.ndarray)) or np.ndim(indices) != 1:
        raise ValueError("choose an index or a list of indices")
    ids = [_integer(i, 0, a.shape[axis] - 1) for i in indices]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("choose distinct indices")
    out = a.copy()
    out[(slice(None),) * axis + (ids,)] = 0
    return out


def truncate(a, rank):
    """Best rank-at-most-rank approximation in float64, cast to original dtype."""
    a = _array(a)
    matrix = _svd_input(a)
    rank = _integer(rank, 0, min(a.shape))
    if rank == 0:
        return np.zeros_like(a)
    if rank == min(a.shape):
        return a.copy()
    u, s, vh = np.linalg.svd(matrix, full_matrices=False)
    return _cast(a, (u[:, :rank] * s[:rank]) @ vh[:rank])


def prune(a, fraction):
    """Zero floor(fraction * size) lowest magnitudes, including existing zeros."""
    a = _array(a)
    fraction = _number(fraction)
    if not 0 <= fraction <= 1:
        raise ValueError("fraction must be in [0, 1]")
    n = math.floor(a.size * fraction)
    out = a.copy(order="C")
    if n:
        out.ravel()[np.argsort(np.abs(a.ravel()), kind="stable")[:n]] = 0
    return out


def quantize(a, bits=8):
    """Simulate symmetric per-tensor rounding and dequantize to the input dtype."""
    a = _array(a)
    q = (1 << (_integer(bits, 2, 16) - 1)) - 1
    peak = float(np.abs(a).max())
    if not peak:
        return a.copy()
    return _cast(a, np.rint(a.astype(float) / peak * q) / q * peak)


def _new(path):
    return open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600))


def _selection(available, names=None):
    if names is None:
        names = available
    if isinstance(names, str):
        names = [names]
    keys = tuple(_name(key) for key in names)
    if not 1 <= len(keys) <= _MAX_TENSORS or len(keys) != len(set(keys)):
        raise ValueError("select 1–256 distinct tensor names")
    if not set(keys) <= set(available):
        raise ValueError("unknown tensor name in selection")
    return tuple(sorted(keys))


@contextmanager
def _archive(path, *, patch=False):
    sides = 2 if patch else 1
    capacity = sides * _MAX_BYTES + (8 << 20)
    if Path(path).stat().st_size > capacity:
        raise ValueError("oversized archive")
    try:
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            if (len(names) > sides * _MAX_TENSORS + int(patch)
                    or len(names) != len(set(names))
                    or sum(i.file_size for i in z.infolist()) > capacity):
                raise ValueError("duplicate entries or oversized archive")
            yield z
    except (zipfile.BadZipFile, EOFError, RuntimeError) as exc:
        raise ValueError("invalid or unsupported archive") from exc


def _read_array(z, name, remaining):
    # Check the NPY header and size before allocation. Never deserialize objects.
    fmt = np.lib.format
    with z.open(name) as src:
        version = fmt.read_magic(src)
        if version == (1, 0):
            shape, fortran, dtype = fmt.read_array_header_1_0(src)
        elif version == (2, 0):
            shape, fortran, dtype = fmt.read_array_header_2_0(src)
        else:
            raise ValueError("expected a v1 or v2 NPY member")
        size = _size(shape, dtype)
        if size > remaining or src.tell() + size != z.getinfo(name).file_size:
            raise ValueError("weight budget exceeded or incorrect array byte count")
        return np.frombuffer(src.read(size), dtype).reshape(shape, order="F" if fortran else "C")


def _write_array(z, name, a):
    with z.open(name, "w") as dst:
        np.lib.format.write_array(dst, a, allow_pickle=False)


def _load_safetensors(path, names):
    from safetensors import safe_open

    with safe_open(path, framework="numpy") as f:
        keys = _selection(f.keys(), names)
        total = 0
        for k in keys:
            view = f.get_slice(k)
            dtype = {"F16": "<f2", "F32": "<f4", "F64": "<f8"}.get(view.get_dtype())
            if dtype is None:
                raise ValueError("select float16, float32 or float64 tensors")
            total += _size(view.get_shape(), np.dtype(dtype))
        if total > _MAX_BYTES:
            raise ValueError("select at most 64 MiB of weights")
        return {k: f.get_tensor(k) for k in keys}


@dataclass(frozen=True, slots=True)
class Patch:
    """A reversible edit to named tensors on one exact checkpoint."""

    parent: str
    result: str
    _entries: tuple = field(repr=False)

    def __post_init__(self):
        for h in (self.parent, self.result):
            if not isinstance(h, str) or not re.fullmatch("[a-f0-9]{64}", h):
                raise ValueError("expected a SHA-256 digest")
        if self.parent == self.result or _selection(self.names) != self.names:
            raise ValueError("expected distinct states and sorted edit names")
        for _, a, b in self._entries:
            if a.shape != b.shape or a.dtype != b.dtype or a.digest == b.digest:
                raise ValueError("expected changed tensors with matching shape and dtype")

    @property
    def names(self):
        return tuple(k for k, a, b in self._entries)

    @property
    def digest(self):
        edits = [(k, a.digest, b.digest) for k, a, b in self._entries]
        return hashlib.sha256(_json([_FORMAT, self.parent, self.result, edits])).hexdigest()

    def before(self, name):
        return {k: a for k, a, b in self._entries}[name].view()

    def after(self, name):
        return {k: b for k, a, b in self._entries}[name].view()

    def changes(self):
        return [_change(k, a, b) for k, a, b in self._entries]

    def _manifest(self):
        return _json(dict(format=_FORMAT, parent=self.parent, result=self.result,
                          names=self.names, digest=self.digest))

    def save(self, path):
        """Write an exclusive archive with full, exact before and after values."""
        with _new(path) as dst, zipfile.ZipFile(dst, "w") as z:
            z.writestr("manifest.json", self._manifest())
            for i, (_, a, b) in enumerate(self._entries):
                _write_array(z, f"before-{i}.npy", a.view())
                _write_array(z, f"after-{i}.npy", b.view())

    @classmethod
    def load(cls, path):
        with _archive(path, patch=True) as z:
            if ("manifest.json" not in z.namelist()
                    or z.getinfo("manifest.json").file_size > _MANIFEST_BYTES):
                raise ValueError("missing or oversized patch manifest")
            raw = z.read("manifest.json")
            m = json.loads(raw)
            if (not isinstance(m, dict) or m.get("format") != _FORMAT
                    or not isinstance(m.get("names"), list)):
                raise ValueError("unsupported patch manifest")
            keys = _selection(m["names"])
            expected = {f"{side}-{i}.npy" for side in ("before", "after") for i in range(len(keys))}
            if set(z.namelist()) != expected | {"manifest.json"}:
                raise ValueError("missing or unexpected patch entries")
            entries = []
            remaining = _MAX_BYTES
            for i, k in enumerate(keys):
                a = _read_array(z, f"before-{i}.npy", remaining)
                b = _read_array(z, f"after-{i}.npy", remaining)
                remaining -= a.nbytes
                entries.append((k, _Tensor.capture(a), _Tensor.capture(b)))
            patch = cls(m.get("parent"), m.get("result"), tuple(entries))
            if patch._manifest() != raw:
                raise ValueError("patch digest or manifest mismatch")
            return patch


class Weights:
    """Keep the initial checkpoint intact and move a separate working pointer."""

    def __init__(self, tensors):
        if not isinstance(tensors, Mapping):
            raise ValueError("expected a mapping of names to arrays")
        self._base = {}
        total = 0
        for k in _selection(tensors):
            a = _array(tensors[k])
            total += a.nbytes
            if total > _MAX_BYTES:
                raise ValueError("select at most 64 MiB of weights")
            self._base[k] = _Tensor.capture(a)
        self._state = self._base

    @property
    def names(self):
        return tuple(self._state)

    @property
    def base_digest(self):
        return _state_digest(self._base)

    @property
    def digest(self):
        return _state_digest(self._state)

    def __getitem__(self, name):
        return self._state[name].view()

    def _build(self, replacements):
        entries = tuple((k, self._state[k], b) for k, b in sorted(replacements.items())
                        if self._state[k].digest != b.digest)
        if not entries:
            raise ValueError("proposal changes no tensor bytes")
        return Patch(self.digest, _state_digest(self._state | replacements), entries)

    def propose(self, updates):
        """Snapshot replacements against the current state without applying them."""
        if not isinstance(updates, Mapping):
            raise ValueError("expected a mapping of names to new arrays")
        replacements = {}
        for k in _selection(self.names, updates):
            _, value = _pair(self[k], updates[k])
            replacements[k] = _Tensor.capture(value)
        return self._build(replacements)

    def diff(self, other):
        """Create a reversible patch from this state to another aligned checkpoint."""
        if not isinstance(other, Weights) or self.names != other.names:
            raise ValueError("both checkpoints must contain exactly the same names")
        return self._build(other._state)

    def _next(self, patch, *, reverse=False):
        if not isinstance(patch, Patch):
            raise ValueError("expected a Patch")
        src, dst = (patch.result, patch.parent) if reverse else (patch.parent, patch.result)
        if self.digest != src:
            raise ValueError("current checkpoint does not match patch parent or reverse input")
        state = self._state.copy()
        for k, a, b in patch._entries:
            if reverse:
                a, b = b, a
            if k not in state or state[k].digest != a.digest:
                raise ValueError("patch input tensor mismatch")
            state[k] = b
        if _state_digest(state) != dst:
            raise ValueError("patch output digest mismatch")
        return state

    def compose(self, *patches):
        """Combine independent proposals on this state. Reject any name overlap."""
        if len(patches) < 2:
            raise ValueError("provide at least two patches")
        replacements = {}
        for p in patches:
            self._next(p)
            if set(p.names).intersection(replacements):
                raise ValueError("conflicting edits to the same tensor")
            replacements.update({k: b for k, a, b in p._entries})
        return self._build(replacements)

    def apply(self, patch):
        self._state = self._next(patch)

    def revert(self, patch):
        self._state = self._next(patch, reverse=True)

    def reset(self):
        self._state = self._base

    @contextmanager
    def branch(self, patch=None):
        """Always roll back to the state at entry, including on exceptions."""
        previous = self._state
        try:
            if patch is not None:
                self.apply(patch)
            yield self
        finally:
            self._state = previous

    def save(self, path):
        """Export the selected working tensors to a fresh local file."""
        suffix = Path(path).suffix
        if suffix == ".safetensors":
            from safetensors.numpy import save
            data = save({k: self[k] for k in self.names})
            with _new(path) as dst:
                dst.write(data)
        elif suffix == ".npz":
            with _new(path) as dst, zipfile.ZipFile(dst, "w") as z:
                for k in self.names:
                    _write_array(z, k + ".npy", self[k])
        else:
            raise ValueError("use .npz or .safetensors")

    @classmethod
    def load(cls, path, *, names=None):
        """Load selected local tensors. Only the selection defines this state."""
        path = Path(path)
        if path.suffix == ".safetensors":
            from safetensors import SafetensorError
            try:
                return cls(_load_safetensors(path, names))
            except SafetensorError as exc:
                raise ValueError("invalid safetensors checkpoint") from exc
        if path.suffix != ".npz":
            raise ValueError("use .npz or .safetensors")
        with _archive(path) as z:
            if any(not n.endswith(".npy") for n in z.namelist()):
                raise ValueError("expected a NumPy .npz checkpoint")
            keys = _selection([n[:-4] for n in z.namelist()], names)
            remaining = _MAX_BYTES
            arrays = {}
            for k in keys:
                arrays[k] = _read_array(z, k + ".npy", remaining)
                remaining -= arrays[k].nbytes
            return cls(arrays)
