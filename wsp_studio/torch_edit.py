"""Inference-only sparse edits to a loaded, ordinary CPU PyTorch module."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import chain
import math
import os
from pathlib import Path
import re
import sys

import numpy as np

from .record import canonical, parse

_FORMAT = "wsp.torch.v1"
_WIDTH = {"bfloat16": 2, "float16": 2, "float32": 4}
_MAX_BYTES = 256 << 20
_MAX_FILE = 16 << 10


def _name(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.:-]{0,255}", name):
        raise ValueError("expected a short parameter name such as head.weight")


def _spec(shape, dtype):
    if (dtype not in _WIDTH or not 1 <= len(shape) <= 16
            or any(type(d) is not int or d <= 0 for d in shape)
            or math.prod(shape) * _WIDTH[dtype] > _MAX_BYTES):
        raise ValueError("select one nonempty fp16, bf16 or fp32 parameter up to 256 MiB")


def _indices(indices, size):
    if (type(indices) is not tuple or not 1 <= len(indices) <= 64
            or any(type(i) is not int or not 0 <= i < size for i in indices)
            or tuple(sorted(set(indices))) != indices):
        raise ValueError("expected 1–64 distinct, sorted, in-range flat indices")


def _values(raw, dtype):
    if dtype == "bfloat16":
        return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
    return np.frombuffer(raw, "<f2" if dtype == "float16" else "<f4")


@dataclass(frozen=True, slots=True)
class TorchPatch:
    """Exact selected bytes and whole-parameter digests. Use propose() or load()."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    indices: tuple[int, ...]
    before: bytes = field(repr=False)
    after: bytes = field(repr=False)
    parent: str
    result: str

    def __post_init__(self):
        _name(self.name)
        if type(self.shape) is not tuple or type(self.dtype) is not str:
            raise ValueError("invalid patch metadata")
        _spec(self.shape, self.dtype)
        _indices(self.indices, math.prod(self.shape))
        width = _WIDTH[self.dtype]
        for raw in (self.before, self.after):
            if (type(raw) is not bytes or len(raw) != width * len(self.indices)
                    or not np.isfinite(_values(raw, self.dtype)).all()):
                raise ValueError("invalid or non-finite replacement bytes")
        if any(self.before[i:i+width] == self.after[i:i+width]
               for i in range(0, len(self.before), width)):
            raise ValueError("each replacement must change stored bytes after rounding")
        for h in (self.parent, self.result):
            if type(h) is not str or not re.fullmatch("[0-9a-f]{64}", h):
                raise ValueError("invalid parameter digest")
        if self.parent == self.result:
            raise ValueError("expected distinct parent and result")

    @property
    def replacements(self):
        """What will actually be installed, after rounding to the target dtype."""
        return dict(zip(self.indices, _values(self.after, self.dtype).tolist(), strict=True))

    def _data(self):
        return dict(format=_FORMAT, name=self.name, shape=self.shape, dtype=self.dtype,
                    indices=self.indices, before=self.before.hex(), after=self.after.hex(),
                    parent=self.parent, result=self.result)

    @property
    def digest(self):
        return sha256(canonical(self._data())).hexdigest()

    def _file(self):
        return canonical(dict(patch=self._data(), sha256=self.digest)) + b"\n"

    def save(self, path):
        """Write a new private JSON file. Existing paths are never replaced."""
        with open(path, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as f:
            f.write(self._file())

    @classmethod
    def load(cls, path, *, expected_digest=None):
        if not Path(path).is_file():
            raise ValueError("expected a regular patch file")
        with open(path, "rb") as f:
            raw = f.read(_MAX_FILE + 1)
        if len(raw) > _MAX_FILE:
            raise ValueError("oversized patch")
        try:
            d = parse(raw)["patch"]
            p = cls(d["name"], tuple(d["shape"]), d["dtype"], tuple(d["indices"]),
                    bytes.fromhex(d["before"]), bytes.fromhex(d["after"]), d["parent"], d["result"])
        except (KeyError, TypeError, RecursionError) as exc:
            raise ValueError("invalid patch file") from exc
        if p._file() != raw or (expected_digest is not None and p.digest != expected_digest):
            raise ValueError("patch format or digest mismatch")
        return p


def _locate(model, name):
    import torch

    _name(name)
    if sys.byteorder != "little" or not isinstance(model, torch.nn.Module):
        raise ValueError("expected a PyTorch module on a little-endian host")
    if any(m.training for m in model.modules()):
        raise ValueError("use an isolated model in eval() mode")
    path, _, key = name.rpartition(".")
    try:
        owner = model.get_submodule(path)
        p = model.get_parameter(name)
    except AttributeError as exc:
        raise ValueError("unknown parameter") from exc
    if (type(p) is not torch.nn.Parameter or owner._parameters.get(key) is not p
            or p.device.type != "cpu" or p.layout != torch.strided or p.is_nested
            or not p.is_contiguous()
            or p.is_conj() or p.is_neg()):
        raise ValueError("expected an ordinary contiguous CPU parameter")
    dtype = str(p.dtype).removeprefix("torch.")
    _spec(tuple(p.shape), dtype)
    store = p.untyped_storage()
    lo = store.data_ptr()
    hi = lo + store.nbytes()
    for alias, other in chain(model.named_parameters(remove_duplicate=False),
                              model.named_buffers(remove_duplicate=False)):
        if alias == name or other.device.type != "cpu":
            continue
        if other.layout != torch.strided:
            raise ValueError("cannot rule out aliasing with non-strided CPU state")
        storage = other.untyped_storage()
        start = storage.data_ptr()
        if other is p or (start < hi and lo < start + storage.nbytes()):
            raise ValueError(f"selected parameter shares storage with {alias}")
    return owner, key, p, dtype


def _raw(tensor):
    import torch

    # The byte view works for bfloat16 even when NumPy lacks that dtype.
    return tensor.detach().view(-1).view(torch.uint8).numpy().reshape(-1, tensor.element_size())


def _norm(raw, dtype):
    total = 0.0
    for start in range(0, len(raw), 1 << 18):
        values = _values(raw[start:start + (1 << 18)], dtype)
        if not np.isfinite(values).all():
            raise ValueError("non-finite value in selected parameter")
        total += float(np.square(values, dtype=np.float64).sum())
    return math.sqrt(total)


def _hash(name, p, raw, indices=(), data=b""):
    """Stream the logical edited bytes during proposal without making a second tensor."""
    h = sha256(canonical([name, str(p.dtype), list(p.shape)]) + b"\0")
    width = p.element_size()
    start = 0
    for j, i in enumerate(indices):
        h.update(raw[start:i])
        h.update(data[j*width:(j+1)*width])
        start = i + 1
    h.update(raw[start:])
    return h.hexdigest()


def propose(model, name, replacements):
    """Bind flat row-major replacements to the exact bytes of a named parameter."""
    import torch

    _, _, p, dtype = _locate(model, name)
    if not isinstance(replacements, Mapping) or not 1 <= len(replacements) <= 64:
        raise ValueError("supply a mapping of 1–64 flat indices to finite numbers")
    if any(type(i) is not int for i in replacements):
        raise ValueError("indices must be integers")
    indices = tuple(sorted(replacements))
    _indices(indices, p.numel())
    values = [replacements[i] for i in indices]
    try:
        if any(type(x) not in (int, float) or not math.isfinite(x) for x in values):
            raise ValueError("expected finite numeric replacements")
        rounded = torch.tensor(values, dtype=p.dtype, device="cpu")
    except (OverflowError, RuntimeError) as exc:
        raise ValueError("replacement exceeds parameter precision") from exc
    raw = _raw(p)
    _norm(raw, dtype)  # Validate every entry, including untouched cells.
    before = raw[list(indices)].tobytes()
    after = _raw(rounded).tobytes()
    return TorchPatch(name, tuple(p.shape), dtype, indices, before, after, _hash(name, p, raw),
                      _hash(name, p, raw, indices, after))


@dataclass(slots=True)
class EditReceipt:
    before: str
    after: str
    restored: str | None = None


def _emit(run, patch, norm, reverse=False):
    delta = _values(patch.after, patch.dtype).astype(float) - _values(patch.before, patch.dtype)
    before, after = patch.parent, patch.result
    if reverse:
        before, after = after, before
        delta = -delta
    l2 = math.sqrt(float(np.square(delta).sum()))
    change = dict(name=patch.name, shape=list(patch.shape), before=before, after=after,
                  l2=l2, relative=l2 / norm if norm else None, max_abs=float(np.abs(delta).max()),
                  changed=int(np.count_nonzero(delta)))
    plot = dict(title="Signed changes by flat index", x=list(map(str, patch.indices)),
                y=["Delta"], z=[delta.tolist()])
    run.emit("restore" if reverse else "edit",
             "Restore original parameter" if reverse else "Install temporary parameter copy",
             "Digests cover the selected named parameter only.",
             changes=[change], plots=[plot],
             tags={"patch": patch.digest, "dtype": patch.dtype, "parent": before, "result": after})


@contextmanager
def branch(model, patch, *, run=None):
    """Swap one private parameter copy for evaluation and verify restoration on exit."""
    import torch

    if not isinstance(patch, TorchPatch):
        raise ValueError("expected a TorchPatch")
    owner, key, original, dtype = _locate(model, patch.name)
    raw = _raw(original)
    if (tuple(original.shape) != patch.shape or dtype != patch.dtype
            or _hash(patch.name, original, raw) != patch.parent
            or raw[list(patch.indices)].tobytes() != patch.before):
        raise ValueError("parameter does not match the patch parent")
    base_norm = _norm(raw, dtype)
    with torch.no_grad():
        copy = torch.nn.Parameter(original.detach().clone(), requires_grad=original.requires_grad)
        edited = _raw(copy)
        edited[list(patch.indices)] = np.frombuffer(patch.after, np.uint8).reshape(-1, copy.element_size())
        if _hash(patch.name, copy, edited) != patch.result:
            raise ValueError("patch result digest mismatch")
        receipt = EditReceipt(patch.parent, patch.result)
        announced = False
        try:
            owner._parameters[key] = copy
            if model.get_parameter(patch.name) is not copy:
                raise RuntimeError("module did not expose the installed parameter")
            if run is not None:
                _emit(run, patch, base_norm)
                announced = True
            yield receipt
        finally:
            active = owner._parameters.get(key)
            owner._parameters[key] = original
            restored = model.get_parameter(patch.name)
            receipt.restored = _hash(patch.name, restored, _raw(restored))
            if restored is not original or receipt.restored != patch.parent:
                raise RuntimeError("original parameter changed during the branch")
            if active is not copy or _hash(patch.name, copy, _raw(copy)) != patch.result:
                raise RuntimeError("temporary parameter changed unexpectedly. Original restored")
            if announced:
                _emit(run, patch, _norm(edited, dtype), reverse=True)
