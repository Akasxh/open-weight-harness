"""Portable absolute output-row versions for a dedicated CPU decoder.

Rows are in caller order. The first three and next three may carry paired
versions and row seven may be shared across versions. Every artifact archives
all seven parent and target rows. The full checkpoint identity binds the
parent. The target digest covers the seven ordered replacement rows.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import os
import re
import stat

import numpy as np

from . import residual_model as lm
from . import swap_lab
from .record import canonical, parse


_FORMAT = "wsp.tag-patch.v1"
_ROWS = 7
_MAX_WIDTH = 32768
_HEADER = 4096
_LIMIT = _HEADER + 1 + 2 * _ROWS * _MAX_WIDTH * 4
_FIELDS = {"state_sha256", "tied", "same_parameter", "model_type", "vocab_size",
           "hidden_size", "input_name", "output_name"}


def _need(ok, message="invalid output-row patch"):
    if not ok:
        raise ValueError(message)


def _hex(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def _schema(parent, ids):
    _need(type(parent) is dict and parent.keys() == _FIELDS and _hex(parent["state_sha256"]),
          "expected a complete residual model identity")
    _need(type(parent["tied"]) is bool and type(parent["same_parameter"]) is bool
          and (not parent["same_parameter"] or parent["tied"]))
    _need(parent["model_type"] in ("gpt_neox", "qwen2"))
    for field in ("input_name", "output_name"):
        name = parent[field]
        _need(type(name) is str and len(name) <= 256
              and re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_0-9]+)*\.weight", name))
    _need(parent["input_name"] != parent["output_name"])
    vocab, width = parent["vocab_size"], parent["hidden_size"]
    _need(type(vocab) is int and _ROWS <= vocab <= swap_lab._MAX_VOCAB
          and type(width) is int and 1 <= width <= _MAX_WIDTH and width * vocab <= swap_lab._MAX_TABLE,
          "invalid vocabulary dimensions")
    _need(type(ids) in (list, tuple) and len(ids) == _ROWS
          and all(type(i) is int and 0 <= i < vocab for i in ids) and len(set(ids)) == _ROWS,
          "expected seven distinct vocabulary IDs")
    return width


def _array(raw, width):
    _need(type(raw) is bytes and len(raw) == _ROWS * width * 4, "wrong row payload length")
    return np.frombuffer(raw, dtype="<f4").reshape(_ROWS, width)


def _check_rows(weight, ids, expected):
    """Compare CPU bytes, including zero signs, without copying the full table."""
    actual = weight.detach().numpy().view(np.uint32)
    wanted = expected.view(np.uint32)
    _need(all(np.array_equal(actual[row], wanted[i]) for i, row in enumerate(ids)),
          "ordered output rows differ from the patch")


def _check_rest(torch, original, work, ids):
    old = original.detach().view(torch.int32)
    new = work.detach().view(torch.int32)
    start = 0
    for stop in sorted(ids) + [len(old)]:
        _need(torch.equal(old[start:stop], new[start:stop]), "an unselected output row changed")
        start = stop + 1


@dataclass(frozen=True, slots=True, repr=False)
class TagPatch:
    """Immutable checkpoint binding and two ordered FP32 snapshots. Use create or load."""

    _identity: bytes
    _ids: tuple
    _source: bytes
    _target: bytes

    def __post_init__(self):
        _need(type(self._identity) is bytes and len(self._identity) <= _HEADER and type(self._ids) is tuple)
        parent = self.parent_identity
        width = _schema(parent, self._ids)
        _need(canonical(parent) == self._identity)
        for data in (self._source, self._target):
            _need(np.isfinite(_array(data, width)).all(), "nonfinite output row")

    @property
    def parent_identity(self):
        return parse(self._identity)

    @property
    def class_ids(self):
        return list(self._ids)

    @property
    def parent_rows(self):
        """Read-only source matrix in the supplied class order."""
        return _array(self._source, self.parent_identity["hidden_size"])

    @property
    def values(self):
        """Read-only absolute target matrix in the supplied class order."""
        return _array(self._target, self.parent_identity["hidden_size"])

    @property
    def source(self):
        return sha256(self._source).hexdigest()

    @property
    def head(self):
        """Target ordered-row digest. A full branch digest is produced at install time."""
        return sha256(self._target).hexdigest()

    def _binding(self):
        parent = self.parent_identity
        return dict(format=_FORMAT, dtype="<f4", shape=[_ROWS, parent["hidden_size"]],
                    parent_identity=parent, class_ids=self.class_ids, source=self.source, head=self.head)

    @property
    def digest(self):
        """SHA-256 of the canonical binding, independent of archive framing."""
        return sha256(canonical(self._binding())).hexdigest()

    def _header(self):
        return canonical(dict(self._binding(), digest=self.digest)) + b"\n"

    @property
    def file_sha256(self):
        h = sha256(self._header())
        h.update(self._source)
        h.update(self._target)
        return h.hexdigest()

    @property
    def receipt(self):
        return dict(self._binding(), digest=self.digest, file_sha256=self.file_sha256)

    @property
    def cost(self):
        """Work for a successful branch, excluding caller scoring and file operations."""
        parent = self.parent_identity
        table = parent["vocab_size"] * parent["hidden_size"]
        rows = _ROWS * parent["hidden_size"]
        return dict(model_identity_hashes=3, temporary_output_hashes=2, cloned_output_cells=table,
                    assigned_output_cells=rows, checked_source_cells=rows, checked_output_cells=table)

    def save(self, path):
        """Write one exclusive private archive. Keep the returned file SHA-256 separately."""
        with open(path, "xb", opener=lambda p, f: os.open(p, f, 0o600)) as dst:
            for part in (self._header(), self._source, self._target):
                dst.write(part)
            dst.flush()
            os.fsync(dst.fileno())
        return self.file_sha256

    @contextmanager
    def branch(self, model):
        """Install on a detached output copy, verifying every output row before use.

        The proof receives restored_sha256 on exit. Only trust it after a
        successful exit. No forward call or persistent model change is made.
        """
        import torch

        parent = self.parent_identity
        emb, head, src, dst, tied = lm._tables(torch, model)
        x, y = emb.weight, head.weight
        _need((model.config.model_type, src, dst, tied, x is y, head.out_features, head.in_features)
              == (parent["model_type"], parent["input_name"], parent["output_name"], parent["tied"],
                  parent["same_parameter"], parent["vocab_size"], parent["hidden_size"]),
              "inconsistent checkpoint layout")
        _check_rows(y, self._ids, self.parent_rows)
        input_stamp = x.data_ptr(), x._version
        columns = np.arange(head.in_features, dtype=np.int64)
        with lm.installed(model, self.class_ids, columns, self.values, parent=parent) as proof:
            live_emb, live_head = lm._tables(torch, model)[:2]
            _need(live_emb is emb and live_emb.weight is x and input_stamp == (x.data_ptr(), x._version)
                  and live_head is head and head.weight is not y and head.weight.data_ptr() != y.data_ptr()
                  and not proof["branch_tied"], "output-only installation failed")
            _check_rows(head.weight, self._ids, self.values)
            _check_rest(torch, y, head.weight, self._ids)
            proof.update(digest=self.digest, source=self.source, head=self.head, cost=self.cost)
            yield proof


def create(parent_identity, class_ids, parent_rows, values):
    """Freeze seven complete source and replacement rows against lm.identity(model)."""
    width = _schema(parent_identity, class_ids)
    for matrix in (parent_rows, values):
        _need(type(matrix) is np.ndarray and matrix.dtype == np.float32 and matrix.shape == (_ROWS, width),
              "expected two aligned seven-row NumPy FP32 matrices")
    return TagPatch(canonical(parent_identity), tuple(class_ids),
                    parent_rows.astype("<f4", copy=False).tobytes(order="C"),
                    values.astype("<f4", copy=False).tobytes(order="C"))


def load(path, *, expected):
    """Load a bounded archive pinned to a caller-provided file SHA-256. No pickle."""
    _need(_hex(expected), "supply a trusted file SHA-256")
    with open(path, "rb", opener=lambda p, f: os.open(p, f | os.O_NOFOLLOW | os.O_NONBLOCK)) as src:
        info = os.fstat(src.fileno())
        _need(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= _LIMIT, "invalid archive size")
        raw = src.read(_LIMIT + 1)
    _need(len(raw) == info.st_size and sha256(raw).hexdigest() == expected, "file digest mismatch")
    end = raw.find(b"\n", 0, _HEADER + 1)
    _need(0 < end <= _HEADER, "missing archive header")
    try:
        header = parse(raw[:end])
        parent, ids = header["parent_identity"], header["class_ids"]
        size = _ROWS * _schema(parent, ids) * 4
        _need(len(raw) == end + 1 + 2 * size, "unexpected payload length")
        split = end + 1 + size
        patch = TagPatch(canonical(parent), tuple(ids), raw[end+1:split], raw[split:])
    except (TypeError, KeyError, RecursionError):
        raise ValueError("invalid output-row patch") from None
    _need(raw[:end+1] == patch._header(), "archive differs from canonical content")
    return patch
