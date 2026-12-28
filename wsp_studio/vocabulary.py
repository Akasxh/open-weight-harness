"""Inspect and temporarily swap two vocabulary rows on an already loaded CPU model."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from itertools import chain
import os
from pathlib import Path
import re
import sys

from .record import canonical, parse


_FORMAT = "wsp.vocabulary.v1"
_MAX_FILE = 4096
_DTYPES = ("float32", "float16", "bfloat16")


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _digest(value):
    _need(type(value) is str and re.fullmatch("[0-9a-f]{64}", value), "expected SHA-256")


@dataclass(frozen=True, slots=True)
class Layout:
    """Raw CPU weight digests and registered owner names. No weight values."""
    input_name: str
    output_name: str
    shape: tuple[int, int]
    dtype: str
    tied: bool
    same_parameter: bool
    input_digest: str
    output_digest: str

    def __post_init__(self):
        for name in (self.input_name, self.output_name):
            _need(type(name) is str and re.fullmatch(r"[A-Za-z0-9_.-]{1,240}\.weight", name),
                  "expected a short registered weight path")
        _need(self.input_name != self.output_name and type(self.shape) is tuple
              and len(self.shape) == 2 and all(type(n) is int and n > 0 for n in self.shape)
              and self.dtype in _DTYPES, "unsupported vocabulary dimensions or dtype")
        _digest(self.input_digest)
        _digest(self.output_digest)
        _need(type(self.tied) is bool and type(self.same_parameter) is bool
              and (not self.same_parameter or self.tied)
              and (not self.tied or self.input_digest == self.output_digest),
              "inconsistent vocabulary tie metadata")


@dataclass(frozen=True, slots=True)
class Swap:
    """Portable two-row recipe bound to both source tensors and their tie relation."""
    parent: Layout
    rows: tuple[int, int]
    scope: str
    output_after: str

    def __post_init__(self):
        _need(type(self.parent) is Layout and self.scope in ("shared", "output_only"),
              "expected a vocabulary layout and explicit scope")
        _need(type(self.rows) is tuple and len(self.rows) == 2
              and all(type(i) is int for i in self.rows)
              and 0 <= self.rows[0] < self.rows[1] < self.parent.shape[0],
              "expected two distinct, sorted vocabulary row IDs")
        _digest(self.output_after)
        _need(self.output_after != self.parent.output_digest, "rows have identical bytes")

    @property
    def result(self):
        shared = self.scope == "shared" and self.parent.tied
        return replace(self.parent, tied=shared, same_parameter=shared and self.parent.same_parameter,
                       input_digest=self.output_after if shared else self.parent.input_digest,
                       output_digest=self.output_after)

    @property
    def digest(self):
        return sha256(canonical({"format": _FORMAT, **asdict(self)})).hexdigest()

    def _file(self):
        return canonical({"format": _FORMAT, "digest": self.digest, **asdict(self)}) + b"\n"

    def save(self, path):
        """Create a fresh JSON file with no tensor values or model code."""
        with open(path, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as f:
            f.write(self._file())

    @classmethod
    def load(cls, path, *, expected_digest=None):
        if not Path(path).is_file():
            raise ValueError("expected a recipe file")
        with open(path, "rb") as f:
            raw = f.read(_MAX_FILE + 1)
        _need(len(raw) <= _MAX_FILE, "oversized swap recipe")
        try:
            d = parse(raw)
            parent = d["parent"]
            layout = Layout(**{**parent, "shape": tuple(parent["shape"])})
            p = cls(layout, tuple(d["rows"]), d["scope"], d["output_after"])
        except (KeyError, TypeError, RecursionError) as exc:
            raise ValueError("invalid swap recipe") from exc
        _need(p._file() == raw and (expected_digest is None or expected_digest == p.digest),
              "recipe format or digest mismatch")
        return p


def _storage(tensor):
    store = tensor.untyped_storage()
    start = store.data_ptr()
    return start, start + store.nbytes()


def _overlaps(a, b):
    return max(a[0], b[0]) < min(a[1], b[1])


def _owners(torch, model):
    _need(isinstance(model, torch.nn.Module) and sys.byteorder == "little",
          "use a CPU module on a little-endian host")
    try:
        emb, head = model.get_input_embeddings(), model.get_output_embeddings()
    except AttributeError as exc:
        raise ValueError("expected registered input and output embedding accessors") from exc
    _need(type(emb) is torch.nn.Embedding and emb.max_norm is None
          and type(head) is torch.nn.Linear and head.bias is None
          and "forward" not in vars(emb) and "forward" not in vars(head),
          "expected a plain Embedding without renormalization and a biasless Linear")
    hooks = ("forward_hooks", "forward_pre_hooks", "backward_hooks", "backward_pre_hooks")
    _need(not any(getattr(torch.nn.modules.module, "_global_" + h, None) for h in hooks),
          "global module hooks are active")
    names = {}
    for path, module in model.named_modules(remove_duplicate=False):
        _need(not module.training and not any(getattr(module, "_" + h, None) for h in hooks)
              and not hasattr(module, "_hf_hook") and getattr(module, "_compiled_call_impl", None) is None,
              "use a dedicated eager eval model without hooks")
        if module is emb or module is head:
            _need(module not in names, "ambiguous vocabulary module alias")
            names[module] = path + ".weight"
    _need(len(names) == 2, "both vocabulary modules must be registered")
    x, y = emb.weight, head.weight
    shape = (emb.num_embeddings, emb.embedding_dim)
    _need(type(x) is torch.nn.Parameter and type(y) is torch.nn.Parameter
          and shape == (head.out_features, head.in_features) and x.dtype == y.dtype,
          "input and output vocabulary geometry differs")
    for owner, p in ((emb, x), (head, y)):
        _need(owner._parameters.get("weight") is p
              and p.device.type == "cpu" and p.layout == torch.strided and not p.is_nested
              and p.is_contiguous() and not p.is_conj() and not p.is_neg() and not p.is_inference()
              and p.dtype in (torch.float16, torch.bfloat16, torch.float32)
              and tuple(p.shape) == shape and p.numel() and not p._backward_hooks
              and not getattr(p, "_post_accumulate_grad_hooks", None),
              "expected finite, contiguous, versioned CPU vocabulary parameters")
    spans = _storage(x), _storage(y)
    tied = x.data_ptr() == y.data_ptr()  # Shape, dtype and dense row order already match.
    _need(tied or not _overlaps(*spans), "partial or ambiguous vocabulary storage overlap")
    own = {names[emb]: x, names[head]: y}
    for name, p in chain(model.named_parameters(remove_duplicate=False),
                         model.named_buffers(remove_duplicate=False)):
        if own.get(name) is p:
            continue
        _need(p.device.type == "cpu" and p.layout == torch.strided and not p.is_nested,
              "cannot establish independent CPU storage")
        area = _storage(p)
        _need(not any(_overlaps(area, bound) for bound in spans), "additional vocabulary storage alias")
    return emb, head, names[emb], names[head], tied


def _hash(torch, weight, *, rows=None, validate=False):
    """Stream raw row-major bytes, optionally in the proposed order."""
    w = weight.detach()
    if validate:
        for chunk in w.view(-1).split(1 << 20):
            _need(torch.isfinite(chunk).all().item(), "nonfinite vocabulary weight")
    raw = memoryview(w.view(-1).view(torch.uint8).numpy())
    if rows is None:
        return sha256(raw).hexdigest()
    width = w.shape[1] * w.element_size()
    a, b = (i * width for i in rows)
    h = sha256()
    for piece in (raw[:a], raw[b:b+width], raw[a+width:b], raw[a:a+width], raw[b+width:]):
        h.update(piece)
    return h.hexdigest()


def _read(torch, model):
    emb, head, a, b, tied = _owners(torch, model)
    x, y = emb.weight, head.weight
    x_hash = _hash(torch, x, validate=True)
    y_hash = x_hash if tied else _hash(torch, y, validate=True)
    layout = Layout(a, b, tuple(x.shape), str(x.dtype).removeprefix("torch."),
                    tied, x is y, x_hash, y_hash)
    return layout, emb, head


def inspect(model):
    """Check actual registered CPU storage, independent of configuration flags."""
    import torch

    return _read(torch, model)[0]


def propose(model, a, b, *, scope):
    """Bind an exchange to both full source tensors without changing either."""
    import torch

    _need(type(a) is int and type(b) is int and a != b and scope in ("shared", "output_only"),
          "provide two distinct integer IDs and an explicit swap scope")
    parent, _, head = _read(torch, model)
    rows = min(a, b), max(a, b)
    _need(0 <= rows[0] and rows[1] < parent.shape[0], "token outside vocabulary")
    return Swap(parent, rows, scope, _hash(torch, head.weight, rows=rows))


def forecast(patch, input_ids, attention_mask=None):
    """Flag active prefixes exposed to altered input embeddings, in batch order."""
    import torch

    ids = input_ids
    _need(type(patch) is Swap and torch.is_tensor(ids) and ids.device.type == "cpu"
          and ids.dtype in (torch.int32, torch.int64) and ids.ndim == 2 and ids.numel()
          and ids.min().item() >= 0 and ids.max().item() < patch.parent.shape[0],
          "expected nonempty CPU integer [batch, time] vocabulary IDs")
    a, b = patch.rows
    selected = (ids == a) | (ids == b)
    if attention_mask is not None:
        m = attention_mask
        _need(torch.is_tensor(m) and m.device.type == "cpu" and m.shape == ids.shape
              and not m.is_complex() and ((m == 0) | (m == 1)).all().item()
              and m.bool().any(dim=1).all().item(), "expected aligned binary mask with active rows")
        selected &= m.bool()
    counts = selected.sum(dim=1).tolist()
    changed = patch.result.tied
    return dict(exposed=[n > 0 for n in counts], hazard=[changed and n > 0 for n in counts],
                counts=counts, input_changes=changed)


def predict(patch, logits):
    """Swap only the last-axis scores. This assumes the head input stays fixed."""
    import torch

    _need(type(patch) is Swap and torch.is_tensor(logits) and logits.device.type == "cpu"
          and logits.is_floating_point() and logits.ndim >= 1 and logits.numel()
          and logits.shape[-1] == patch.parent.shape[0], "expected CPU logits with vocabulary last")
    with torch.no_grad():
        y = logits.detach().clone(memory_format=torch.contiguous_format)
        for chunk in y.view(-1).split(1 << 20):
            _need(torch.isfinite(chunk).all().item(), "nonfinite logit")
        a, b = patch.rows
        y[..., [a, b]] = y[..., [b, a]]
        return y


@contextmanager
def branch(model, patch):
    """Install one private vocabulary copy, then restore both original Parameters."""
    import torch

    _need(type(patch) is Swap, "expected a Swap")
    with torch.no_grad():
        parent, emb, head = _read(torch, model)
        _need(parent == patch.parent, "stale vocabulary parent")
        x, y = emb.weight, head.weight
        original = x._version, y._version, x.data_ptr(), y.data_ptr()
        # Keep version counters for the copy without changing the caller’s forward mode.
        with torch.inference_mode(False), torch.no_grad():
            work = torch.nn.Parameter(y.detach().clone(), requires_grad=y.requires_grad)
            a, b = patch.rows
            work[[a, b]] = work[[b, a]]
            _need(_hash(torch, work) == patch.output_after, "invalid swapped output digest")
            active_input = x
            if patch.result.tied:
                active_input = work if x is y else torch.nn.Parameter(work.detach(), requires_grad=x.requires_grad)
        working = active_input._version, work._version, active_input.data_ptr(), work.data_ptr()
        try:
            emb._parameters["weight"] = active_input
            head._parameters["weight"] = work
            src, dst, _, _, tied = _owners(torch, model)
            _need(src is emb and dst is head and src.weight is active_input and dst.weight is work
                  and tied == patch.result.tied, "parameter installation failed")
            yield model
        finally:
            live = emb._parameters.get("weight"), head._parameters.get("weight")
            emb._parameters["weight"] = x
            head._parameters["weight"] = y
            restored, old_emb, old_head = _read(torch, model)
            if (restored != parent or old_emb is not emb or old_head is not head
                    or emb.weight is not x or head.weight is not y
                    or original != (x._version, y._version, x.data_ptr(), y.data_ptr())):
                raise RuntimeError("original vocabulary changed during the branch")
            if (live[0] is not active_input or live[1] is not work
                    or working != (active_input._version, work._version, active_input.data_ptr(), work.data_ptr())
                    or _hash(torch, work) != patch.output_after):
                raise RuntimeError("temporary vocabulary changed unexpectedly, original restored")
