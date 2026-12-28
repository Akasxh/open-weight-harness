"""Physical, reversible query-head ablation on a local eager CPU classifier backbone.

Only the selected attention output projection is content-hashed. Callers must
verify the complete checkpoint and provide exclusive access to the model.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import re
import stat

import numpy as np

from .record import canonical, parse


_FORMAT = "wsp.head-edit.v1"
_MAX_SLICE = 64 << 20
_MAX_HEADER = 4096


def _require(ok, message="incompatible attention output projection"):
    if not ok:
        raise ValueError(message)


def _positive(n):
    return type(n) is int and n > 0


def _layout(architecture, layer, head, query_heads, kv_heads, head_dim, hidden):
    _require(architecture in ("gpt_neox", "qwen2"))
    _require(all(map(_positive, (query_heads, kv_heads, head_dim, hidden))))
    _require(type(layer) is int and layer >= 0 and type(head) is int and 0 <= head < query_heads)
    _require(query_heads % kv_heads == 0 and hidden * head_dim * 4 <= _MAX_SLICE)
    if architecture == "gpt_neox":
        _require(kv_heads == query_heads and hidden == query_heads * head_dim)
        path = f"gpt_neox.layers.{layer}.attention.dense.weight"
    else:
        path = f"model.layers.{layer}.self_attn.o_proj.weight"
    return dict(format=_FORMAT, architecture=architecture, site=path, layer=layer, head=head,
                query_heads=query_heads, kv_heads=kv_heads, head_dim=head_dim, dtype="float32",
                shape=[hidden, query_heads * head_dim], start=head * head_dim, stop=(head + 1) * head_dim)


def _locate(model, layer, head):
    """Check the packed query layout and rule out overlapping registered storage."""
    import torch

    config = getattr(model, "config", None)
    arch = getattr(config, "model_type", None)
    _require(isinstance(model, torch.nn.Module) and arch in ("gpt_neox", "qwen2"))
    _require(getattr(config, "_attn_implementation", None) == "eager", "require eager attention")
    hidden = getattr(config, "hidden_size", None)
    n = getattr(config, "num_attention_heads", None)
    kv = getattr(config, "num_key_value_heads", None) if arch == "qwen2" else n
    _require(_positive(n) and _positive(hidden))
    width = getattr(config, "head_dim", None)
    if width is None:
        _require(hidden % n == 0)
        width = hidden // n
    info = _layout(arch, layer, head, n, kv, width, hidden)
    layer_count = getattr(config, "num_hidden_layers", None)
    _require(_positive(layer_count) and layer < layer_count)
    try:
        layers = model.gpt_neox.layers if arch == "gpt_neox" else model.model.layers
        _require(len(layers) == layer_count)
        attn = layers[layer].attention if arch == "gpt_neox" else layers[layer].self_attn
        projection = attn.dense if arch == "gpt_neox" else attn.o_proj
        inputs = ([(attn.query_key_value, 3 * hidden)] if arch == "gpt_neox" else
                  [(attn.q_proj, n * width), (attn.k_proj, kv * width), (attn.v_proj, kv * width)])
    except (AttributeError, IndexError, KeyError, TypeError):
        raise ValueError("missing attention projection") from None
    _require(getattr(attn, "layer_idx", layer) == layer and getattr(attn, "head_dim", width) == width)
    _require(getattr(attn, "head_size", width) == width)
    _require(getattr(attn, "num_key_value_groups", n // kv) == n // kv)
    for module, out, inp in [(projection, hidden, n * width)] + [(p, size, hidden) for p, size in inputs]:
        _require(type(module) is torch.nn.Linear and "forward" not in vars(module))
        _require((module.out_features, module.in_features) == (out, inp))
        _require(type(module.weight) is torch.nn.Parameter and tuple(module.weight.shape) == (out, inp))
        _require(module.bias is None or tuple(module.bias.shape) == (out,))
    for module in model.modules():
        _require(not module.training, "call eval() before editing")
        _require(not (module._forward_hooks or module._forward_pre_hooks or module._backward_hooks
                      or module._backward_pre_hooks), "remove module hooks before editing")
    weight = projection.weight
    _require(weight.device.type == "cpu" and weight.dtype == torch.float32 and weight.is_contiguous()
             and weight.storage_offset() == 0 and weight.is_leaf and weight.layout == torch.strided)
    storage = weight.untyped_storage()
    _require(storage.nbytes() == weight.numel() * 4)
    low, high = storage.data_ptr(), storage.data_ptr() + storage.nbytes()
    owners = []
    for tensors, parameter in ((model.named_parameters(remove_duplicate=False), True),
                               (model.named_buffers(remove_duplicate=False), False)):
        for name, value in tensors:
            _require(value.device.type == "cpu" and value.layout == torch.strided,
                     "require unsharded CPU tensors")
            if parameter:
                _require(value.dtype == torch.float32, "require float32 parameters")
            other = value.untyped_storage()
            start, length = other.data_ptr(), other.nbytes()
            if length and start < high and low < start + length:
                owners.append(name)
    _require(owners == [info["site"]] and model.get_parameter(info["site"]) is weight,
             "projection must have one registered storage owner")
    return info, weight


def _digest(matrix):
    return sha256(np.ascontiguousarray(matrix, dtype="<f4")).hexdigest()


def _columns(meta):
    return np.s_[:, meta["start"]:meta["stop"]]


def _copy(weight, matrix, selection):
    import torch

    with torch.inference_mode():
        source = np.array(matrix[selection], dtype=np.float32, order="C", copy=True)
        weight[selection].copy_(torch.from_numpy(source))


@dataclass(frozen=True, slots=True, repr=False)
class HeadPatch:
    """Immutable projection-local receipt and exact original columns, with no pickle."""

    _header: bytes
    _original: bytes

    def __post_init__(self):
        _require(type(self._header) is bytes and len(self._header) <= _MAX_HEADER
                 and type(self._original) is bytes and len(self._original) <= _MAX_SLICE)
        meta = parse(self._header)
        try:
            layout = _layout(meta["architecture"], meta["layer"], meta["head"], meta["query_heads"],
                             meta["kv_heads"], meta["head_dim"], meta["shape"][0])
            for field in ("parent", "result"):
                _require(type(meta[field]) is str and re.fullmatch("[0-9a-f]{64}", meta[field]))
            _require(meta["parent"] != meta["result"])
            _require(len(self._original) == 4 * layout["shape"][0] * layout["head_dim"])
            data = np.frombuffer(self._original, dtype="<f4")
            changed = int(np.count_nonzero(data))
            _require(changed and np.isfinite(data).all(), "empty or nonfinite head edit")
            _require(self._header == canonical(dict(layout, parent=meta["parent"], result=meta["result"],
                                                    changed=changed)), "invalid patch metadata")
        except (IndexError, KeyError, TypeError):
            raise ValueError("invalid patch metadata") from None

    def _bytes(self):
        body = self._header + b"\n" + self._original
        return body + sha256(body).digest()

    @property
    def receipt(self):
        """JSON metadata with the SHA-256 of the complete patch file."""
        return dict(parse(self._header), patch_sha256=sha256(self._bytes()).hexdigest())

    def save(self, path):
        """Write an exclusive file. Preserve the returned receipt independently."""
        with open(path, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as dst:
            dst.write(self._bytes())
            dst.flush()
            os.fsync(dst.fileno())
        return self.receipt

    @classmethod
    def load(cls, path, *, expected=None):
        """Load a bounded patch, optionally pinning its file digest or full receipt."""
        limit = _MAX_HEADER + 1 + _MAX_SLICE + 32
        with open(Path(path), "rb", opener=lambda p, f: os.open(p, f | os.O_NOFOLLOW | os.O_NONBLOCK)) as src:
            info = os.fstat(src.fileno())
            _require(stat.S_ISREG(info.st_mode) and info.st_size <= limit)
            raw = src.read(limit + 1)
        _require(32 < len(raw) <= limit and sha256(raw[:-32]).digest() == raw[-32:],
                 "corrupt head patch")
        header, split, data = raw[:-32].partition(b"\n")
        _require(split, "missing patch header")
        patch = cls(header, data)
        if expected is not None:
            _require(expected == patch.receipt["patch_sha256"] or canonical(expected) == canonical(patch.receipt),
                     "head patch differs from expected receipt")
        return patch

    def _change(self, model, reverse):
        meta = parse(self._header)
        layout, weight = _locate(model, meta["layer"], meta["head"])
        _require(all(layout[k] == meta[k] for k in layout), "head layout changed")
        parent, result = (meta["result"], meta["parent"]) if reverse else (meta["parent"], meta["result"])
        before = weight.detach().numpy().copy()
        _require(np.isfinite(before).all() and _digest(before) == parent,
                 "projection differs from required finite parent")
        candidate = before.copy()
        columns = _columns(meta)
        saved = np.frombuffer(self._original, dtype="<f4").reshape(-1, meta["head_dim"])
        if reverse:
            _require(not np.any(before[columns].view(np.uint32)), "ablated columns changed")
            candidate[columns] = saved
        else:
            _require(before[columns].astype("<f4", copy=False).tobytes() == self._original,
                     "head values differ from patch")
            candidate[columns] = 0
        _require(_digest(candidate) == result, "replacement digest mismatch")
        try:
            _copy(weight, candidate, columns)
            _require(_digest(weight.detach().numpy()) == result, "weight write failed")
        except BaseException:
            _copy(weight, before, columns)
            raise
        return weight, before, result

    def apply(self, model):
        """Apply to the recorded projection parent. Return its new digest."""
        return self._change(model, False)[2]

    def revert(self, model):
        """Restore only an intact, matching ablated projection."""
        return self._change(model, True)[2]

    @contextmanager
    def branch(self, model):
        """Temporarily own the projection, restoring it even on an exceptional exit."""
        import torch

        meta = parse(self._header)
        weight, before, result = self._change(model, False)
        owned = weight.detach()
        try:
            with torch.no_grad():
                yield self
        finally:
            valid = False
            try:
                layout, live = _locate(model, meta["layer"], meta["head"])
                valid = (live is weight and live.data_ptr() == owned.data_ptr()
                         and all(layout[k] == meta[k] for k in layout)
                         and _digest(owned.numpy()) == result)
            finally:
                # A replaced Parameter is not ours to overwrite. Restore the
                # original storage, then explicitly fail the enclosing trial.
                _copy(owned, before, _columns(meta) if valid else np.s_[:, :])
                if not valid or _digest(owned.numpy()) != meta["parent"]:
                    raise RuntimeError("projection changed during ablation, discard the trial")


def _make(model, layer, head):
    meta, weight = _locate(model, layer, head)
    matrix = weight.detach().numpy().copy()
    _require(np.isfinite(matrix).all(), "projection must be finite")
    original = matrix[_columns(meta)].astype("<f4", order="C", copy=True)
    parent = _digest(matrix)
    matrix[_columns(meta)] = 0
    meta.update(parent=parent, result=_digest(matrix), changed=int(np.count_nonzero(original)))
    return HeadPatch(canonical(meta), original.tobytes())


def spec(model, layer, head):
    """Describe a nonempty physical edit without changing the model."""
    return _make(model, layer, head).receipt


@contextmanager
def ablated(model, layer, head, *, expected=None):
    """Yield a temporary HeadPatch, optionally checking spec() or the parent digest."""
    patch = _make(model, layer, head)
    if expected is not None:
        _require(expected == patch.receipt["parent"] or canonical(expected) == canonical(patch.receipt),
                 "projection differs from expected specification")
    with patch.branch(model):
        yield patch
