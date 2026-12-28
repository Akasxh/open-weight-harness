"""A compact, temporary rank-one edit of Qwen2's penultimate MLP down projection.

Both factors and both arithmetic operations use FP32. Reversal copies the
original bytes back, since subtracting an outer product can lose precision.
Digests bind this site only. The caller separately verifies the checkpoint
and must keep the model isolated through the final restoration check.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import math
import os
import re
import stat

import numpy as np

from .record import canonical, parse


_FORMAT = "wsp.rank-patch.v1"
_MAX_HEADER = 4096
_MAX_FACTORS = 1 << 20
_MAX_WEIGHT = 256 << 20
_BLOCK_CELLS = 1 << 18


def _need(ok, message="invalid rank-one patch"):
    if not ok:
        raise ValueError(message)


def _layout(layer, shape):
    _need(type(layer) is int and 0 <= layer < 2**31)
    _need(type(shape) is list and len(shape) == 2 and all(type(n) is int and n > 0 for n in shape))
    _need(4 * sum(shape) <= _MAX_FACTORS and 4 * math.prod(shape) <= _MAX_WEIGHT)
    return dict(format=_FORMAT, architecture="qwen2", layer=layer, dtype="float32", shape=shape,
                site=f"model.layers.{layer}.mlp.down_proj.weight")


def _locate(model):
    """Require one exact, versioned CPU owner and an ordinary unhooked decoder."""
    import torch
    from transformers.models.qwen2.modeling_qwen2 import (
        Qwen2DecoderLayer, Qwen2ForCausalLM, Qwen2MLP, Qwen2Model,
    )
    from . import residual_model, torch_edit

    _need(type(model) is Qwen2ForCausalLM and type(model.model) is Qwen2Model,
          "expected a built-in Qwen2 causal language model")
    cfg = model.config
    _need(cfg.model_type == "qwen2" and cfg._attn_implementation == "eager"
          and model.model.config is cfg, "expected eager Qwen2 attention")
    residual_model._tables(torch, model)
    _need(not any("forward" in vars(m) for m in model.modules()), "patched forward method")
    n = cfg.num_hidden_layers
    layers = model.model.layers
    _need(type(n) is int and n >= 2 and type(layers) is torch.nn.ModuleList and len(layers) == n,
          "expected at least two decoder layers")
    layout = _layout(n - 2, [cfg.hidden_size, cfg.intermediate_size])
    block = layers[n - 2]
    _need(type(block) is Qwen2DecoderLayer and type(block.mlp) is Qwen2MLP
          and block.self_attn.layer_idx == n - 2, "unexpected penultimate decoder block")
    owner, key, weight, dtype = torch_edit._locate(model, layout["site"])
    _need(owner is block.mlp.down_proj and type(owner) is torch.nn.Linear and key == "weight"
          and owner.bias is None and [owner.out_features, owner.in_features] == layout["shape"]
          and list(weight.shape) == layout["shape"] and dtype == "float32" and weight.is_leaf
          and weight.storage_offset() == 0 and weight.untyped_storage().nbytes() == weight.numel() * 4,
          "expected a dedicated contiguous FP32 down projection")
    _need(not any(p._backward_hooks or getattr(p, "_post_accumulate_grad_hooks", None)
                  for p in model.parameters()), "parameter hooks are active")
    return layout, owner, weight


def _sha(buffer):
    return sha256(buffer).hexdigest()


def _vector(value, length):
    _need(type(value) is np.ndarray and value.dtype == np.float32 and value.shape == (length,)
          and np.isfinite(value).all() and np.any(value != 0),
          "expected a nonzero finite flat FP32 vector of the required length")
    return value.astype("<f4", order="C", copy=True)


def _measure(source, d, k, *, materialize):
    """Hash rounded cells and accumulate Open Weight Harness metrics in bounded row blocks."""
    _need(source.shape == (d.size, k.size) and source.dtype == np.float32 and source.flags.c_contiguous)
    blocks = max(1, _BLOCK_CELLS // k.size)
    result = np.empty_like(source) if materialize else None
    digest = sha256()
    count = 0
    base_sq = delta_sq = peak = 0.0
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            for i in range(0, d.size, blocks):
                sl = slice(i, i + blocks)
                old = source[sl]
                _need(np.isfinite(old).all(), "nonfinite projection parent")
                updated = old.copy()
                product = np.multiply(d[sl, None], k[None, :], dtype=np.float32)
                # Skip exact zero contributions, including underflow, to preserve signed zeros.
                np.add(old, product, out=updated, where=product != 0, dtype=np.float32)
                _need(np.isfinite(updated).all(), "nonfinite rank-one edit")
                if result is not None:
                    result[sl] = updated
                digest.update(updated)
                delta = np.subtract(updated, old, dtype=np.float64)
                count += int(np.count_nonzero(delta))
                base_sq += float(np.square(old, dtype=np.float64).sum())
                delta_sq += float(np.square(delta).sum())
                peak = max(peak, float(np.abs(delta).max()))
    except FloatingPointError:
        raise ValueError("rank-one update overflowed FP32") from None
    _need(count > 0, "rank-one edit rounded to the original projection")
    l2 = math.sqrt(delta_sq)
    metrics = dict(changed=count, l2=l2, relative=l2 / math.sqrt(base_sq) if base_sq else None,
                   max_abs=peak)
    return result, digest.hexdigest(), metrics


def _metadata(layout, parent, result, d, k, metrics):
    change = dict(name=layout["site"], shape=layout["shape"], before=parent, after=result, **metrics)
    return dict(layout, parent=parent, result=result, d_sha256=_sha(d), k_sha256=_sha(k), change=change)


@dataclass(frozen=True, slots=True, repr=False)
class RankPatch:
    """Immutable little-endian vectors and canonical metadata. No checkpoint or pickle."""

    _header: bytes
    _vectors: bytes

    def __post_init__(self):
        _need(type(self._header) is bytes and 0 < len(self._header) <= _MAX_HEADER
              and type(self._vectors) is bytes and 0 < len(self._vectors) <= _MAX_FACTORS)
        try:
            meta = parse(self._header)
            layout = _layout(meta["layer"], meta["shape"])
            parent, result = meta["parent"], meta["result"]
            _need(all(type(h) is str and re.fullmatch("[0-9a-f]{64}", h) for h in (parent, result)))
            _need(parent != result and len(self._vectors) == 4 * sum(layout["shape"]))
            d, k = self._factors(layout["shape"][0])
            _need(all(np.isfinite(v).all() and np.any(v != 0) for v in (d, k)))
            metrics = {key: meta["change"][key] for key in ("changed", "l2", "relative", "max_abs")}
            _need(type(metrics["changed"]) is int and 0 < metrics["changed"] <= math.prod(layout["shape"]))
            for field in ("l2", "relative", "max_abs"):
                value = metrics[field]
                _need((field == "relative" and value is None)
                      or (type(value) is float and math.isfinite(value) and value > 0))
            _need(self._header == canonical(_metadata(layout, parent, result, d, k, metrics)),
                  "rank-one header or factor digest mismatch")
        except (KeyError, TypeError, IndexError, RecursionError):
            raise ValueError("invalid rank-one patch") from None

    def _factors(self, split):
        raw = np.frombuffer(self._vectors, dtype="<f4")
        return raw[:split], raw[split:]

    def _file(self):
        data = self._header + b"\n" + self._vectors
        return data + sha256(data).digest()

    @property
    def receipt(self):
        """Fresh JSON metadata, including a Open Weight Harness change and the SHA-256 of the whole patch."""
        return dict(parse(self._header), patch_sha256=_sha(self._file()))

    def save(self, path):
        """Write one new private file and return a separate receipt to pin future loads."""
        with open(path, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as stream:
            stream.write(self._file())
            stream.flush()
            os.fsync(stream.fileno())
        return self.receipt

    @classmethod
    def load(cls, path, *, expected=None):
        """Validate framing, vector lengths and digests before touching any model."""
        limit = _MAX_HEADER + 1 + _MAX_FACTORS + 32
        with open(path, "rb", opener=lambda p, f: os.open(p, f | os.O_NOFOLLOW | os.O_NONBLOCK)) as stream:
            info = os.fstat(stream.fileno())
            _need(stat.S_ISREG(info.st_mode) and 32 < info.st_size <= limit, "bad rank patch size")
            raw = stream.read(limit + 1)
        _need(len(raw) == info.st_size and sha256(raw[:-32]).digest() == raw[-32:],
              "rank patch checksum mismatch")
        pos = raw.find(b"\n", 0, _MAX_HEADER + 1)
        _need(pos > 0, "missing rank patch header")
        patch = cls(raw[:pos], raw[pos + 1:-32])
        _expected(patch, expected)
        return patch

    @contextmanager
    def branch(self, model):
        """Recompute every binding against a fresh parent before installing the edit."""
        d, k = self._factors(self.receipt["shape"][0])
        with installed(model, d, k, expected=self.receipt):
            yield self


def _expected(patch, expected):
    if expected is not None:
        receipt = patch.receipt
        _need((type(expected) is str and expected == receipt["patch_sha256"])
              or (type(expected) is dict and canonical(expected) == canonical(receipt)),
              "rank-one patch differs from expected receipt")


def _prepare(model, d, k, *, materialize):
    layout, owner, weight = _locate(model)
    d, k = _vector(d, layout["shape"][0]), _vector(k, layout["shape"][1])
    source = weight.detach().numpy()
    if materialize:
        source = source.copy()
    parent = _sha(source)
    candidate, result, metrics = _measure(source, d, k, materialize=materialize)
    meta = _metadata(layout, parent, result, d, k, metrics)
    patch = RankPatch(canonical(meta), d.tobytes() + k.tobytes())
    return patch, owner, weight, source, candidate


def spec(model, d, k):
    """Return the exact receipt for W + d kᵀ without modifying the model.

    d has length hidden_size and k has length intermediate_size. Both must
    be one-dimensional NumPy float32 arrays. A zero or rounded-away edit fails.
    """
    return _prepare(model, d, k, materialize=False)[0].receipt


@contextmanager
def installed(model, d, k, *, expected=None):
    """Temporarily install a checked rank-one update, yielding a saveable RankPatch.

    The registered Parameter and its storage stay in place. Installation and
    restoration advance its version counter. This is for inference only.
    """
    import torch
    from . import residual_model, swap_lab

    with swap_lab._dedicated(model), torch.no_grad():
        patch, owner, weight, before, candidate = _prepare(model, d, k, materialize=True)
        _expected(patch, expected)
        receipt = patch.receipt
        owned = weight.detach()
        _need(_sha(owned.numpy()) == receipt["parent"], "parent changed during preparation")
        active = None
        try:
            owned.copy_(torch.from_numpy(candidate))
            del candidate
            _need(_sha(owned.numpy()) == receipt["result"], "rank-one installation failed")
            active = residual_model._stamp(model)
            yield patch
        finally:
            clean = False
            try:
                _, live_owner, live_weight = _locate(model)
                clean = (live_owner is owner and live_weight is weight
                         and live_weight.data_ptr() == owned.data_ptr()
                         and active == residual_model._stamp(model)
                         and _sha(owned.numpy()) == receipt["result"])
            finally:
                # If a caller replaced the Parameter, restore the original storage
                # only and flag the model for discard instead of certifying it.
                owned.copy_(torch.from_numpy(before))
                if _sha(owned.numpy()) != receipt["parent"]:
                    raise RuntimeError("rank-one parent restoration failed")
                if active is not None and not clean:
                    raise RuntimeError("model changed during rank-one branch, discard the trial")
