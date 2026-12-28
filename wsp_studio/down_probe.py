"""One right-padded Qwen2 backbone pass and one last-position vocabulary projection."""

from __future__ import annotations

from contextlib import ExitStack
import math

import numpy as np

from . import residual_model


_ROWS, _TIME = 8, 64


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _sites(torch, model):
    head = residual_model._tables(torch, model)[1]
    c = model.config
    _need(c.model_type == "qwen2" and c._attn_implementation == "eager"
          and c.max_position_embeddings >= _TIME and c.num_hidden_layers >= 2,
          "expected an eager Qwen2 decoder with at least two layers and 64 positions")
    base = model.model
    _need(len(base.layers) == c.num_hidden_layers and head is model.lm_head,
          "decoder or language-model head mismatch")
    down = base.layers[-2].mlp.down_proj
    norm = base.norm
    _need(type(down) is torch.nn.Linear and "forward" not in vars(down) and down.bias is None
          and down._parameters.get("weight") is down.weight
          and tuple(down.weight.shape) == (down.out_features, down.in_features)
          == (head.in_features, c.intermediate_size), "expected a plain penultimate MLP down projection")
    eps = getattr(norm, "variance_epsilon", None)
    _need(type(eps) in (int, float) and math.isfinite(eps) and eps > 0 and eps == c.rms_norm_eps
          and norm._parameters.get("weight") is norm.weight and norm.weight.shape == (head.in_features,)
          and "forward" not in vars(norm), "expected the final Qwen2 RMSNorm")
    return base, head, down, norm, float(eps)


def _batch(torch, prefixes, vocab):
    _need(type(prefixes) is list and len(prefixes) == _ROWS
          and all(type(row) is list and 1 <= len(row) <= _TIME
                  and all(type(i) is int and 0 <= i < vocab for i in row) for row in prefixes),
          "expected exactly eight lists of 1–64 vocabulary IDs")
    ids = torch.zeros((_ROWS, _TIME), dtype=torch.long, device="cpu")
    mask = torch.zeros_like(ids)
    for i, row in enumerate(prefixes):
        ids[i, :len(row)] = torch.tensor(row, dtype=torch.long, device="cpu")
        mask[i, :len(row)] = 1
    positions = mask * torch.arange(_TIME, dtype=torch.long, device="cpu")
    return dict(input_ids=ids, attention_mask=mask, position_ids=positions)


def _check(torch, value, shape):
    _need(torch.is_tensor(value) and value.device.type == "cpu" and value.dtype == torch.float32
          and value.layout == torch.strided and not value.is_nested and tuple(value.shape) == shape
          and torch.isfinite(value).all().item(), "expected finite aligned CPU FP32 observations")


def _view(weight):
    # Keep a read-only buffer as the owner so setflags cannot re-enable writes.
    buf = memoryview(weight.detach().numpy()).toreadonly()
    flat = np.frombuffer(buf, dtype=np.float32)
    for start in range(0, flat.size, 1 << 20):
        _need(np.isfinite(flat[start:start+(1 << 20)]).all(), "nonfinite unembedding")
    return flat.reshape(tuple(weight.shape))


def observe(model, prefixes, *, capture=False, charge=None):
    """Score exactly eight prefixes of length 1–64 on a dedicated CPU FP32 eval LM.

    Return logits [8,V] in supplied order. With capture=True also return
    inputs [8,D] before the penultimate MLP down projection, residuals [8,H]
    before final RMSNorm, gain [H], epsilon (float), and unembedding [V,H].
    All arrays are FP32. Only unembedding shares live model storage. Consume
    it before changing or releasing the model. It is a read-only view.

    An absolute or low-rank weight edit may already be installed. The model
    must remain unmodified for the duration of this call. charge, if present,
    receives (stage, rows, positions) immediately before each dispatch.
    """
    import torch

    _need(type(capture) is bool and (charge is None or callable(charge)),
          "expected a Boolean capture flag and an optional charge callback")
    sites = _sites(torch, model)
    base, head, down, norm, eps = sites
    original = residual_model._stamp(model)
    result = {}
    with torch.no_grad(), torch.autocast(device_type="cpu", enabled=False):
        batch = _batch(torch, prefixes, head.out_features)
        supplied = {k: v.clone() for k, v in batch.items()}
        last = (torch.arange(_ROWS, device="cpu"), batch["attention_mask"].sum(1) - 1)

        def record(module, args):
            is_down = module is down
            _need(len(args) == 1 and ((is_down and not result) or
                  (module is norm and set(result) == {"inputs"})), "repeated or out-of-order capture")
            width = down.in_features if is_down else head.in_features
            _check(torch, args[0], (_ROWS, _TIME, width))
            result["inputs" if is_down else "residuals"] = args[0][last].detach().numpy().copy()

        try:
            with ExitStack() as hooks:
                if capture:
                    hooks.callback(down.register_forward_pre_hook(record).remove)
                    hooks.callback(norm.register_forward_pre_hook(record).remove)
                if charge is not None:
                    charge("backbone", _ROWS, _ROWS * _TIME)
                output = base(**supplied, use_cache=False, return_dict=True,
                              output_attentions=False, output_hidden_states=False)
            _need(all(torch.equal(v, batch[k]) for k, v in supplied.items()), "model mutated its input")
            _need(not capture or set(result) == {"inputs", "residuals"}, "incomplete capture")
            h = output.last_hidden_state
            _check(torch, h, (_ROWS, _TIME, head.in_features))
            final = h[last].unsqueeze(1)
            if charge is not None:
                charge("lm_head", _ROWS, _ROWS)
            logits = head(final)
            _check(torch, logits, (_ROWS, 1, head.out_features))
            result["logits"] = logits[:, 0].detach().numpy().copy()
            if capture:
                _check(torch, norm.weight, (head.in_features,))
                result.update(gain=norm.weight.detach().numpy().copy(), epsilon=eps,
                              unembedding=_view(head.weight))
        finally:
            if residual_model._stamp(model) != original or _sites(torch, model) != sites:
                raise RuntimeError("model state changed during observation")
    return result
