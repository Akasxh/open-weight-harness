"""Observe a final Qwen2 write site. Do not confuse it with the penultimate probe."""
from contextlib import ExitStack

import numpy as np

from . import down_probe, last_patch, residual_model
from .down_probe import _batch, _check, _need


def observe(model, prefixes, *, capture=False, charge=None):
    """See down_probe.observe for shapes. Here 'inputs' comes from layers[-1]."""
    if capture is False:
        return down_probe.observe(model, prefixes, capture=False, charge=charge)
    import torch
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm

    _need(capture is True and (charge is None or callable(charge)), "bad capture request")
    base, head, _, norm, eps = down_probe._sites(torch, model)
    _need(type(norm) is Qwen2RMSNorm, "expected a stock Qwen2 normalization")
    layout, down, weight = last_patch._site(model)
    original = residual_model._stamp(model)
    result = {}
    with torch.no_grad(), torch.autocast(device_type="cpu", enabled=False):
        batch = _batch(torch, prefixes, head.out_features)
        supplied = {k: v.clone() for k, v in batch.items()}
        last = (torch.arange(8, device="cpu"), batch["attention_mask"].sum(1)-1)

        def record(module, args):
            before = module is down
            _need(len(args) == 1 and ((before and not result) or
                  (module is norm and set(result) == {"inputs"})), "repeated or out-of-order capture")
            _check(torch, args[0], (8, 64, down.in_features if before else head.in_features))
            result["inputs" if before else "residuals"] = args[0][last].detach().numpy().copy()

        try:
            with ExitStack() as hooks:
                for module in (down, norm):
                    hooks.callback(module.register_forward_pre_hook(record).remove)
                if charge:
                    charge("backbone", 8, 512)
                output = base(**supplied, use_cache=False, return_dict=True,
                              output_attentions=False, output_hidden_states=False)
            _need(all(torch.equal(v, batch[k]) for k, v in supplied.items()), "mutated inputs")
            _need(set(result) == {"inputs", "residuals"}, "missing final-layer capture")
            h = output.last_hidden_state
            _check(torch, h, (8, 64, head.in_features))
            if charge:
                charge("lm_head", 8, 8)
            logits = head(h[last].unsqueeze(1))
            _check(torch, logits, (8, 1, head.out_features))
            _check(torch, norm.weight, (head.in_features,))
            result.update(logits=logits[:, 0].detach().numpy().copy(),
                          gain=norm.weight.detach().numpy().copy(), epsilon=eps,
                          unembedding=down_probe._view(head.weight))
        finally:
            after, owner, parameter = last_patch._site(model)
            if (layout != after or owner is not down or parameter is not weight
                    or residual_model._stamp(model) != original):
                raise RuntimeError("model state changed during final-layer observation")
    return result


def predict(observed, d, k, projection):
    """Reapply the final RMS divisor to estimate margins, using a fixed ray.

    The baseline logits and factors have already been rounded. Matmul
    reduction order and the stored FP32 weight can still change a winner.
    """
    h = observed["residuals"].astype(np.float64)
    x = observed["inputs"].astype(np.float64)
    z = observed["logits"]
    _need(d.shape == (h.shape[1],) and k.shape == (x.shape[1],)
          and projection.shape == (z.shape[1],), "invalid factor shapes")
    a = x @ k
    scale = lambda v: np.sqrt(np.mean(v*v, axis=1) + observed["epsilon"])
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        y = (z * scale(h)[:, None] + a[:, None] * projection) / scale(h + a[:, None] * d)[:, None]
    _need(np.isfinite(y).all() and np.max(np.abs(y)) < np.finfo(np.float32).max, "bad projection")
    return y.astype(np.float32), a.tolist()
