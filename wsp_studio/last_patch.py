"""Temporary rank-one edits of the final Qwen2 MLP output weight.

The portable RankPatch format binds a named matrix, its exact bytes and
both factors. Verify the full checkpoint separately. Replay a final-layer
file with last_patch.branch(model, patch). RankPatch.branch is reserved for
the penultimate adapter. Use a dedicated eval model for the entire scope.
"""

from contextlib import contextmanager

from . import rank_patch as rank
from .rank_patch import RankPatch
from .record import canonical


def _site(model):
    """Validate the actual last block independently of any other edit site."""
    import torch
    from transformers.models.qwen2.modeling_qwen2 import (
        Qwen2DecoderLayer, Qwen2ForCausalLM, Qwen2MLP, Qwen2Model,
    )
    from . import residual_model, torch_edit

    rank._need(type(model) is Qwen2ForCausalLM and type(model.model) is Qwen2Model,
               "expected a built-in Qwen2 causal language model")
    cfg = model.config
    rank._need(model.model.config is cfg and cfg.model_type == "qwen2"
               and cfg._attn_implementation == "eager", "expected eager Qwen2 attention")
    residual_model._tables(torch, model)
    rank._need(not any("forward" in vars(m) for m in model.modules()), "patched forward method")
    rank._need(not any(p._backward_hooks or getattr(p, "_post_accumulate_grad_hooks", None)
                       for p in model.parameters()), "parameter hooks are active")
    n = cfg.num_hidden_layers
    layers = model.model.layers
    rank._need(type(n) is int and n >= 1 and type(layers) is torch.nn.ModuleList and len(layers) == n,
               "inconsistent decoder depth")
    block = layers[-1]
    rank._need(type(block) is Qwen2DecoderLayer and type(block.mlp) is Qwen2MLP
               and type(block.self_attn.layer_idx) is int and block.self_attn.layer_idx == n - 1,
               "unexpected final decoder block")
    layout = rank._layout(n - 1, [cfg.hidden_size, cfg.intermediate_size])
    owner, name, weight, dtype = torch_edit._locate(model, layout["site"])
    rank._need(type(owner) is torch.nn.Linear and owner is block.mlp.down_proj and name == "weight"
               and owner.bias is None and [owner.out_features, owner.in_features] == layout["shape"]
               and list(weight.shape) == layout["shape"] and dtype == "float32" and weight.is_leaf
               and weight.storage_offset() == 0 and weight.untyped_storage().nbytes() == weight.numel() * 4,
               "expected a dedicated contiguous FP32 final down projection")
    return layout, owner, weight


def _prepare(model, d, k, *, materialize):
    layout, owner, weight = _site(model)
    d = rank._vector(d, layout["shape"][0])
    k = rank._vector(k, layout["shape"][1])
    source = weight.detach().numpy()
    if materialize:
        source = source.copy()
    parent = rank._sha(source)
    candidate, result, metrics = rank._measure(source, d, k, materialize=materialize)
    header = rank._metadata(layout, parent, result, d, k, metrics)
    patch = RankPatch(canonical(header), d.tobytes() + k.tobytes())
    return patch, owner, weight, source, candidate


def spec(model, d, k):
    """Describe W + d kᵀ for flat NumPy FP32 factors [hidden] and [intermediate]."""
    return _prepare(model, d, k, materialize=False)[0].receipt


@contextmanager
def installed(model, d, k, *, expected=None):
    """Temporarily update the registered final weight and yield a saveable RankPatch.

    Supply the specification or its patch_sha256 to pin the operation. The
    weight keeps its identity and storage. Its version advances on each copy.
    """
    import torch
    from . import residual_model, swap_lab

    with swap_lab._dedicated(model), torch.no_grad():
        patch, owner, weight, before, candidate = _prepare(model, d, k, materialize=True)
        rank._expected(patch, expected)
        receipt = patch.receipt
        owned = weight.detach()
        rank._need(rank._sha(owned.numpy()) == receipt["parent"], "parent changed during preparation")
        active = None
        try:
            owned.copy_(torch.from_numpy(candidate))
            del candidate
            rank._need(rank._sha(owned.numpy()) == receipt["result"], "final-layer write failed")
            active = residual_model._stamp(model)
            yield patch
        finally:
            clean = False
            try:
                _, live_owner, live = _site(model)
                clean = (live_owner is owner and live is weight and live.data_ptr() == owned.data_ptr()
                         and active == residual_model._stamp(model)
                         and rank._sha(owned.numpy()) == receipt["result"])
            finally:
                # FP32 subtraction need not recover the parent. Restore the
                # original storage even when the body replaced its registration.
                owned.copy_(torch.from_numpy(before))
                if rank._sha(owned.numpy()) != receipt["parent"]:
                    raise RuntimeError("final projection restoration failed")
                if active is not None and not clean:
                    raise RuntimeError("model changed during final-layer branch, discard the trial")


@contextmanager
def branch(model, patch):
    """Replay a loaded final-layer patch only after recomputing its complete receipt."""
    rank._need(type(patch) is RankPatch, "expected a RankPatch")
    receipt = patch.receipt
    n = getattr(getattr(model, "config", None), "num_hidden_layers", None)
    rank._need(type(n) is int and receipt["layer"] == n - 1, "patch does not address the final layer")
    d, k = patch._factors(receipt["shape"][0])
    with installed(model, d, k, expected=receipt):
        yield patch
