"""Local eager attention-head diagnostics for a dedicated CPU FP32 causal LM.

An observed projection input is the concatenation of query-head outputs,
including when several query heads use the same keys and values. The signed
score differentiates a multiplicative gain at one. It is a local derivative,
not a measured deletion effect.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager

from . import residual_model


_TIME = 64
_PATHS = {"gpt_neox": "gpt_neox.layers.{}.attention.dense",
          "qwen2": "model.layers.{}.self_attn.o_proj"}


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def projection_path(architecture, layer):
    """Registered output projection module path for a zero-based layer."""
    _need(type(architecture) is str and architecture in _PATHS
          and type(layer) is int and layer >= 0, "invalid architecture or layer")
    return _PATHS[architecture].format(layer)


def _resolve(torch, model):
    _, head = residual_model._tables(torch, model)[:2]
    c = model.config
    _need(c._attn_implementation == "eager" and c.max_position_embeddings >= _TIME,
          "use eager attention and a context of at least 64 positions")
    neox = c.model_type == "gpt_neox"
    backbone = model.gpt_neox if neox else model.model
    heads, width, layers = c.num_attention_heads, c.hidden_size, c.num_hidden_layers
    _need(all(type(i) is int and i > 0 for i in (heads, width, layers))
          and len(backbone.layers) == layers and width == head.in_features
          and (not neox or width % heads == 0), "bad decoder geometry")
    dim = width // heads if neox else getattr(c, "head_dim", width // heads)
    kv = heads if neox else c.num_key_value_heads
    _need(type(dim) is int and dim > 0 and type(kv) is int and kv > 0 and heads % kv == 0,
          "bad query-head or KV-head grouping")

    sites = []
    for layer in range(layers):
        path = projection_path(c.model_type, layer)
        attention = model.get_submodule(path.rsplit(".", 1)[0])
        proj = model.get_submodule(path)
        if neox:
            _need(attention.head_size == dim and attention.query_key_value.out_features == 3 * heads * dim,
                  "inconsistent fused QKV projection")
        else:
            _need(attention.head_dim == dim and attention.num_key_value_groups == heads // kv
                  and attention.q_proj.out_features == heads * dim
                  and attention.k_proj.out_features == attention.v_proj.out_features == kv * dim,
                  "inconsistent grouped-query projections")
        _need(type(proj) is torch.nn.Linear and "forward" not in vars(proj)
              and proj._parameters.get("weight") is proj.weight
              and proj.in_features == heads * dim and proj.out_features == width
              and tuple(proj.weight.shape) == (width, heads * dim) and proj.weight.is_contiguous(),
              "expected an ordinary output projection over query heads")
        sites.append((attention, proj))
    _need(len({p.weight.untyped_storage().data_ptr() for _, p in sites}) == layers,
          "shared layer outputs are unsupported")
    info = dict(architecture=c.model_type, layers=layers, query_heads=heads, head_dim=dim,
                vocab=head.out_features)
    return info, backbone, head, sites


def layout(model):
    """Validate an unhooked eval model and describe the query-head layout."""
    import torch

    return _resolve(torch, model)[0]


def _batch(torch, rows, vocab):
    _need(type(rows) is list and 1 <= len(rows) <= 4, "expected one to four rows")
    ids = torch.zeros((len(rows), _TIME), dtype=torch.long, device="cpu")
    mask = torch.zeros_like(ids)
    targets, sources = [], []
    for r, row in enumerate(rows):
        _need(type(row) is dict and set(row) == {"tokens", "target", "source"}, "wrong row fields")
        tokens, target, source = row["tokens"], row["target"], row["source"]
        _need(type(tokens) is list and 1 <= len(tokens) <= _TIME
              and all(type(i) is int and 0 <= i < vocab for i in (*tokens, target)),
              "expected 1–64 vocabulary IDs and one target ID")
        _need(source is None or type(source) is int and 0 <= source < len(tokens) - 1,
              "source must precede the final query")
        ids[r, :len(tokens)] = torch.tensor(tokens, dtype=torch.long, device="cpu")
        mask[r, :len(tokens)] = 1
        targets.append(target)
        sources.append(source)
    inputs = dict(input_ids=ids, attention_mask=mask,
                  position_ids=mask * torch.arange(_TIME, dtype=torch.long, device="cpu"))
    return inputs, torch.tensor(targets, dtype=torch.long, device="cpu"), sources


def _tensor(torch, x, shape):
    _need(torch.is_tensor(x) and x.device.type == "cpu" and x.dtype == torch.float32
          and x.layout == torch.strided and not x.is_nested and tuple(x.shape) == shape
          and torch.isfinite(x).all().item(), "expected finite aligned CPU FP32 tensors")


@contextmanager
def _frozen(model):
    flags = [(p, p.requires_grad) for p in model.parameters()]
    stamp = residual_model._stamp(model)
    try:
        for p, flag in flags:
            if flag:
                p.requires_grad_(False)
        yield
    finally:
        for p, flag in flags:
            if p.requires_grad != flag:
                p.requires_grad_(flag)
        if residual_model._stamp(model) != stamp:
            raise RuntimeError("model state changed during the probe")


def _observe(torch, stack, sites, info, mask, sources):
    """Keep a connected graph across all projection inputs. Never detach later layers."""
    n, heads, dim = len(sources), info["query_heads"], info["head_dim"]
    activations, attention = [], []
    batch = torch.arange(n, device="cpu")
    last = mask.sum(dim=1) - 1
    keys = torch.tensor([0 if i is None else i for i in sources], dtype=torch.long, device="cpu")

    def capture(module, args):
        i = len(activations)
        _need(i < len(sites) and sites[i][1] is module and len(args) == 1,
              "unexpected projection order or repeat")
        x = args[0]
        _tensor(torch, x, (n, _TIME, heads * dim))
        if i == 0:
            # With all parameters frozen this is the first required gradient
            # boundary. Downstream attention paths must stay connected to it.
            x.requires_grad_(True)
        _need(x.requires_grad, "disconnected projection input")
        activations.append(x)

    def observe(module, args, output):
        i = len(attention)
        _need(i < len(sites) and sites[i][0] is module and len(activations) == i + 1
              and type(output) is tuple and len(output) >= 2, "unexpected attention output")
        weights = output[1]
        _tensor(torch, weights, (n, heads, _TIME, _TIME))
        final = weights.detach()[batch, :, last, :]
        _need((final >= 0).all().item() and (final <= 1).all().item()
              and torch.allclose(final.sum(-1), torch.ones_like(final[..., 0]), atol=1e-5, rtol=0)
              and not final.masked_select(~mask[:, None, :].bool()).count_nonzero().item(),
              "invalid final attention probabilities or padding")
        attention.append(final[batch, :, keys])

    for attn, proj in sites:
        stack.callback(proj.register_forward_pre_hook(capture).remove)
        # Both eager attention implementations already return weights. Avoid
        # framework-level output recorders that replace forward methods.
        stack.callback(attn.register_forward_hook(observe).remove)
    return activations, attention


def _diagnostics(torch, result, info, sites, mask, sources, acts, attention, grads):
    heads, dim = info["query_heads"], info["head_dim"]
    signed, norms, columns = [], [], []
    active = mask[:, :, None, None].bool()
    for (_, proj), x, dx in zip(sites, acts, grads, strict=True):
        _tensor(torch, dx, x.shape)
        shape = (len(sources), _TIME, heads, dim)
        values = x.detach().reshape(shape).double().masked_fill_(~active, 0.)
        signed.append((dx.reshape(shape).double() * values).sum(dim=(1, 3)))
        norms.append(torch.linalg.vector_norm(values, dim=(1, 3)))
        w = proj.weight.detach().view(proj.out_features, heads, dim)
        norm = torch.linalg.vector_norm(w, dim=(0, 2), dtype=torch.float64)
        _need(torch.isfinite(norm).all().item(), "nonfinite projection norm")
        columns.append(norm.tolist())
    result["weight_norm"] = columns
    for i, row in enumerate(result["rows"]):
        row.update(grad_activation=[x[i].tolist() for x in signed],
                   activation_norm=[x[i].tolist() for x in norms],
                   source_attention=None if sources[i] is None else [x[i].tolist() for x in attention])


def probe(model, rows, *, gradients=False, charge=None):
    """Measure one fixed-width batch. No generation, retry or second projection.

    Each row has tokens, target and optional-position source (None when absent).
    Scores are natural log probabilities over the whole vocabulary and top1 IDs.
    With gradients, per-row [layer][query head] matrices cover signed gain
    derivatives and L2 activation norms over all active positions. The final
    query's attention to source is a matrix or None. A single weight_norm
    matrix contains Frobenius norms of matching output projection columns.

    charge(stage, rows, positions) runs before each attempted backbone,
    lm_head and optional reverse pass. Use an isolated, trusted model.
    """
    import torch

    _need(type(gradients) is bool and (charge is None or callable(charge)),
          "expected a Boolean gradient flag and optional charge callback")
    info, backbone, head, sites = _resolve(torch, model)
    n = len(rows) if type(rows) is list else 0

    def debit(stage, positions):
        if charge is not None:
            charge(stage, n, positions)

    with torch.inference_mode(False), torch.set_grad_enabled(gradients), \
            torch.autocast(device_type="cpu", enabled=False), _frozen(model), ExitStack() as stack:
        batch, targets, sources = _batch(torch, rows, info["vocab"])
        mask = batch["attention_mask"]
        if gradients:
            acts, attention = _observe(torch, stack, sites, info, mask, sources)
        supplied = {k: v.clone() for k, v in batch.items()}
        debit("backbone", n * _TIME)
        output = backbone(**supplied, use_cache=False, return_dict=True,
                          output_attentions=False, output_hidden_states=False)
        _need(all(torch.equal(v, batch[k]) for k, v in supplied.items()), "backbone mutated its input")
        if gradients:
            _need(len(acts) == len(attention) == info["layers"], "incomplete layer coverage")
        h = output.last_hidden_state
        _tensor(torch, h, (n, _TIME, head.in_features))
        index = torch.arange(n, device="cpu")
        final = h[index, mask.sum(dim=1) - 1].unsqueeze(1)
        debit("lm_head", n)
        logits = head(final)
        _tensor(torch, logits, (n, 1, info["vocab"]))
        scores = logits[:, 0]
        logp = scores.double().log_softmax(-1)[index, targets]
        result = dict(rows=[dict(logp=p, top1=i) for p, i in zip(
            logp.detach().tolist(), scores.detach().argmax(-1).tolist(), strict=True)])
        if gradients:
            loss = logp.sum()
            debit("reverse", n * _TIME)
            grads = torch.autograd.grad(loss, acts, create_graph=False, retain_graph=False)
            _diagnostics(torch, result, info, sites, mask, sources, acts, attention, grads)
        return result
