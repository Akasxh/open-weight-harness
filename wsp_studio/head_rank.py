"""Rank query heads on paired first-use and repeat prompts. No development scores."""

from __future__ import annotations

import math

import numpy as np

from . import head_probe


POLICIES = ("gradient", "attention", "activation", "weight", "fixed", "product")
_MAX_PAIRS = 128


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def validate(pairs):
    """Check 1–128 pairs without a model. All prefixes must be distinct.

    A first prompt has at least eight tokens. Its next token occurs exactly
    once in the repeat prompt, at the declared zero-based source. The final
    two context IDs agree between prompts. Both predict that same token.
    """
    _need(type(pairs) is list and 1 <= len(pairs) <= _MAX_PAIRS, "expected 1–128 prompt pairs")
    seen = set()
    for pair in pairs:
        _need(type(pair) is tuple and len(pair) == 2, "expected (first, repeat) tuples")
        for row in pair:
            _need(type(row) is dict and set(row) == {"tokens", "target", "source"}, "wrong row fields")
            tokens = row["tokens"]
            _need(type(tokens) is list and 8 <= len(tokens) <= 64
                  and all(type(i) is int and i >= 0 for i in (*tokens, row["target"])),
                  "expected 8–64 nonnegative integer IDs and one target ID")
            key = tuple(tokens)
            _need(key not in seen, "reused prompt prefix")
            seen.add(key)
        first, repeat = pair
        a, b = first["tokens"], repeat["tokens"]
        source, target = repeat["source"], repeat["target"]
        _need(first["source"] is None and type(source) is int and source == len(a) < len(b) - 1
              and first["target"] == target and a == b[:source] and b[source] == target
              and b.count(target) == 1 and a[-2:] == b[-2:], "misaligned first and repeat prompts")


def _numeric(value, shape=None):
    a = np.asarray(value)
    _need(a.dtype.kind in "iuf" and (shape is None or a.shape == shape),
          "expected aligned real-valued head measurements")
    a = a.astype(np.float64, copy=False)
    _need(np.isfinite(a).all(), "nonfinite head measurement")
    return a


def rank(repeat_grad, first_grad, attention, activation, weight):
    """Return six nominees and five score maps from aligned calibration arrays.

    The first four arrays have shape [pairs, layers, query heads]. The last
    is [layers, query heads]. Gradients are signed gain derivatives. Attention
    and activation are repeat-only source probabilities and per-head RMS.
    Ties choose the earliest layer then the smallest query-head index.
    """
    w = _numeric(weight)
    r = _numeric(repeat_grad)
    _need(w.ndim == 2 and min(w.shape) > 0 and r.ndim == 3 and 1 <= len(r) <= _MAX_PAIRS
          and r.shape[1:] == w.shape, "expected aligned nonempty pair, layer and head axes")
    f, att, rms = (_numeric(x, r.shape) for x in (first_grad, attention, activation))
    _need(((0 <= att) & (att <= 1)).all() and (rms >= 0).all() and (w >= 0).all(),
          "invalid probability or norm")
    with np.errstate(over="raise", invalid="raise"):
        first_abs = np.abs(f).mean(axis=0)
        repeat = r.mean(axis=0)
        selective = (r - np.abs(f)).mean(axis=0)
        scores = dict(gradient=selective, attention=att.mean(axis=0),
                      activation=rms.mean(axis=0), weight=w, product=(att * rms).mean(axis=0) * w)

    picks = {}
    for method in POLICIES:
        values = scores.get(method)
        index = 0 if values is None else int(values.argmax())
        layer, head = divmod(index, w.shape[1])
        score = None if values is None else float(values[layer, head])
        ties = 1 if values is None else int(np.count_nonzero(values == score))
        diagnostics = dict(first_abs=float(first_abs[layer, head]), repeat=float(repeat[layer, head]),
                           selective=float(selective[layer, head]))
        picks[method] = dict(layer=layer, head=head, score=score, ties=ties, calibration=diagnostics)
    return picks, {method: values.tolist() for method, values in scores.items()}


def collect(model, pairs, *, charge=None):
    """Probe each pair once, interleaving first and repeat rows in batches of four.

    The returned inputs are FP64 arrays suitable for rank(*inputs). The other
    fields are plain JSON data. A failed probe is never retried.
    """
    validate(pairs)
    _need(charge is None or callable(charge), "expected a charge callback")
    info = head_probe.layout(model)
    vocab, dim = info["vocab"], info["head_dim"]
    shape = (info["layers"], info["query_heads"])
    rows = [dict(row, tokens=row["tokens"].copy()) for pair in pairs for row in pair]
    _need(all(max(*row["tokens"], row["target"]) < vocab for row in rows),
          "token outside model vocabulary")
    repeat, first, attention, rms = [np.empty((len(pairs), *shape), dtype=np.float64) for _ in range(4)]
    weight, summaries = None, []
    for start in range(0, len(rows), 4):
        batch = rows[start:start+4]
        response = head_probe.probe(model, batch, gradients=True, charge=charge)
        current = _numeric(response["weight_norm"], shape)
        if weight is None:
            _need((current >= 0).all(), "negative output norm")
            weight = current.copy()
        _need(np.array_equal(current, weight), "output norms changed between batches")
        results = response["rows"]
        _need(type(results) is list and len(results) == len(batch), "probe row count mismatch")
        for offset, item in enumerate(results):
            i, is_repeat = divmod(start + offset, 2)
            p, top = item["logp"], item["top1"]
            _need(type(p) in (float, int) and math.isfinite(p) and p <= 0
                  and type(top) is int and 0 <= top < vocab, "invalid probe scores")
            summaries.append(dict(logp=p, top1=top))
            gain = _numeric(item["grad_activation"], shape)
            norms = _numeric(item["activation_norm"], shape)
            _need((norms >= 0).all(), "negative activation norm")
            if is_repeat:
                repeat[i] = gain
                attention[i] = _numeric(item["source_attention"], shape)
                _need(((0 <= attention[i]) & (attention[i] <= 1)).all(), "invalid source attention")
                rms[i] = norms / math.sqrt(len(batch[offset]["tokens"]) * dim)
            else:
                _need(item["source_attention"] is None, "unexpected first-use source")
                first[i] = gain
    inputs = [repeat, first, attention, rms, weight]
    nominees, maps = rank(*inputs)
    return dict(inputs=inputs, nominees=nominees, maps=maps, rows=summaries)
