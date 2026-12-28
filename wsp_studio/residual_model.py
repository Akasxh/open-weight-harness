"""Bounded, output-only edits and exact last-position observations on a dedicated LM."""

from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
from itertools import chain

import numpy as np

from . import swap_lab, vocabulary
from .record import canonical


_MAX_ROWS = 128
_MAX_TIME = 64


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _tables(torch, model):
    c = getattr(model, "config", None)
    _need(getattr(c, "model_type", None) in ("gpt_neox", "qwen2")
          and type(getattr(c, "max_position_embeddings", None)) is int
          and c.max_position_embeddings > 0, "expected a GPT-NeoX or Qwen2 causal LM")
    tables = vocabulary._owners(torch, model)
    head = tables[1]
    _need(head.out_features <= swap_lab._MAX_VOCAB and head.weight.numel() <= swap_lab._MAX_TABLE
          and getattr(c, "vocab_size", head.out_features) == head.out_features
          and getattr(c, "hidden_size", head.in_features) == head.in_features,
          "unsupported or inconsistent vocabulary geometry")
    total = 0
    for p in model.parameters():
        total += p.numel()
        _need(p.dtype == torch.float32 and not p.is_inference()
              and total <= swap_lab._MAX_PARAMS, "expected versioned CPU FP32 parameters")
    for b in model.buffers():
        _need(not b.is_inference() and not b.is_complex()
              and (not b.is_floating_point() or b.dtype == torch.float32),
              "expected versioned CPU buffers with FP32 floating values")
    return tables


def _state(model):
    return chain(model.named_parameters(), model.named_buffers())


def _stamp(model):
    return tuple((name, id(t), t.data_ptr(), t._version) for name, t in _state(model))


def identity(model):
    """Hash the ordered named parameters then buffers, including nonpersistent buffers."""
    import torch

    emb, head, src, dst, tied = _tables(torch, model)
    digest = sha256()
    for name, t in _state(model):
        flat = t.detach().contiguous().view(-1)
        if flat.is_floating_point():
            for block in flat.split(1 << 20):
                _need(torch.isfinite(block).all().item(), "nonfinite model state")
        digest.update(f"{name} {t.dtype} {tuple(t.shape)}\n".encode())
        digest.update(memoryview(flat.view(torch.uint8).numpy()))
    return dict(state_sha256=digest.hexdigest(), tied=tied, same_parameter=emb.weight is head.weight,
                model_type=model.config.model_type, vocab_size=head.out_features,
                hidden_size=head.in_features, input_name=src, output_name=dst)


def inputs(tokenizer, labels, prompts, vocab_size):
    """Encode without special tokens. Each literal append must add exactly its label ID."""
    _need(type(vocab_size) is int and 2 <= vocab_size <= swap_lab._MAX_VOCAB,
          "invalid vocabulary size")
    _need(type(labels) in (list, tuple) and 2 <= len(labels) <= 8
          and all(type(s) is str and s for s in labels) and len(set(labels)) == len(labels),
          "expected 2–8 distinct label strings")
    _need(type(prompts) in (list, tuple) and 1 <= len(prompts) <= _MAX_ROWS
          and all(type(s) is str and s.strip() for s in prompts), "expected 1–128 nonempty prompts")
    special = set(tokenizer.all_special_ids)
    reserved = set(getattr(tokenizer, "all_special_tokens", ()))
    for name in ("bos", "eos", "pad"):
        special.add(getattr(tokenizer, name + "_token_id", None))
        reserved.add(getattr(tokenizer, name + "_token", None))

    def encode(text):
        _need(not any(s and s in text for s in reserved), "special token literal in text")
        seq = tokenizer.encode(text, add_special_tokens=False)
        _need(type(seq) is list and seq
              and all(type(i) is int and 0 <= i < vocab_size and i not in special for i in seq),
              "expected nonspecial token IDs within the model vocabulary")
        return seq.copy()

    classes = []
    for label in labels:
        ids = encode(label)
        _need(len(ids) == 1 and ids[0] not in classes
              and tokenizer.decode(ids, clean_up_tokenization_spaces=False) == label,
              "labels must round-trip as distinct single tokens, including any leading space")
        classes.append(ids[0])
    encoded = []
    for prompt in prompts:
        row = encode(prompt)
        _need(len(row) <= _MAX_TIME, "prompt exceeds 64 tokens")
        for label, i in zip(labels, classes):
            _need(encode(prompt + label) == row + [i], "label changes tokenization at a prompt boundary")
        encoded.append(row)
    return classes, encoded


def _classes(class_ids, head):
    _need(type(class_ids) in (list, tuple) and 2 <= len(class_ids) <= 8
          and all(type(i) is int and 0 <= i < head.out_features for i in class_ids)
          and len(set(class_ids)) == len(class_ids), "expected 2–8 distinct vocabulary rows")
    return list(class_ids)


def parent_rows(model, class_ids):
    """Copy complete output rows in supplied class order to an independent FP32 array."""
    import torch

    head = _tables(torch, model)[1]
    rows = _classes(class_ids, head)
    data = head.weight.detach()[rows].numpy()
    _need(np.isfinite(data).all(), "nonfinite output row")
    return data.copy()


def _copy_head(torch, head, rows, columns, values):
    _need(type(columns) is np.ndarray and columns.dtype == np.int64 and columns.ndim == 1
          and 1 <= columns.size <= head.in_features and columns.min() >= 0
          and columns.max() < head.in_features and np.unique(columns).size == columns.size,
          "expected a vector of distinct in-range int64 columns")
    _need(type(values) is np.ndarray and values.dtype == np.float32
          and values.shape == (len(rows), columns.size) and np.isfinite(values).all(),
          "expected a finite FP32 matrix aligned to classes and columns")
    ri = torch.tensor(rows, device="cpu", dtype=torch.long)[:, None]
    ci = torch.from_numpy(columns.copy())[None, :]
    replacement = torch.from_numpy(values.copy())
    work = torch.nn.Parameter(head.weight.detach().clone(), requires_grad=False)
    work[ri, ci] = replacement
    _need(torch.equal(work[ri, ci].view(torch.int32), replacement.view(torch.int32)),
          "absolute output edit did not install exactly")
    return work


@contextmanager
def installed(model, class_ids, columns, values, *, parent):
    """Temporarily replace selected output cells with absolute values on a detached copy.

    The mutable JSON proof receives restored_sha256 after the context exits.
    This model must be dedicated to the caller until restoration completes.
    """
    import torch

    with swap_lab._dedicated(model), torch.no_grad():
        before = identity(model)
        _need(type(parent) is dict and canonical(parent) == canonical(before), "stale model identity")
        emb, head = _tables(torch, model)[:2]
        x, y = emb.weight, head.weight
        original = _stamp(model)
        rows = _classes(class_ids, head)
        with torch.inference_mode(False), torch.no_grad():
            work = _copy_head(torch, head, rows, columns, values)
        saved = work._version, work.data_ptr(), vocabulary._hash(torch, work)
        proof = dict(parent_sha256=before["state_sha256"], tied=before["tied"], cells=values.size)
        try:
            head._parameters["weight"] = work
            branch = identity(model)
            _need(emb.weight is x and head.weight is work and not branch["tied"],
                  "output-only installation failed")
            proof.update(branch_sha256=branch["state_sha256"], branch_tied=branch["tied"])
            yield proof
        finally:
            live_x, live_y = emb._parameters.get("weight"), head._parameters.get("weight")
            head._parameters["weight"] = y
            if live_x is not x:
                emb._parameters["weight"] = x
            restored = identity(model)
            proof["restored_sha256"] = restored["state_sha256"]
            if (restored != before or _stamp(model) != original or model.get_input_embeddings() is not emb
                    or model.get_output_embeddings() is not head):
                raise RuntimeError("original model changed during the output branch")
            if (live_x is not x or live_y is not work
                    or saved != (work._version, work.data_ptr(), vocabulary._hash(torch, work))):
                raise RuntimeError("temporary head changed unexpectedly, original restored")


def _tensor(torch, x, shape):
    _need(torch.is_tensor(x) and x.device.type == "cpu" and x.dtype == torch.float32
          and x.layout == torch.strided and not x.is_nested and tuple(x.shape) == shape
          and torch.isfinite(x).all().item(), "expected aligned finite CPU FP32 head tensors")


def _batch(torch, model, head, batch, hidden, logits):
    calls = 0
    copied = False

    def capture(module, args, result):
        nonlocal calls, copied
        calls += 1
        _need(calls == 1 and module is head and len(args) == 1, "unexpected output-head invocation")
        _tensor(torch, args[0], (len(hidden), 1, head.in_features))
        _tensor(torch, result, (len(hidden), 1, head.out_features))
        hidden[:] = args[0][:, 0].detach().numpy()
        logits[:] = result[:, 0].detach().numpy()
        copied = True

    supplied = {key: value.clone() for key, value in batch.items()}
    hook = head.register_forward_hook(capture)
    try:
        result = model(**supplied, use_cache=False, logits_to_keep=1, return_dict=True,
                       output_attentions=False, output_hidden_states=False)
    finally:
        hook.remove()
    _need(calls == 1 and copied, "expected one output-head invocation")
    _need(all(torch.equal(batch[key], value) for key, value in supplied.items()),
          "model changed a supplied input")
    scores = getattr(result, "logits", None)
    _tensor(torch, scores, (len(logits), 1, head.out_features))
    _need(np.array_equal(scores[:, 0].detach().numpy().view(np.int32), logits.view(np.int32)),
          "returned logits differ from the observed head output")


def forward(model, encoded, *, batch_size=16):
    """One observed model call per batch. Return [N,D] and [N,V] FP32 copies."""
    import torch

    head = _tables(torch, model)[1]
    _need(type(batch_size) is int and 1 <= batch_size <= _MAX_ROWS, "invalid batch size")
    limit = min(_MAX_TIME, model.config.max_position_embeddings)
    _need(type(encoded) in (list, tuple) and 1 <= len(encoded) <= _MAX_ROWS
          and all(type(row) in (list, tuple) and 1 <= len(row) <= limit
                  and all(type(i) is int and 0 <= i < head.out_features for i in row)
                  for row in encoded), "expected bounded nonempty vocabulary ID rows")
    n, time = len(encoded), max(map(len, encoded))
    hidden = np.empty((n, head.in_features), dtype=np.float32)
    logits = np.empty((n, head.out_features), dtype=np.float32)
    original = _stamp(model)
    with torch.no_grad(), torch.autocast(device_type="cpu", enabled=False):
        ids = torch.zeros((n, time), dtype=torch.long, device="cpu")
        mask = torch.zeros_like(ids)
        for i, row in enumerate(encoded):
            ids[i, -len(row):] = torch.tensor(row, device="cpu", dtype=torch.long)
            mask[i, -len(row):] = 1
        positions = (mask.cumsum(dim=1) - 1).clamp_min(0)
        for start in range(0, n, batch_size):
            part = slice(start, start + batch_size)
            batch = dict(input_ids=ids[part], attention_mask=mask[part], position_ids=positions[part])
            _batch(torch, model, head, batch, hidden[part], logits[part])
            _need(_stamp(model) == original and _tables(torch, model)[1] is head,
                  "model changed during inference")
    return hidden, logits
