"""Replay final-channel ablations on one captured CPU batch, without a transformer pass."""

from __future__ import annotations


def _indices(seq, width, label):
    if (type(seq) not in (list, tuple, range) or not 1 <= len(seq) <= width
            or any(type(i) is not int or not 0 <= i < width for i in seq)
            or len(set(seq)) != len(seq)):
        raise ValueError(f"expected distinct in-range {label} indices")
    return list(seq)


def _tensor(torch, x, shape, label, dtype):
    if (not torch.is_tensor(x) or x.device.type != "cpu" or x.dtype != dtype
            or x.layout != torch.strided or x.is_nested or tuple(x.shape) != shape
            or not torch.isfinite(x).all().item()):
        raise ValueError(f"{label} must be a finite CPU {dtype} tensor of shape {shape}")


def _weight(torch, head):
    if (type(head) is not torch.nn.Linear or head.training or head.bias is not None
            or head._forward_hooks or head._forward_pre_hooks or "forward" in vars(head)
            or getattr(head, "_compiled_call_impl", None) is not None):
        raise ValueError("expected an ordinary, unhooked, biasless Linear in eval mode")
    w = head.weight
    if (type(w) is not torch.nn.Parameter or w.device.type != "cpu" or w.dtype != torch.float32
            or w.layout != torch.strided or w.is_nested or not w.is_contiguous()
            or w.is_inference() or w.is_neg() or w.is_conj()
            or tuple(w.shape) != (head.out_features, head.in_features) or not w.numel()):
        raise ValueError("expected a contiguous, versioned CPU FP32 head weight")
    return w


class HeadReplay:
    """Cache aligned [B,1,D] head inputs and [B,1,V] unchanged logits.

    The caller binds all rows to the same unedited forward. Construction
    checks geometry and finiteness without projecting the states.
    """

    def __init__(self, head, states, baseline, *, row_ids):
        import torch

        if (type(row_ids) not in (tuple, list) or not row_ids
                or any(type(k) is not str or not k.strip() for k in row_ids)
                or len(set(row_ids)) != len(row_ids)):
            raise ValueError("expected unique, nonblank string row IDs")
        self._rows = tuple(row_ids)
        self._head = head
        self._weight = w = _weight(torch, head)
        self._version, self._pointer = w._version, w.data_ptr()
        self._vocab, self._width = w.shape
        with torch.no_grad():
            # Check the large vocabulary matrix once, using bounded temporary storage.
            for block in w.split(max(1, (1 << 20) // self._width)):
                if not torch.isfinite(block).all().item():
                    raise ValueError("nonfinite head weight")
            _tensor(torch, states, (len(self._rows), 1, self._width), "states", torch.float32)
            _tensor(torch, baseline, (len(self._rows), 1, self._vocab), "baseline", torch.float32)
            self._states = states.detach().clone()
            self._baseline = baseline.detach().clone()
        self._check(torch)
        self._counts = {f"{op}_{field}": 0 for op in ("zero", "offset")
                        for field in ("attempts", "started", "rows")}

    @property
    def row_ids(self):
        """The unchanged batch order of every returned tensor."""
        return self._rows

    @property
    def counts(self):
        """Snapshot of attempts, dispatched operations and successfully scored rows."""
        return self._counts.copy()

    def _check(self, torch):
        w = _weight(torch, self._head)
        if (w is not self._weight or w._version != self._version or w.data_ptr() != self._pointer
                or tuple(w.shape) != (self._vocab, self._width)):
            raise RuntimeError("head weight changed since capture")

    def zero(self, indices):
        """Run the original FP32 head exactly once on a fresh [B,1,D] clone."""
        import torch

        self._counts["zero_attempts"] += 1
        channels = _indices(indices, self._width, "channel")
        self._check(torch)
        with torch.no_grad(), torch.autocast(device_type="cpu", enabled=False):
            trial = self._states.clone()
            trial[..., channels] = 0.
            self._counts["zero_started"] += 1
            scores = self._head(trial)
            _tensor(torch, scores, tuple(self._baseline.shape), "scores", torch.float32)
        self._check(torch)
        self._counts["zero_rows"] += len(self._rows)
        return scores

    def offset(self, indices, token_ids):
        """Estimate [B,1,m] logits in FP64 for the requested tokens, in order."""
        import torch

        self._counts["offset_attempts"] += 1
        channels = _indices(indices, self._width, "channel")
        tokens = _indices(token_ids, self._vocab, "token")
        self._check(torch)
        with torch.no_grad(), torch.autocast(device_type="cpu", enabled=False):
            self._counts["offset_started"] += 1
            rows = torch.tensor(tokens, dtype=torch.long, device="cpu")[:, None]
            columns = torch.tensor(channels, dtype=torch.long, device="cpu")[None, :]
            selected = self._weight[rows, columns].double()
            scores = self._baseline[..., tokens].double() - self._states[..., channels].double() @ selected.T
            _tensor(torch, scores, (len(self._rows), 1, len(tokens)), "offset scores", torch.float64)
        self._check(torch)
        self._counts["offset_rows"] += len(self._rows)
        return scores
