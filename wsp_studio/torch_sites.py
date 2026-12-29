"""Opt-in, single-forward activation taps for eager PyTorch modules.

PyTorch is imported only when trace() is called. Captures and model outputs
stay local. Open Weight Harness receives counts, public site names and an edit magnitude map.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import KW_ONLY, dataclass
from functools import partial
from types import MappingProxyType


@dataclass(frozen=True)
class Site:
    """One named module's first input or first output tensor."""
    path: str
    side: str = "output"


@dataclass(frozen=True, repr=False)
class Trace:
    """Local output and pre-substitution snapshots. Treat tensor contents as read-only."""
    output: object
    states: Mapping
    metrics: Mapping
    peak: object | None
    _sites: Mapping
    _rows: tuple
    _tokens: object
    _valid: object


@dataclass(frozen=True, repr=False)
class Edit:
    """At one site, replace selected entries from a trace or set them to zero."""
    site: str
    _: KW_ONLY
    donor: Trace | None = None
    ablate: bool = False
    positions: object = None
    features: object = None
    allow_token_changes: bool = False


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _indices(ids):
    _need(isinstance(ids, (list, tuple, range)) and len(ids)
          and all(type(i) is int and i >= 0 for i in ids) and len(set(ids)) == len(ids),
          "expected distinct nonnegative integer indices")
    return tuple(ids)


def _batch(torch, inputs, row_ids):
    _need(isinstance(inputs, Mapping) and inputs, "expected a nonempty input mapping")
    _need(isinstance(row_ids, (tuple, list)) and row_ids
          and all(type(k) is str and k.strip() for k in row_ids)
          and len(set(row_ids)) == len(row_ids), "expected unique string IDs per batch row")
    if "input_ids" in inputs:
        _need(set(inputs) <= {"input_ids", "attention_mask", "use_cache"}
              and inputs.get("use_cache", False) is False, "expected an uncached input_ids batch")
        x = inputs["input_ids"]
        _need(torch.is_tensor(x) and x.dtype in (torch.int32, torch.int64) and x.ndim == 2
              and x.numel(), "expected nonempty integer [batch, time] input_ids")
        _need(len(row_ids) == len(x), "expected one unique string ID per batch row")
        mask = inputs.get("attention_mask")
        if mask is None:
            valid = torch.ones(x.shape, dtype=torch.bool, device="cpu")
        else:
            _need(torch.is_tensor(mask) and mask.shape == x.shape and not mask.is_complex()
                  and ((mask == 0) | (mask == 1)).all().item(), "expected binary [batch, time] mask")
            valid = mask.detach().to("cpu", dtype=torch.bool, copy=True)
            _need(valid.any(1).all().item(), "each row needs a valid token")
        return x.detach().to("cpu", copy=True), valid, tuple(row_ids)
    # Generic mode: any tensor batch (e.g. tabular MLP inputs). No token/mask semantics.
    t = next((v for v in inputs.values() if torch.is_tensor(v) and v.ndim >= 1), None)
    _need(t is not None and t.numel(), "expected at least one nonempty tensor input")
    _need(len(row_ids) == t.shape[0], "expected one unique string ID per batch row")
    valid = torch.ones((t.shape[0], 1), dtype=torch.bool, device="cpu")
    return None, valid, tuple(row_ids)


def _plan(torch, edit, sites, tokens, valid, rows):
    _need(isinstance(edit, Edit) and edit.site in sites, "unknown edit site")
    _need(type(edit.ablate) is bool and type(edit.allow_token_changes) is bool
          and ((edit.ablate and edit.donor is None and not edit.allow_token_changes)
               or (not edit.ablate and isinstance(edit.donor, Trace))),
          "choose one donor or zero ablation")
    donor = None
    if edit.donor is not None:
        d = edit.donor
        _need(d._sites.get(edit.site) == sites[edit.site] and d._rows == rows
              and torch.equal(d._valid, valid), "donor site, row order or mask differs")
        tok_ok = tokens is None or d._tokens is None or torch.equal(d._tokens, tokens)
        _need(edit.allow_token_changes or tok_ok,
              "donor tokens differ, check alignment before allowing substitutions")
        donor = d.states[edit.site]
    if edit.positions is None:
        chosen = valid
    elif torch.is_tensor(edit.positions):
        p = edit.positions
        _need(p.dtype == torch.bool and p.shape == valid.shape,
              "positions tensor must be Boolean [batch, time]")
        chosen = p.detach().to("cpu", copy=True)
    else:
        ids = _indices(edit.positions)
        _need(max(ids) < valid.shape[1], "position outside input")
        chosen = torch.zeros_like(valid)
        chosen[:, list(ids)] = True
    _need(chosen.any().item() and not (chosen & ~valid).any().item(),
          "select at least one position and no padding")
    features = None if edit.features is None else _indices(edit.features)
    return chosen, features, donor


def _replace(torch, x, chosen, features, donor):
    # Accept [B,H] (tabular/generic) or [B,T,H] (token). Normalize to 3D internally.
    orig_ndim = x.ndim
    x3 = x.unsqueeze(1) if orig_ndim == 2 else x
    d3 = donor.unsqueeze(1) if (donor is not None and donor.ndim == 2) else donor
    if d3 is not None:
        _need(torch.is_tensor(d3) and d3.shape == x3.shape and d3.dtype == x3.dtype
              and d3.device == x3.device and torch.isfinite(d3).all().item(),
              "donor must be finite and match the full shape, dtype and device")
    r, t = chosen.to(x3.device).nonzero(as_tuple=True)
    if features is None:
        index = (r, t)
    else:
        _need(max(features) < x3.shape[2], "feature outside hidden width")
        # Cartesian product of selected (row, token) coordinates and feature IDs.
        index = (r[:, None], t[:, None], torch.tensor(features, device=x3.device)[None, :])
    before = x3[index]
    values = torch.zeros_like(before) if d3 is None else d3[index]
    _need(values.shape == before.shape, "replacement would broadcast")
    result = x3.detach().clone()
    result[index] = values
    dtype = torch.float32 if x3.device.type == "mps" else torch.float64
    diff = (values.to(dtype) - before.to(dtype)).abs()
    _need(torch.isfinite(diff).all().item(), "activation difference overflow")
    peak = torch.zeros(chosen.shape, dtype=torch.float64, device="cpu")
    peak[chosen] = diff.amax(dim=1).cpu().double()
    if orig_ndim == 2:
        result = result.squeeze(1)
    return result, peak, {
        "Selected positions": int(chosen.sum()), "Changed positions": int(peak.count_nonzero()),
        "Selected features": before.shape[1], "Changed values": int(diff.count_nonzero()),
        "Peak absolute change": float(peak.max()),
    }


def _install(module, side, visit):
    def incoming(_module, args, kwargs):
        _need(bool(args) != ("hidden_states" in kwargs),
              "expected first positional input or a hidden_states keyword")
        value = visit(args[0] if args else kwargs["hidden_states"])
        if value is not None:
            if args:
                return (value, *args[1:]), kwargs
            return args, {**kwargs, "hidden_states": value}

    def outgoing(_module, _args, output):
        if type(output) is tuple:
            _need(output, "empty module output")
            value = visit(output[0])
            if value is not None:
                return (value, *output[1:])
        else:
            return visit(output)

    if side == "input":
        return module.register_forward_pre_hook(incoming, with_kwargs=True)
    return module.register_forward_hook(outgoing)


def trace(model, inputs, sites, *, row_ids, edit=None, run=None):
    """Execute model(**inputs) exactly once, with one visit required per Site.

    Use a dedicated eager eval model, aligned [B,T] tokens and [B,T,H] sites.
    Positions are zero-based physical columns, including any padding offset.
    An edit never changes the original tensor in place. A downstream capture
    sees the effects of the edit. The edited site's capture precedes the edit.
    """
    import torch

    _need(isinstance(model, torch.nn.Module) and not any(m.training for m in model.modules()),
          "all modules must already be in eval mode")
    _need(isinstance(sites, Mapping) and sites, "provide named sites")
    sites = dict(sites)
    bindings = {}
    for key, site in sites.items():
        _need(isinstance(site, Site) and site.side in ("input", "output")
              and all(type(s) is str and s.strip() and s.isprintable() and len(s) <= 160
                      for s in (key, site.path)), "invalid site description")
        module = model.get_submodule(site.path)
        binding = (module, site.side)
        _need(binding not in bindings, "duplicate module and side")
        bindings[binding] = key

    tokens, valid, rows = _batch(torch, inputs, row_ids)
    if edit is not None:
        plan = _plan(torch, edit, sites, tokens, valid, rows)
    states = {}
    time_steps = tokens.shape[1] if tokens is not None else 1
    metrics = {"Rows": len(rows), "Time steps": time_steps,
               "Valid positions": int(valid.sum()), "Sites": len(sites)}
    peak = None
    visits = []

    def visit(key, value):
        nonlocal peak
        visits.append(key)
        _need(key not in states, "a site ran more than once")
        shape_ok = (value.ndim == 3 and value.shape[:2] == valid.shape and value.shape[2] > 0) if tokens is not None \
            else (torch.is_tensor(value) and value.ndim in (2, 3) and value.shape[0] == len(rows) and value.shape[-1] > 0
                  and (value.ndim == 2 or value.shape[1] == valid.shape[1]))
        _need(not torch.is_grad_enabled() and torch.is_tensor(value)
              and shape_ok and value.is_floating_point() and torch.isfinite(value).all().item(),
              "expected a finite floating [batch, time, hidden] (or [batch, hidden]) activation under no_grad")
        states[key] = value.detach().clone()
        if edit is not None and key == edit.site:
            result, peak, counts = _replace(torch, value, *plan)
            metrics.update(counts)
            return result

    action, tags = "capture", {}
    if edit is not None:
        action = "ablate" if edit.ablate else "patch"
        tags = {"site": edit.site, "module": sites[edit.site].path, "side": sites[edit.site].side,
                "token substitutions allowed": str(edit.allow_token_changes)}
    with torch.no_grad(), ExitStack() as stack:
        for (module, side), key in bindings.items():
            stack.callback(_install(module, side, partial(visit, key)).remove)
        if run is not None:
            run.emit("inspect", "Start an instrumented batch",
                     "Charge each batch row once, including a forward that fails.",
                     cost={"forwards_started": len(rows), "token_slots": tokens.numel()},
                     tags={"operation": action, **tags})
        try:
            output = model(**inputs)
            _need(states.keys() == sites.keys() and len(visits) == len(sites)
                  and (edit is None or peak is not None), "incomplete site coverage")
        except Exception:
            if run is not None:
                run.emit("fail", "Instrumented batch failed",
                         "The forward or a site check failed. Keep every started row in the cost.",
                         metrics={"Failed rows": len(rows)}, tags={"operation": action, **tags})
            raise
    metrics["Captured values"] = sum(value.numel() for value in states.values())
    if run is not None:
        plots = []
        if peak is not None:
            from .tensors import heatmap
            plots.append(heatmap("Peak absolute change by row and token", peak.numpy(), reduction="peak"))
        run.emit(action, "Captured all requested sites" if edit is None else "Measured an activation edit",
                 "Each site ran once. The tensors remain local." if edit is None else
                 "This temporary edit affects one forward. Plot coordinates are zero-based row "
                 "and token indices, pooled by peak.",
                 metrics=metrics, plots=plots, tags=tags)
    return Trace(output, MappingProxyType(states), MappingProxyType(metrics), peak,
                 MappingProxyType(sites), rows, tokens, valid)
