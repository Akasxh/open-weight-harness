# Trace one PyTorch forward and patch an activation

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md) · `torch` extra

[Run a classifier example](activation-pairs.md) with aligned donors and matched controls in a [patch study](study-patch.md).

`wsp_studio.torch_sites` captures named inputs or outputs during one eager forward. A trusted host can replace one activation from an aligned donor or zero selected entries. It removes its hooks on return or exception. Model parameters stay untouched.

Use the `torch` extra for this offline example. Open Weight Harness imports PyTorch inside `trace`. The example uses tiny CPU tensors, creates one display record and needs no checkpoint or tokenizer.

```sh
OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python -B - <<'PY'
from pathlib import Path
import torch
from wsp_studio import Run
from wsp_studio.torch_sites import Edit, Site, trace

torch.set_num_threads(1)

class Branch(torch.nn.Module):
    def __init__(self, gain):
        super().__init__()
        self.gain = gain
        self.addend = torch.nn.Identity()
        self.after = torch.nn.Identity()

    def forward(self, input_ids):
        x = input_ids.float().unsqueeze(-1)
        h = torch.cat((x, x + 1), dim=-1)
        return self.after(h + self.addend(h * self.gain))

inputs = {"input_ids": torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])}
sites = {"branch": Site("addend"), "next": Site("after", "input")}
rows = ["A", "B"]
recipient = Branch(2).eval()
source = Branch(3).eval()
suffix = torch.arange(4)[None, :] >= torch.tensor([2, 3])[:, None]

with Run(Path("owh-demo"), task="sites", title="Activation changes by position",
         model="Two-feature branch", actor="Script", kind="Fixture",
         goal="Check a per-row suffix intervention.") as run:
    args = dict(inputs=inputs, sites=sites, row_ids=rows, run=run)
    base = trace(recipient, **args)
    donor = trace(source, **args)
    mixed = trace(recipient, **args, edit=Edit("branch", donor=donor, positions=suffix))
    dropped = trace(recipient, **args, edit=Edit("branch", ablate=True,
                                                 positions=[3], features=[0]))
    assert torch.equal(mixed.states["branch"], base.states["branch"])
    expected = torch.where(suffix[..., None], donor.states["next"], base.states["next"])
    assert torch.equal(mixed.output, expected)
    assert torch.equal(mixed.states["next"], expected)
    assert dropped.metrics["Changed values"] == 2

print(run.path)
print(mixed.peak.tolist())  # [[0, 0, 4, 5], [0, 0, 0, 9]]
PY
```

**Read the two sites in order.** The edited site's detached clone records the original recipient activation immediately before substitution. A later site's clone records what arrived after the intervention. The model output keeps its original structure. Here the residual contribution is identical between networks, so each patched position exactly matches the donor at the following site. In a new model, measure that equality before assuming it holds.

## Attach to an already loaded Hugging Face causal model

Choose **one** mapping that matches your local model. Inspect `dict(model.named_modules())` first. The examples use the GPT-NeoX and Qwen2 causal model layouts.

```python
from wsp_studio.torch_sites import Edit, Site, trace

neox = {
    "incoming": Site("gpt_neox.layers.1.input_layernorm", "input"),
    "attention": Site("gpt_neox.layers.1.post_attention_dropout"),
    "following": Site("gpt_neox.layers.2.input_layernorm", "input"),
}
qwen2 = {
    "incoming": Site("model.layers.1.input_layernorm", "input"),
    "attention": Site("model.layers.1.self_attn"),
    "following": Site("model.layers.2.input_layernorm", "input"),
}

def cross(recipient, source, tensors, row_ids, sites, selected, run=None):
    batch = {**tensors, "use_cache": False}
    args = dict(inputs=batch, row_ids=row_ids, sites=sites, run=run)
    before = trace(recipient, **args)
    donor = trace(source, **args)
    after = trace(recipient, **args, edit=Edit("attention", donor=donor, positions=selected))
    return before, donor, after
```

Both models must already be in evaluation mode. Each call to `cross` performs three forwards. Use a fixed, aligned batch. Check that incoming states match and that the re-executed recipient has the expected pre-edit activation. Score `before.output.logits` and `after.output.logits` at the assigned positions, using each row's actual last valid token for next-token scoring. Include controls and report paired changes. A peak in the activation map alone cannot establish a prediction effect.

## Selection and accounting

- Pass integer `input_ids` shaped `[batch, time]`, an optional binary `attention_mask` of the same shape, and optionally `use_cache=False`. The host supplies a distinct string ID for every row. No generation loops, cached decoding, packed sequences or additional forward arguments are supported.
- A site takes the first positional input or the `hidden_states` keyword. An output site takes a tensor or the first tensor in a plain tuple and keeps the remaining fields. Captures must be finite floating tensors of shape `[batch, time, hidden]`. Every named site must execute exactly once. Use a dedicated eager model without concurrent forwards or other modifying hooks.
- Positions are zero-based physical columns in the padded batch. With left padding, column 0 can be padding. Omit `positions` to select every valid token, give shared integer indices for all rows, or give an exact Boolean `[batch, time]` tensor for different selections per row. The selection must contain a valid position and exclude all padding. Omit `features` for the full hidden width. Feature indices apply to every selected position. Duplicate, negative and out-of-range indices fail.
- Donors must match the site alias, module path, side, row order, padding mask, tensor shape, dtype and device. Token IDs must match by default. For deliberately aligned token substitutions, `allow_token_changes=True` relaxes only the ID equality check for tokens. No positions are shifted or remapped. The host is responsible for semantic alignment.
- The forward executes under `torch.no_grad()`. Trace objects hold local tokens, outputs and full cloned activations. Treat snapshots as read-only and release traces after scoring. Inspection consumes memory and synchronizes tensor operations. Only CPU fixtures were tested.
- `run=None` keeps the measurement in memory. With a Open Weight Harness run, the start event counts each attempted row and all padded token slots. A failed forward or site check retains that charge. Invalid requests rejected before dispatch start no forward. The caller sets and enforces any budget.
- The public event includes counts, the edited module name and the largest absolute feature change at each row and token, pooled by maximum into at most 16 × 24 cells. A selected position may have zero change. Token IDs, row IDs, logits, full activations and error text stay local. A one-feature ablation can reveal the feature's magnitude. Publish only measurements appropriate for the audience.

From the release root, run `OMP_NUM_THREADS=1 .venv/bin/python -B -m unittest discover -s studio/tests -p test_torch_sites.py -v`. These tests skip when PyTorch is absent.
