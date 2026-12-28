# Temporarily remove one attention head’s output

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md) · `torch` extra

Use `wsp_studio.head_edit` with an existing Hugging Face GPT-NeoX or Qwen2
causal language model. This Python API changes the actual output-projection
weight in memory. It loads no checkpoints and sends no requests.

Use an ordinary CPU float32 model with eager attention, in evaluation mode,
without module hooks or concurrent readers. Keep the full checkpoint identity,
tokenization, input rows, scoring code and costs in your own experiment record.
Check the full checkpoint before the edit and again after restoration.

## Try an edit and keep a small patch

The example assumes `model` is already loaded and `inputs` contains the CPU
tensors for your chosen batch. Layer and query-head indices start at zero.

```python
import torch
from wsp_studio.head_edit import HeadPatch, ablated, spec

model.eval()
plan = spec(model, layer=0, head=1)
with torch.inference_mode():
    original = model(**inputs, use_cache=False).logits
    with ablated(model, 0, 1, expected=plan) as patch:
        edited = model(**inputs, use_cache=False).logits
        receipt = patch.save("layer0-head1.patch")
    restored = model(**inputs, use_cache=False).logits

assert torch.equal(original, restored)
assert spec(model, 0, 1) == plan
```

Compare `original` and `edited` with your preselected grader. Discard the
trial if an exception prevents restoration or a later check fails. A change
in logits alone does not establish useful behavior.

`spec` reads the projection and returns a JSON-compatible description of a
nonempty edit. Pass that complete description to `expected` to bind the head
and layout. Passing only `plan["parent"]` checks the projection’s original
weight digest. Both the parent and result digests cover the full attention
output weight as contiguous row-major little-endian float32 bytes. Biases,
other layers, tokenizer, model configuration and the remaining checkpoint
need independent verification.

## Replay on a second model

Preserve the receipt separately. The file holds metadata, the exact original
columns and a checksum. Treat it as model data. Saving requires a new file.
The `patch_sha256` field identifies the entire file. Loading accepts the
complete receipt or that digest.

```python
fresh_model.eval()
saved = HeadPatch.load("layer0-head1.patch", expected=receipt)
with saved.branch(fresh_model):
    replay = fresh_model(**inputs, use_cache=False).logits
assert torch.equal(edited, replay)
```

For an explicit in-memory change, `saved.apply(fresh_model)` returns the
result digest. Call `saved.revert(fresh_model)` to reverse it. Each direction
requires an exact match to its input projection, including columns outside
the selected head. Neither method writes checkpoint files.

A temporary branch owns the selected projection for its lifetime. Nested
edits on that weight must start from the currently active parent. Normal
exit and exceptions restore the original bytes. Unexpected changes to the
projection invalidate the trial even when restoration succeeds. If another
caller replaces the parameter, the branch restores the original storage,
leaves the replacement alone and raises an error. Recheck or reload the model
before using it again. The branch disables autograd. Use a separate model
for training or pending backward passes.

## What changes

For query head `h` of width `d`, the edit zeros columns `h*d` through
`(h+1)*d - 1` in every row of the attention output weight.

| Architecture | Projection weight |
| --- | --- |
| GPT-NeoX | `gpt_neox.layers.L.attention.dense.weight` |
| Qwen2, including grouped-query configurations | `model.layers.L.self_attn.o_proj.weight` |

Grouped-query attention can have fewer key/value heads than query heads.
Index the packed query output. Shared keys and values, query projection
weights, the output bias and input tensors stay untouched. This intervention
still computes the attention head. It does not measure execution savings.

Unsupported sites include shared projection storage, noncontiguous projection
weights, nonfinite projection values, already-zero heads and incompatible
shapes. Tied input embeddings and language-model output weights are allowed
when they do not overlap the selected attention projection.
