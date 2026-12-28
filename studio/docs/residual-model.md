# Apply a residual output edit to a loaded model

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md) · `torch` extra

Use `wsp_studio.residual_model` to try an absolute change to a small block of vocabulary scores. The caller supplies the fitted replacement weights, an isolated CPU FP32 GPT-NeoX or Qwen2 causal LM in eval mode, and its matching tokenizer. The helper loads nothing and persists nothing. Its observations let you compare a proposed fit with an actual model call. They cannot establish that any particular training record has been forgotten.

## Verify an output-only change

This example measures a baseline, checks that the edited branch preserves all hidden vectors and unselected scores, and verifies the entire restored result. Pass the same labels and column order used when fitting the replacement. Each leading space is significant.

```python
import numpy as np
from wsp_studio import residual_model as rm


def check_fit(model, tokenizer, labels, prompts, columns, values):
    parent = rm.identity(model)
    rows, encoded = rm.inputs(tokenizer, labels, prompts, parent["vocab_size"])
    original = rm.parent_rows(model, rows)
    h0, y0 = rm.forward(model, encoded)
    with rm.installed(model, rows, columns, values, parent=parent) as proof:
        h1, y1 = rm.forward(model, encoded)
    h2, y2 = rm.forward(model, encoded)

    def exact(a, b):
        return np.array_equal(a.view(np.int32), b.view(np.int32))

    keep = np.ones(y0.shape[1], dtype=bool)
    keep[rows] = False
    if not (exact(h0, h1) and exact(y0[:, keep], y1[:, keep])):
        raise ValueError("change outside the requested output rows")
    if not (exact(h0, h2) and exact(y0, y2) and rm.identity(model) == parent):
        raise ValueError("restoration mismatch")
    return proof, original[:, columns], y0[:, rows], y1[:, rows]
```

`columns` must be a one-dimensional NumPy `int64` array of distinct in-range channel numbers. `values` must be a finite `float32` NumPy matrix with shape `[len(labels), len(columns)]`. Entry `values[i, j]` **replaces** the output coefficient at `rows[i], columns[j]`. No broadcasting or sorting occurs. If your fit produces increments, add them to `original[:, columns]` and convert the result to finite FP32 before installation.

## What gets checked

- `inputs` accepts 2–8 distinct labels that each round-trip as a single nonspecial token. Appending each label to each prompt must add exactly its ID without changing existing token IDs. Use 1–128 nonblank prompts with at most 64 tokens each. No beginning-of-sequence token is added. Special-token literals and IDs are rejected.
- `forward` returns private FP32 arrays of shape `[N, D]` and `[N, V]` in prompt order. One temporary observation hook captures the final linear head's actual input and output. The helper removes it on exit and requires byte agreement between the head output and returned logits. The head must run once per batch on `[B, 1, D]`. There is no second projection.
- Every batch uses the longest prompt length in the complete call, zero left padding, a binary attention mask and explicit positions starting at zero for active tokens. Cache use is disabled. With default `batch_size=16` each call dispatches `ceil(N/16)` model forwards. Preserve row order and batch size across comparisons. The example makes three calls to `forward`.
- `identity` checks CPU FP32 parameters and includes a SHA-256 over ordered named parameters and buffers, including nonpersistent buffers. It records shape, actual storage sharing and whether the input and output share the same parameter object. Bind tokenizer and configuration provenance separately.
- `installed` validates the entire supplied identity before replacing the output parameter with a detached working copy. On a tied model this temporarily breaks the tie. The original input table stays active. On exit, including ordinary exceptions, the helper restores the original owners and checks the parent digest and parameter versions. The proof contains `parent_sha256`, `branch_sha256`, `tied`, `branch_tied` and `cells`. Read `restored_sha256` after exiting. `cells` counts requested assignments, including unchanged values.

## Scope and cost

Use a dedicated trusted model without existing hooks, adapters that replace vocabulary modules, concurrent callers or training. Keep the original parameters, buffers and module graph untouched. Unexpected writes elsewhere can be detected without being reversible. The supported vocabulary owners are a standard PyTorch embedding without renormalization and a biasless linear head. Allow memory for a full detached output table, forward work and any retained observations. The [swap lab](swap-lab.md) model-size limits apply to the active branch as well.

Keep prompts, token IDs, original rows, fitted values, hidden states and logits private. A hash receipt binds bytes to a comparison and does not authenticate the model or its data history.

From the release root, run `OMP_NUM_THREADS=1 .venv/bin/python -B -m unittest discover -s studio/tests -p test_residual_model.py -v`. These synthetic tests need no model download.
