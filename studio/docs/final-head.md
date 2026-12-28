# Replay an ablation at the final vocabulary head

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md) · `torch` extra

Use `HeadReplay` when the proposed intervention zeros channels **after the final normalization**, immediately before a fixed, biasless output projection. Capture one unchanged batch and keep its row order. Each candidate starts from its own copy of that batch. There is no upstream forward during replay.

| Method | Work per call | Return value |
| --- | --- | --- |
| `zero(indices)` | Set selected channels to zero on a fresh clone. Run the original head once, preserving all three input dimensions. | FP32 logits for every token, shape `[B,1,V]` |
| `offset(indices, token_ids)` | Subtract the selected channels’ contributions from the stored logits. Multiply only the requested weight submatrix in FP64. | Predicted FP64 logits in the requested token order, shape `[B,1,m]` |

Here B is batch size, V is vocabulary size, D is hidden width and m is the number of requested token IDs. Both methods use the same channel selection for every row.

## See a rounding failure

This example uses the `torch` extra, one CPU thread, two synthetic states and two output tokens.

```sh
OMP_NUM_THREADS=1 python -B - <<'PY'
import torch
from wsp_studio.final_head import HeadReplay

torch.set_num_threads(1)
head = torch.nn.Linear(2, 2, bias=False).eval()
states = torch.tensor([[[2.**25, 1.]], [[2., 1.]]])
with torch.no_grad():
    head.weight.copy_(torch.tensor([[1., 1.], [0., .5]]))
    baseline = head(states)  # Supplied by the host and charged separately.

replay = HeadReplay(head, states, baseline, row_ids=["rounding", "control"])
predicted = replay.offset([0], [0, 1])
native = replay.zero([0])
for row, estimate, actual in zip(replay.row_ids, predicted, native, strict=True):
    print(row, estimate[0].tolist(), actual[0].tolist())
assert predicted.argmax(-1).tolist() == [[1], [0]]
assert native.argmax(-1).tolist() == [[0], [0]]
print(replay.counts)
PY
```

For the first row, the exact first logit would be 2²⁵ + 1. FP32 stores 2²⁵. Subtracting 2²⁵ in higher precision leaves 0. Running the actual head after ablation gives 1. The second logit stays at 0.5, so the predicted winner flips. On the control row both calculations give 1. A screen can reject a useful edit even when it includes every token. A smaller token set also omits possible competitors.

## Use a captured batch

1. Capture the exact final-normalization outputs supplied to the head as `states` of shape `[B,1,D]`, and its unchanged logits as `baseline` of shape `[B,1,V]`. Preserve the singleton time axis. If the physical forward scores one position per row, use that same position and batch layout. A slice from a projection over a longer sequence can have different rounding.
2. Supply a list or tuple of distinct nonblank string `row_ids` aligned to both tensors. The constructor validates shapes and finite values, then stores detached clones. It performs no projection. The host must establish that the tensors came from the same unchanged forward. Dimensions cannot detect a row permutation or stale baseline.
3. Supply nonempty lists, tuples or ranges of distinct zero-based Python integers. Channel indices address the last axis of the captured states. Token IDs address rows of the vocabulary weight. Use `replay.row_ids` to associate scores with assignments. Returned tensors have no gradient history.
4. Verify the intended physical edit independently. For example, setting a normalization gain to zero can leave a nonzero bias. Earlier layers, tied weights, postprocessing and changes in execution shape or precision can also invalidate a replay comparison. Compare scores, ties, decisions and controls on all assigned rows.

**Head limits.** Use an eager CPU FP32 `torch.nn.Linear` in evaluation mode with a regular contiguous versioned weight, no bias, no hooks and no custom forward. Keep the same runtime and thread settings. The constructor checks weight finiteness once in chunks. Replay checks parameter identity, storage pointer, shape and version before and after each operation. Even an in-place change followed by restoration advances the version. Rebuild the capture after any edit to the head. These checks do not verify the rest of the model or detect every write through raw storage, NumPy or `.data`. Use an isolated, read-only host.

**Accounting.** `replay.counts` returns a fresh cumulative dictionary. For both `zero_` and `offset_`, the suffix `attempts` includes invalid calls, `started` counts operations dispatched after validation, and `rows` counts successfully returned batch rows. A failed projection stays in the started count. Compare two snapshots for incremental charges. Track token width, rejected candidates, setup time, original captures and physical verification separately. The counters are in memory and enforce no budget.

From the release root, run `OMP_NUM_THREADS=1 .venv/bin/python -B -m unittest discover -s studio/tests -p test_final_head.py -v`. These tests skip when PyTorch is absent.
