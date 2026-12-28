# Edit a small set of weights

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md)

Use `wsp_studio.tensors` for local NumPy arrays. A proposed patch binds to **every selected tensor**, including weights it leaves untouched. The parent digest covers only that selection. Record the original checkpoint revision and selection separately if the rest of a model matters.

## Try a branch

This example needs NumPy and no downloaded weights. The first column stays fixed. The lower-right cell increases by 0.5.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from wsp_studio.tensors import Weights, Patch, rank1, protected_norm, delta_heatmap

site = "head.weight"
base = np.array([[2, 0], [0, 1]], dtype=np.float32)
w = Weights({site: base, "head.bias": np.zeros(2, dtype=np.float32)})
candidate = rank1(w[site], [0, 1], [0, 1], scale=0.5)
p = w.propose({site: candidate})

mask = np.array([[True, False], [True, False]])
with w.branch(p):
    assert w.digest == p.result and w[site][1, 1] == 1.5
    assert protected_norm(base, w[site], mask) == 0
    plot = delta_heatmap("Weight change", base, w[site])
assert w.digest == w.base_digest == p.parent

with TemporaryDirectory() as folder:
    path = Path(folder) / "head.patch"
    p.save(path)
    loaded = Patch.load(path)
    assert loaded.digest == p.digest
    w.apply(loaded)
    w.save(Path(folder) / "candidate.npz")
    w.revert(loaded)
    assert w.digest == p.parent
```

The constructor copies input bytes. `w[name]`, `p.before(name)` and `p.after(name)` return read-only views. Use `w[name].copy()` for a custom operation. A branch restores the state at entry on success or exception, even with nested branches. `w.reset()` always restores the constructor snapshot. Restoring these arrays has no effect on files or other objects you mutate inside the branch. Keep one workspace per concurrent editor.

## Compare and combine

- `w.propose({name: new_array})` takes one or more full replacements. An edit must preserve name, shape and dtype. The proposal omits byte-identical tensors and raises `ValueError` if nothing changes.
- `w.diff(other)` creates a patch from the current state to another `Weights` with exactly matching tensor names. Access the sorted names with `w.names` and `p.names`.
- `w.compose(p, q)` accepts two or more proposals against the current parent with disjoint tensor names. Even distinct cells of the same tensor conflict. To resolve that overlap, build one deliberate replacement and test it separately.
- `w.apply(p)` checks the full parent, each old tensor digest and the proposed result before changing the working state. `w.revert(p)` checks the same conditions in reverse. Apply sequential edits in order and revert in reverse order. A sibling proposal becomes stale as soon as its parent changes.

## Operators

All operators return dense floating arrays with the original shape and dtype. Arithmetic uses float64 intermediates where needed. Match donor shapes and dtypes exactly. Rounding at output may change a numerical rank or erase a small edit.

| Call | Effect |
|---|---|
| `rank1(a, left, right, scale=1.0)` | Add the scaled outer product. Supply one number per row on the left and per column on the right. |
| `interpolate(a, b, alpha=0.5)` | Mix from a to b with alpha in [0, 1]. |
| `task_vector(a, source, target, scale=1.0)` | Add `scale * (target - source)` to a. A negative scale reverses direction. |
| `ablate(a, indices, axis=0)` | Zero whole slices at distinct nonnegative indices. Use axis 0 for rows or 1 for columns. |
| `truncate(a, rank)` | Keep the leading singular components of a matrix. Zero returns all zeros. |
| `prune(a, fraction)` | Zero the smallest `floor(fraction * a.size)` absolute values, counting existing zeros. Break ties in row-major order. |
| `quantize(a, bits=8)` | Simulate symmetric per-tensor rounding with `q = 2**(bits-1)-1` and step `max(abs(a))/q`. Ties round to even. Accepts 2–16 bits. |

Pruning, truncation and quantization return full-size arrays. Measure actual storage, latency and behavior separately before claiming compression or a better model.

## Inspect and publish

`stats(a)` reports shape, dtype, size, zero count, extrema, mean, population standard deviation, RMS, L2 and maximum magnitude. `spectrum(a, k=8)` reports leading singular values, numerical rank using a relative threshold of `max(shape) * float64_epsilon`, and the fraction of squared singular values retained. The fraction is undefined (`None`) for a zero matrix.

`p.changes()` returns one public summary per edited tensor. For a single comparison use `change(name, before, after)`. Relative change is the L2 norm of the difference divided by the original L2 norm, or `None` for a zero baseline. The changed count measures numerical inequality. The digests also distinguish the sign of zero. `protected_norm(before, after, mask)` restricts the difference norm to true entries of an equal-shape boolean mask. Preserving those entries alone gives no guarantee about predictions.

`heatmap(title, matrix, x=..., y=...)` takes labels for the original columns and rows. The default limit is 16 rows by 24 columns. Adjust `rows` and `cols` up to 64 each. Larger inputs use contiguous tiles with inclusive labels. Ordinary heatmaps show tile means. `delta_heatmap(title, before, after)` shows after minus before, keeping the sign of the largest magnitude in each tile and breaking ties in row-major order. Both support `reduction="mean"` or `"peak"`.

For a public Open Weight Harness run, use `run.emit("edit", "Try a new head", changes=p.changes(), plots=[plot], tags={"parent": p.parent, "patch": p.digest})`. Plots disclose numeric values. Share only intended observations. Save the patch separately because it contains the full old and new values of every changed tensor.

## Files and limits

- Load `Weights.load("local.npz")` or `Weights.load("local.safetensors", names=["head.weight"])`. The latter requires the optional `safetensors` package. The loader checks selected shapes and types before materializing tensor payloads. For a window into a larger tensor, use the [slice reader](slices.md).
- `w.save(path)` exports only the selected working tensors. It creates a fresh `.npz` or `.safetensors` file and omits any source metadata. Both checkpoint and patch writers refuse to replace an existing file.
- Select 1–256 finite little-endian float16, float32 or float64 tensors. Each tensor has 1–8 positive dimensions and at most 4,194,304 entries. Combined storage is at most 64 MiB. Names start with an ASCII letter, digit or underscore, then allow those characters plus dots, hyphens and colons. The maximum length is 256. `__metadata__` is reserved.
- The SVD operations require a matrix with `min(shape) <= 512` and `size * min(shape) <= 2**27`. These limits bound the input and work estimate. Temporary arrays and copies take additional memory.
- Checkpoint ZIP archives allow up to 256 NPY v1 or v2 members and 72 MiB total including overhead. Patch ZIP archives allow 136 MiB and store a canonical JSON manifest plus indexed before and after NPY arrays. Neither reader uses pickle.
- Tensor SHA-256 covers compact JSON `[shape, dtype.str]`, one zero byte and row-major bytes. State SHA-256 covers a compact sorted JSON object mapping names to tensor digests. Patch SHA-256 binds the format version, parent, result and sorted tensor changes. Compare the patch digest with a trusted receipt to establish identity. A self-consistent archive alone cannot authenticate its author.
