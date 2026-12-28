# Try a sparse edit on a loaded PyTorch model

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md) · `torch` extra

Use `wsp_studio.torch_edit` with an isolated CPU model you have already loaded in a trusted environment. PyTorch is optional. Importing Open Weight Harness and reading a saved patch work without it. The adapter never loads a model or writes a checkpoint.

## A complete local example

This creates a six-number parameter, saves a two-cell edit, applies it to a fresh copy and records the edit and restoration. Install the `torch` extra in a CPU-capable Python environment.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from wsp_studio import Run
from wsp_studio.torch_edit import TorchPatch, branch, propose

def fixture():
    model = torch.nn.Module()
    model.head = torch.nn.Module()
    model.head.weight = torch.nn.Parameter(
        torch.tensor([[1., 2., 3.], [4., 5., 6.]], dtype=torch.bfloat16, device="cpu")
    )
    return model.eval()

source = fixture()
patch = propose(source, "head.weight", {1: 0.0, 5: 0.1})
print(patch.replacements)  # {1: 0.0, 5: 0.10009765625} after bfloat16 rounding

with TemporaryDirectory() as folder:
    path = Path(folder) / "head.json"
    patch.save(path)
    saved = TorchPatch.load(path, expected_digest=patch.digest)
    target = fixture()
    original = target.head.weight
    with Run(folder, task="torch", title="Two-cell edit", model="Tiny CPU array",
             actor="Example", kind="Fixture", goal="Verify exact rollback") as run:
        with branch(target, saved, run=run) as receipt:
            assert target.head.weight[0, 1].item() == 0
            assert target.head.weight[1, 2].item() == saved.replacements[5]
            assert original[0, 1].item() == 2
    assert target.head.weight is original
    assert receipt.restored == receipt.before == saved.parent
    assert receipt.after == saved.result
    assert [e["action"] for e in run.data()["events"]] == ["edit", "restore"]
```

For your own model, call `model.eval()`, choose a name from `model.named_parameters()` and run your evaluation inside `with branch(model, patch) as receipt`. The branch disables gradient tracking. A two-dimensional weight at row *r*, column *c* has flat index `r * weight.shape[1] + c`. Use a fresh private path outside the example's temporary directory to keep the patch.

## What the checks cover

- Each patch binds one named parameter. SHA-256 covers its name, shape, dtype and **all its bytes**. Changing even one untouched cell in that parameter invalidates the patch. Other parameters, buffers, tokenizers and model code remain outside the digest. Record the exact model revision separately.
- `propose(model, name, replacements)` accepts 1–64 distinct, zero-based, row-major Python integer indices and finite Python `int` or `float` values. It casts each value to the target dtype and rejects overflow or any replacement that leaves the stored bytes unchanged. Inspect `patch.replacements` before use.
- `branch` verifies the parent and old selected bytes. It clones one parameter, copies the exact target bytes into the clone, checks the full result and temporarily swaps the module's registered parameter. The original storage remains untouched, even for a file-backed tensor. A sparse patch still costs one full parameter copy and several full reads.
- A `finally` block reinstalls the original object and checks its digest, including when evaluation or event recording raises. Unexpected changes to the temporary parameter raise an error after restoration. External writes to the original are detected but cannot be repaired. The adapter leaves other parameters, buffers and user side effects alone.
- Providing `run=` publishes the parameter name, shape, dtype, full digests, flat indices and **signed cell deltas**. L2 and relative change use the whole parameter and the relevant starting norm. Numerical counts treat positive and negative zero as equal. Exact byte checks distinguish them. Omit `run` for a private trial.

## Scope and file format

Use an ordinary eager PyTorch module on a little-endian host. Keep the entire module in evaluation mode and under exclusive control. The selected parameter must be dense, contiguous, finite and on CPU, with 1–16 nonempty dimensions, at most 256 MiB and dtype float16, bfloat16 or float32. Use names of up to 256 ASCII characters such as `layers.0.proj.weight`.

The adapter refuses a selected parameter tied to another registered name or sharing storage with another registered parameter or buffer. It rejects non-strided CPU state when it cannot check aliasing. External references still point to the original parameter. Avoid training, concurrent inference, compiled or sharded models, parameter wrappers and modules that use cached parameter references.

`patch.save(path)` creates a fresh private JSON file with a digest, metadata, ordered indices and the exact original and replacement bytes in hexadecimal. The file contains weight values. Keep it private. `TorchPatch.load(path, expected_digest=...)` checks canonical encoding, file size, value validity and the supplied digest. Keep the expected digest in a separate trusted receipt. A file's own checksum only detects accidental changes. Neither operation uses pickle.
