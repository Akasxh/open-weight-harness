# Inspect a local checkpoint

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md)

Find a tensor by name, read a small window and compare it with the same coordinates in another file. The reader works on one local safetensors file at a time. For a sharded model, pass the shard that contains the tensor. It needs NumPy and safetensors and runs no model code.

## Try two synthetic files

Create two small files in a fresh directory. The second matrix contains three edits. Two fall inside the window below.

```sh
scratch=$(mktemp -d)
python -B - "$scratch" <<'PY'
from pathlib import Path
import sys
import numpy as np
from safetensors.numpy import save_file

folder = Path(sys.argv[1])
before = np.arange(20, dtype=np.float32).reshape(4, 5)
after = before.copy()
after[0, 0] += 99
after[1, 1] -= 3
after[2, 2] += 4
save_file({"demo.proj": before}, folder / "before.safetensors")
save_file({"demo.proj_v2": after}, folder / "after.safetensors")
PY

owh inventory "$scratch/before.safetensors" --match proj --limit 10
owh slice "$scratch/before.safetensors" demo.proj \
  --row 1 --col 1 --rows 2 --cols 2 \
  --other "$scratch/after.safetensors" --other-name demo.proj_v2
```

| Row | Before | After | After − before |
| --- | --- | --- | --- |
| 1 | 6, 7 | 3, 7 | −3, 0 |
| 2 | 11, 12 | 11, 16 | 0, +4 |

**Two cells changed.** The largest absolute change is 4. The L2 norm is 5. The change at (0, 0) falls outside this comparison. A zero result would show agreement only inside the requested window.

Omit both `--other` options to read a single file. Omit just `--other-name` to reuse the first name. Add `--root "$scratch/runs"` to the slice command to record the selected values in Open Weight Harness. **Those values and tensor names become part of the display record.** Keep sensitive weights out of records and shared exports.

## Use the Python API

Run this in the same shell with the files created above.

```sh
python -B - "$scratch" <<'PY'
from pathlib import Path
import sys
from wsp_studio.slices import inventory, read_slice, compare_slices

folder = Path(sys.argv[1])
a, b = folder / "before.safetensors", folder / "after.safetensors"
print(inventory(a))
window = dict(row=1, col=1, rows=2, cols=2)
print(read_slice(a, "demo.proj", **window)["values"])
change = compare_slices(a, b, "demo.proj", other_name="demo.proj_v2", **window)
assert change["delta"] == [[-3, 0], [0, 4]]
assert (change["changed"], change["max_abs"], change["l2"]) == (2, 4, 5)
PY
```

- `inventory` returns a name-sorted list of dictionaries with `name`, full `shape` and storage `dtype`. It omits file annotations and never requests tensor values.
- `read_slice` adds `row`, `col` and `values`, a list of rows. Offsets start at zero. The default 8 × 8 window clips at the last row and column. Sizes must be integers from 1 through 64. An offset outside the tensor fails. For a vector use `row=0` and select elements with `col` and `cols`.
- `compare_slices` returns both slices as `before` and `after`, plus `delta`, `changed`, `max_abs` and `l2`. Full tensor shapes must agree. Changed cells are counted by numeric inequality with no tolerance. Signed zeros compare equal. Check that the two tensors have the same meaning and orientation before interpreting any difference.

## Limits

Use stable, trusted local files. The reader opens files read-only and uses safetensors to validate the layout. The backend can map the full file into virtual address space. Physical memory depends on the header, selected values and operating system paging. The raw header is capped at 16 MiB. The reader never asks the backend for an entire tensor to extract a smaller window. For BF16 it reads the selected bytes row by row and expands each value into float32.

Inventory can include scalars, empty tensors and higher ranks. Only nonempty vectors and matrices are readable. Supported storage types are F16, BF16, F32, F64, BOOL and signed or unsigned 8-, 16-, 32- and 64-bit integers. Integer storage is shown as stored, without applying quantization scales. Pickle checkpoints, shard index files and remote URLs are outside this interface.

Values and differences use float64 for display. Nonfinite window values, overflowing differences or norms, and integers outside ±(2⁵³ − 1) raise `ValueError`. The integer bound also applies to differences between two integer tensors. File access errors raise `OSError`. Successful reads say nothing about values outside the window, model behavior or checkpoint provenance.
