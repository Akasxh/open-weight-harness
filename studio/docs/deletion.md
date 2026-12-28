# Remove rows from your own ridge classifier

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md)

Use a local NumPy bundle of fixed features and one-hot class targets. Open Weight Harness fits a full head, removes the contributions of selected training rows, then checks that result against an independent fit using the retained rows alone. The original bundle stays intact.

For a saved head you can check again in a separate process, use [verified removal](removal.md) with the same bundle. This guide compares the methods that produce the candidate.

## Try the example

Use new filenames on each run. The optional `--root` records paired outcomes for the Open Weight Harness dashboard.

```sh
owh deletion-sample example.npz
owh unlearn example.npz --output retained.npz --penalty 1 --root deletion-runs
owh stats retained.npz ridge.weight
owh report deletion.html --root deletion-runs
```

The example has four retained rows, four selected for removal and four fresh probes. At penalty 1 the full and verified heads each answer **8 of 12** correctly. Three rows improve, three regress and one switches between two wrong classes. A removed row with an identical retained copy stays correct. The one-step ascent rival agrees with the refit's predicted classes but fails the weight and score comparisons.

## Prepare a bundle

Supply a trusted, local `.npz` from `numpy.savez` or `numpy.savez_compressed`. Array names must match the table exactly. Use a fixed class order across all arrays.

| Array | Shape | Meaning |
|---|---|---|
| `features` | `(n, d)` | One finite feature vector per training row |
| `targets` | `(n, c)` | One 1 per row and zeros elsewhere |
| `forget_indices` | `(k,)` | Distinct zero-based integer positions in the training arrays, with `0 < k < n` |
| `fresh_features` | `(m, d)` | Optional separate probes, excluded from training |
| `fresh_targets` | `(m, c)` | Required with fresh features, using the same one-hot encoding |

Supply both fresh arrays or omit both. The tool cannot determine whether your fresh rows are independent. Equal training records can have different positions. Removing one copy leaves any others in the fit.

Use up to 4,096 rows total, including fresh probes, 1–256 features and 2–64 classes. Arrays must be nonempty real numeric or boolean arrays with elements of at most eight bytes. Indices must be integers. Both the file and the expanded arrays including their NPY headers must fit within 16 MiB. The reader checks NPY v1/v2 headers and lengths before constructing arrays. It rejects object arrays, duplicate entries, extra files and partial fresh sets. No pickle is read.

### Python example

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from wsp_studio.deletion import evaluate

with TemporaryDirectory() as folder:
    source = Path(folder) / "training.npz"
    output = Path(folder) / "head.npz"
    np.savez_compressed(
        source,
        features=np.array([[1, 0], [1, 1], [1, 0], [0, 1], [1, 2]], dtype=float),
        targets=np.eye(2)[[0, 1, 0, 1, 1]],
        forget_indices=np.array([2, 4]),
    )
    result = evaluate(source, output=output, penalty=2.0)
    print(result["status"], result["arms"]["subtract"]["groups"])
    if result["status"] == "exported":
        with np.load(output, allow_pickle=False) as data:
            head = data["ridge.weight"]
        np.testing.assert_allclose(head, np.array([[4, 2], [-1, 7]]) / 15)
        print((np.array([[1., 0.]]) @ head).argmax(axis=1))
```

Choose your own new output path outside the example's temporary directory to keep the head. The output contains a single float64 array named `ridge.weight` with shape `(d, c)`. Compute raw scores with `features @ head`. The largest score wins and exact ties select the first class.

## How to read the result

The positive finite penalty applies to the squared weight norm, added to the **sum** of squared residuals. No intercept is added. The [ridge comparison](unlearning.md) explains the four calculations.

- `noop` keeps the full fit. `reference` uses augmented least squares on retained data. `ascent` takes one step against the selected labels. `subtract` removes contributions from the full Gram and cross-product matrices and solves again.
- `arms[name].groups` reports each measured group. `total` pools all supplied rows. `fixed`, `lost`, `kept` and `missed` compare correctness against the supplied labels, starting at the full fit. `changed` counts different predicted classes, including `wrong_to_wrong`. The latter counts switches between distinct incorrect classes.
- `reference_disagreements` counts class differences from the independent refit. `score_rmse` measures the root mean squared gap across all raw scores in the group. Each arm scores the same rows. Counts of fit rows, deletion rows, probes and solves appear in the optional trace.
- Export requires every subtractive weight and every score to satisfy `abs(candidate - reference) <= 1e-12 + 1e-10 * abs(reference)`. Predicted classes must also agree on every retained, removed and supplied fresh row. Cancellation during subtraction can break this check even when predicted classes match.
- `status="exported"` includes the new output path, the Open Weight Harness weight digest and the file SHA-256. A mismatch returns `status="held"` with diagnostic counts and no output. Invalid input and failed numerical solves raise errors. Existing files are never overwritten.

## Privacy and scope

Without `root` there is no Open Weight Harness run. With it, the trace includes within-group ordinals, paired correctness, group summaries, numeric discrepancies and head fingerprints. It omits source filenames, training indices, features, targets and raw class predictions. The ordinals preserve order within each group. Treat the trace and the head as sensitive.

The comparison covers only a fixed-feature ridge head. A learned feature extractor or preprocessing step could retain information from removed rows. The workflow leaves source files, caches and any original model in place. A passing check establishes numerical agreement on the stated quantities and offers no guarantee of information erasure.
