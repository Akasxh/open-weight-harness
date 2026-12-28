# Remove rows and verify the saved classifier

[Weightloom setup](../../README.md) · [Task catalog](../README.md)

`weightloom-unlearn` checks whether a fixed-feature ridge classifier saved after row subtraction agrees with fitting the retained rows alone. It reads the exported weights from disk, builds a separate least-squares system and checks the entire supplied panel. **The original training file remains intact.** Agreement here cannot establish information erasure or privacy.

## Try a complete local example

In a shell with Weightloom installed, use `weightloom-unlearn` to run the example. `weightloom removal` provides the same workflow.

```sh
work=$(mktemp -d)
weightloom-unlearn tour "$work/example"
weightloom-unlearn check "$work/example/source.npz" \
  --out "$work/example/operator" --root "$work/example/display"
```

Open `$work/example/report.html`. The synthetic example contains four retained rows, four selected for removal and four fresh probes. The original and updated heads each get 8 of 12 labels right. Three answers improve, three regress and one changes from one wrong class to another. One removed record has an identical retained copy. Removing just one copy can leave a correct prediction on that record.

The successful check covers nine weights, 36 raw scores and all 12 predicted classes. It compares the saved head with the retained-only reference. The display's label changes compare the updated head with the original full fit. Those are different comparisons.

## Use your data

Prepare a trusted local NPZ bundle with fixed features and one-hot labels. See the [input schema and limits](deletion.md#prepare-a-bundle). The required arrays are `features`, `targets` and `forget_indices`. Supply `fresh_features` and `fresh_targets` together if you want additional test rows. Each removal index is a distinct zero-based training position. The tool keeps any duplicate at an unselected position.

```sh
work=$(mktemp -d)
weightloom-unlearn run training.npz --out "$work/operator" --penalty 1 --root "$work/display"
weightloom-unlearn check training.npz --out "$work/operator" --root "$work/display"
```

Choose a **new** output directory for each run. To skip the display, omit `--root` from both commands. Otherwise keep the recorded display directory for every check. The output directory contains a private `receipt.json` and, for an approved export, a `head.npz`. No existing file is replaced.

Store the returned `receipt_sha256` separately. Add `--receipt-sha256 "$TRUSTED_DIGEST"` to `check` to pin that exact receipt. Copy the digest from the original result into the trusted location before transporting the files. Without this pin the command checks local consistency. A person able to replace every local file could also replace an unpinned receipt.

| Exit | Status | Interpretation |
| --- | --- | --- |
| 0 | `exported` | The saved head and retained-only fit agree on all required tests. |
| 1 | `held` | The subtraction failed at least one test. No head was exported. A check reproduces the rejected calculation in memory. |
| 2 | Error | The input, fit, files or verification failed. Preserve the evidence and withhold any partial artifacts. |

`verified: true` means the recorded decision was checked, including a hold. **Require `status: exported` and a successful check before using a head.** Never infer success from the presence of `head.npz` alone. An interruption can leave a partial directory or a `failure.json`. The checker rejects failed attempts.

## Python example

This example uses a compressed bundle and removes only one copy of a repeated record.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from wsp_studio.removal import run, check

with TemporaryDirectory() as directory:
    folder = Path(directory)
    file, out = folder / "training.npz", folder / "result"
    np.savez_compressed(
        file,
        features=np.array([[1, 0], [1, 1], [1, 0], [0, 1], [1, 2]], dtype=float),
        targets=np.eye(2)[[0, 1, 0, 1, 1]],
        forget_indices=np.array([4, 2]),
    )
    initial = run(file, out=out, penalty=2)
    receipt = check(file, out=out, expected=initial["receipt_sha256"])
    if receipt["status"] == "exported":
        with np.load(out / "head.npz", allow_pickle=False) as archive:
            weights = archive["ridge.weight"]
        np.testing.assert_allclose(weights, np.array([[4, 2], [-1, 7]]) / 15)
        print(receipt["comparison"])
```

Use stable paths outside the temporary directory to keep the result. The head is a float64 features × classes matrix. Compute scores as `features @ weights` and choose the first class attaining each row's largest score.

## What the check proves

The [producer](deletion.md) fits the full classifier, evaluates a direct refit and an ascent step, and subtracts the selected contributions from the original sums. It withholds an inconsistent estimate. The second verifier shares the bounded NPZ reader and label validation. It constructs its own split and fit, without calling the producer's training helpers.

For penalty λ greater than zero, the objective is the **sum** of squared residuals plus λ times the sum of squared weights, with no intercept. The verifier appends √λ times the identity to the retained features, pads the retained targets with zeros and runs float64 least squares. It requires a full-rank system, finite values and all of the following.

- Every weight and every raw class score satisfies `abs(actual - reference) <= 1e-12 + 1e-10 * abs(reference)`.
- Every predicted class agrees, including exact ties. A tiny score change can pass the numeric tolerance and still change a class.
- The check includes retained, removed and optional fresh rows. Fresh rows are excluded from both fits.

Cancellation can break subtraction even when predicted classes agree. For training features `[[1], [2**30]]`, targets `np.eye(2)`, removal index 1 and penalty 1, the small contribution disappears in the full Gram sum. The rejected estimate differs from the fresh fit by about 0.5 on one weight. The workflow preserves that hold. It never substitutes the reference as a successful deletion.

**The strongest simple alternative is to fit the retained rows directly.** This workflow includes that cost. Its purpose is to check subtraction, with no claim of faster training. The result separates the producer's work from the extra verification fit and two full score passes. Checking a hold also repeats the subtractive solve. Each separate `check` spends another verification pass. The tour includes one such pass in `extra_check_cost`.

## Evidence and limits

The version `wsp.removal.v1` receipt binds the source bytes, requested removal order, ordered group positions and source tables, objective, penalty, comparison results, and the saved file and weight digests when present. An optional display binds the run ID, terminal head and step count. Repacking identical arrays changes the source digest. Use the same numerical environment for replay because exact discrepancy summaries are also bound.

The private receipt contains training row indices. Keep it with the operator. The display publishes group totals, outcome counts, verification gaps, costs and a proof digest. It omits source positions, individual predictions, features and file paths. Even aggregate results can be sensitive. Learned feature extractors, preprocessing, copies, older checkpoints and storage systems fall outside this test.
