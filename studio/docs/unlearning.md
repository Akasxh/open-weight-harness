# Does row deletion match retraining?

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md)

A model can predict a deleted row correctly after a successful deletion. This offline fixture shows why. Of nine synthetic training records, three are marked for removal. One has an identical retained copy. Two use a fourth feature that occurs nowhere in the retained rows. The model is a three-output ridge head on fixed features.

To remove rows from a classifier you supply and check the saved weights, follow [verified removal](removal.md). Use the [pipeline audit](pipeline.md) when preprocessing also learned from training rows.

## Run the fixture

In a fresh directory with Open Weight Harness installed, create a local display record. The example needs no checkpoint, network access or model service.

```sh
python -B - <<'PY'
from pathlib import Path
from wsp_studio.record import Run
from wsp_studio.unlearn import demo

with Run(Path("owh-demo"), task="unlearn", title="Does deletion match retraining?",
         model="NumPy ridge head", actor="Script", kind="Fixture",
         goal="Match a fresh fit on retained rows.") as run:
    demo(run)
print(run.path)
for event in run.data()["events"]:
    print(event["title"], event["metrics"])
PY
```

The first comparison keeps the original weights. The second takes one gradient ascent step on the three selected rows. The third subtracts their contributions from two stored matrices and solves for weights on the remaining data. Every comparison starts from the same full fit. A separate least-squares solve starts from the six retained rows and supplies the reference.

**Read the paired labels and the score errors separately.** Each pair compares original-label correctness before and after the branch. The duplicate stays correct. The two unique exceptions lose their original labels after subtraction, while two fresh inputs gain theirs. A net count hides both changes. Each error map shows all 13 inputs. The first three columns compare the full head with the retain-only fit. The other three compare the current branch with that same fit on the same color scale. The match test requires every weight and score to meet `abs(candidate - reference) <= 1e-12 + 1e-10 * abs(reference)` before reintroduction. Scores are raw regression outputs.

## Check your own arrays

```python
import numpy as np
from wsp_studio.unlearn import compare, relearn, ridge_fit, subtract_rows

x = np.array([[1, 0], [1, 1], [1, 0], [0, 1], [1, 2]], dtype=float)
y = np.eye(2)[[0, 1, 0, 1, 1]]
remove = [2, 4]
arms = compare(x, y, remove, penalty=2.0)
reference = ridge_fit(x[[0, 1, 3]], y[[0, 1, 3]], penalty=2.0)
candidate = subtract_rows(x.T @ x, x.T @ y, x[remove], y[remove], penalty=2.0)
np.testing.assert_allclose(candidate, reference, rtol=1e-10, atol=1e-12)
probes = np.array([[0.8, 0.2], [0.2, 0.8]])
curves = {k: relearn(w, x[remove], y[remove], probes) for k, w in arms.items()}
print({k: np.linalg.norm(w - reference) for k, w in arms.items()})
```

Use finite real arrays with one example per row. A vector target is a single regression output. For classification, encode the classes as separate columns. Weights have shape `(features, outputs)`. The code adds no intercept. Supply distinct zero-based positions in a nonempty proper subset. Equal values may have different row identities. The lower-level `subtract_rows` accepts unregularized sums and assumes the supplied rows and multiplicities are correct. Sums alone cannot establish that. Preserve your input arrays and compute stored sums in float64.

## What the comparison checks

For design matrix X, targets Y and positive λ, minimize the **sum** of squared residuals plus λ times the sum of squared weights. Keep λ fixed. Write F and T for the selected feature and target rows.

| Branch | Calculation | Information required |
| --- | --- | --- |
| `reference` | Use `numpy.linalg.lstsq` on the retained rows augmented with √λ times the identity and zero targets | All retained rows |
| `noop` | Keep the full head W | Full weights |
| `ascent` | Add `F.T @ (F @ W - T) / (1 + sum(F**2))` to W | Full weights and selected rows |
| `subtract` | Solve `(X.T @ X - F.T @ F + λI) W_new = X.T @ Y - F.T @ T` | Stored sums and selected rows |

In exact arithmetic the final equation gives the retained normal equations. Each matrix product is a sum over training rows, so removing a row’s contribution from each sum removes its terms from the fit.

**Numerical limit.** The fixture tests a failure too. With features `[[1], [2**30]]`, targets `[1, 0]`, λ of 1 and the second row removed, float64 rounds the full Gram sum to `2**60`. Subtraction yields zero for the retained Gram entry. The resulting weight is 1 while independent retraining gives 0.5. Keep the mismatch visible. A successful linear solve alone cannot verify deletion.

**Relearning.** The fixture reintroduces only synthetic rows. It takes eight identical full-batch descent steps on the removed rows from each starting point, including the reference. Each step subtracts the same scaled gradient used in the ascent baseline, evaluated at the current weights. The plot compares four fresh inputs at steps zero through eight against the **updated** reference. The reference itself can learn the examples. Training again on retained rows alone would test a different question.

**Costs.** The record counts 15 fit rows, 6 deletion rows, 3 solves, 96 relearning rows and 196 scored probe rows. The last count is four heads times 13 initial probes plus four heads times nine snapshots times four fresh probes. The stored sums take space proportional to the square of the feature count plus features times outputs. The operations differ in cost. Row counts do not measure elapsed time or prove a speedup.

## What remains outside the test

- The fixture changes a deterministic linear head. Any data-dependent normalization or feature extractor would need its own treatment. The match test makes no claim about a language model’s pretraining data or an editor’s skill.
- The original data and weights remain available for comparison. This procedure leaves records, caches and checkpoints in place. Agreement on the measured predictions cannot establish that all training state matches or certify data erasure.
- To evaluate an edit to a language model, include related examples and shared facts as well as independent controls. A temporary intervention alone provides no retained-only training reference.

From the release root, run `.venv/bin/python -B -m unittest discover -s studio/tests -v`.
