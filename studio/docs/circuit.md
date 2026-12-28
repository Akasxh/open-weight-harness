# Which hidden channel changed the answer?

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md)

Swapping two hidden channels leaves linear centered kernel alignment (CKA) at **1.0**. This fixture still changes three answers. Follow a single intervention from a clean activation to an editable weight, then check every prediction after applying and reversing the repair.

## Run the offline example

In a fresh folder, create a display record and save a separate patch containing only synthetic weights.

```sh
python -B - <<'PY'
from pathlib import Path
import numpy as np
from wsp_studio import Run
from wsp_studio.circuit import demo
from wsp_studio.tensors import Patch, Weights

with Run(Path("owh-demo"), task="circuit", title="Trace a hidden swap",
         model="3 → 4 → 2 ReLU", actor="Script", kind="Fixture",
         goal="Repair the planted swap and verify rollback.") as run:
    proposal = demo(run)

print(run.path)
for event in run.data()["events"]:
    print(event["title"], event["metrics"])

path = run.path.with_suffix(".patch")
proposal.save(path)
patch = Patch.load(path)
state = Weights({
    "input.weight": np.array([[0., 0, 0, 1], [0, 1, -1, 0], [1, 0, 0, 0]]),
    "readout.weight": np.array([[0., 2], [1, 0], [0, 1], [.5, .5]]),
})
with state.branch(patch):
    assert state.digest == patch.result
    print("Repaired input weights", state["input.weight"])
assert state.digest == patch.parent
PY
```

The patch binds both weight matrices, including the unchanged readout. The saved archive contains the changed matrix before and after the edit. Keep real weight archives separate from public displays. The script needs only NumPy and Open Weight Harness.

## Read the trace

The two layers compute `h = maximum(x @ input_weight, 0)` and `logits = h @ readout_weight`. The score is the assigned label's logit minus the other logit. Higher is better.

1. **Inspect the hidden states.** The damaged network exchanges h0 and h3. For centered activations H and a column permutation P, `(H @ P) @ (H @ P).T` equals `H @ H.T`. The two Gram matrices agree exactly here. The fixed readout adds twice h0 to class 1 and adds half h3 to both classes. Only h0 of this pair affects the margin.
2. **Patch one channel.** Start each trial from the damaged activations. On target T1 the clean margin is 2 and the damaged margin is −2. Replacing h0 raises the margin by 4. Replacing h3 changes both logits equally. The h0 patch closes the gap on all three targets.
3. **Ablate and perturb.** Zero each intact channel in turn. Removing h0 reduces the mean target margin by 4⅓. The local slope plot measures how a small shift to the damaged channel changes the score. The slope can be large even when the activation is zero.
4. **Edit the weights.** Rank channels by mean target gain. The target traces of h0 and h3 match in both directions after exchange. Apply that candidate column swap to a working copy, then run from the original inputs without substituting activations.
5. **Check the side effects.** All three misses become correct. All four protected predictions stay correct, but three protected margins change. Both weight matrices and every logit match the intact fixture. Rollback restores the damaged digest and all seven outputs.

Four full passes over seven rows cost 28 `forwards`. The readout runs on seven rows for six patch evaluations, five ablation evaluations and eight finite differences, totaling 133 `suffix_forwards`. These are distinct units. They include the clean and damaged score evaluations used by the scans.

This is a scripted example with a known fault family and aligned clean activations. Comparing the two weight matrices directly also exposes this swap. Patching measures one intervention with a fixed downstream calculation. It cannot establish a unique circuit, generalization to fresh inputs or any advantage for an editor.

## Supply your own activation arrays

```python
import numpy as np
from wsp_studio.circuit import (
    ablation_scan, capture, contributions, linear_cka, patch_scan, sensitivity,
)

clean = capture({"hidden": np.array([[3., -2.], [1., -1.], [2., 1.]])})
damaged = capture({"hidden": np.zeros((3, 2))})
a, b = clean["hidden"], damaged["hidden"]
readout = np.array([1., 1.])

def score(hidden):
    return hidden @ readout

trial = patch_scan(a, b, score)
print(trial.effect)
print(trial.recovery.tolist())  # [[3.0, -2.0], [None, None], [2/3, 1/3]]
print(ablation_scan(a, score).effect)
np.testing.assert_allclose(contributions(a, readout).sum(-1), score(a))
np.testing.assert_allclose(sensitivity(a, score), np.ones_like(a))
assert linear_cka(a, b) is None  # A constant representation has zero centered norm.
```

- `capture` makes read-only copies of named, finite arrays with a shared case count. Preserve case, token and label order yourself. The API checks shapes and cannot detect a row permutation.
- Give `patch_scan` and `ablation_scan` a deterministic callback that recomputes the downstream operations and returns one finite scalar per case. Keep other inputs fixed across trials. Disable dropout and avoid operations that mix cases. Use a negative loss if smaller loss is better.
- Default scans change one feature at a time. For a `[case, token, feature]` tensor, `axis=1, indices=[4, 2]` changes all features at token 4, then all at token 2. `Scan.indices` gives the column order. `scores` and `effect` have shape `[case, selected component]`. Effects subtract the unmodified baseline. Zero ablation can create unusual states.
- For each patch, recovery is `effect / (clean_score - damaged_score)`. It can exceed 1 or go negative. The denominator must exceed `atol + rtol * max(abs(clean_score), abs(damaged_score))`, with defaults `1e-8` and `1e-6`. Otherwise the entry is masked. Report the eligible count using `trial.recovery.count(axis=0)` and keep the raw effects for every row. Ablation has no recovery field value.
- `contributions` multiplies activations by linear readout weights or a logit contrast. Sum over the last dimension and add any bias separately. `sensitivity` shifts the entire selected slice by ±`step` in float64. Check several step sizes near sharp nonlinearities.
- For K selected components, patching calls the callback K + 2 times, ablation K + 1 and sensitivity 2K. The scans process one intervention at a time. Limit `indices` for wide activations. `linear_cka` accepts two aligned 2D matrices with different feature counts and uses sample Gram matrices when either width exceeds the number of cases.

From the release root, run `.venv/bin/python -B -m unittest discover -s studio/tests -v`.
