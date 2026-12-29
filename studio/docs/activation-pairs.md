# Run a patch study from a PyTorch classifier

The [worked example](../examples/activation_pairs.py) starts with token IDs, captures the input to a classifier’s final layer and checks the study’s predictions against temporary patches in the running model. It uses two CPU modules with hand-set weights. No checkpoint or network access is needed.

From the source checkout with the `torch` extra installed, choose a new private output directory.

```sh
umask 077
PYTHONPATH=. python -B studio/examples/activation_pairs.py sensor-run
```

Expect `AB passed the two-way check on 2 of 2 transfer pairs.` Keep the receipt digest outside the run directory. Open `sensor-run/report.html` and inspect `sensor-run/result.json` for individual logits.

## Check a prediction by hand

The two tokens represent left and right sensors. Discovery uses equal strengths and transfer uses unequal strengths. On `d1`, class 0 scores `A + B − 5` and class 1 scores zero. Class 2 depends on the control features.

| Intervention on the corrupt input | Class 0 | Class 1 | Class 2 |
| --- | ---: | ---: | ---: |
| None | −5 | 0 | −3.5 |
| Restore A | −2 | 0 | −3.5 |
| Restore B | −2 | 0 | −3.5 |
| Restore both | 1 | 0 | −3.5 |
| Restore both controls | −5 | 0 | −2.5 |

Only AB restores class 0. Each feature adds three points. The margin interaction is zero.

## Adapt the example

1. Pass a dedicated eager CPU model in evaluation mode to `run_study`. The example expects `input_ids`, a biased `nn.Linear` named `readout` operating on `[batch, time, features]` and logits for the last position. It copies the full state to check restoration. Start small.
2. Replace `PAIRS`, `SITES` and the target and foil indices in `capture`. Freeze unique assignments and disjoint template families before running. Align tokens by meaning and position. The example has no padding. [The trace adapter](torch-sites.md) requires explicit permission for different token IDs and records states **before** substitution.
3. Confirm the exported layer covers every remaining operation. If the model pools positions, adds a residual or normalizes after the chosen boundary, move the capture or implement and test a suitable suffix. These small integers and fractions allow exact comparisons. Other weights can introduce rounding differences. Resolve any disagreement before interpreting the study.

The script captures unpatched endpoints for both splits upfront. It checks live discovery patches before planning and live transfer patches only after nomination. The complete example adds 72 model forwards outside the [patch study](study-patch.md). The study and `Study.check` each evaluate the exported suffix 72 times. Replay verifies the frozen vectors and suffix. Rerun the example in a new directory to check the original model again. Keep the plan private because it includes activations and readout weights.
