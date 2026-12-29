# Audit a cached scaler after removing training rows

`unlearn` asks whether one reuse strategy matches a complete fit on retained rows **and** preserves every original strict hit on retained rows and utility probes. It evaluates a local, numeric [standardizer and ridge classifier](pipeline.md).

```sh
umask 077
owh study run unlearn fruit-run
owh study check fruit-run --expected DIGEST
```

Use a fresh directory. Replace `DIGEST` with the digest saved separately from the run. The check repeats the computation.

The synthetic fruit example removes `tray07`, a tray weighed as one fruit. The scripted choice `stale` gets **8/9 utility hits**. The complete refit gets **9/9**. The missing hit is `p08`. The original classifier missed it too, so the reuse strategy loses no original hit. The outdated count alone already rules out a complete state match. The changed prediction shows why a fresh fit matters in use. Compare `center` too. Refitting the free intercept absorbs the old mean, so the scores match even though the saved scaler and head differ.

## Supply your own cases

Use data you have permission to process. The following converts an [`owh pipeline` CSV](pipeline.md#use-a-private-csv) into a study. The converter preserves input order, IDs and roles. It rejects oversize inputs without sampling.

```sh
owh study sample unlearn > template.json
python - <<'PY'
import json
from pathlib import Path
from wsp_studio.study_unlearn import from_csv

spec = json.loads(Path("template.json").read_text())
spec["inputs"] = from_csv(Path("mine.csv").read_bytes())
with open("mine.json", "x") as stream:
    json.dump(spec, stream, allow_nan=False)
PY
owh study run mine.json mine-run
```

You can also replace `inputs` directly. Here the forgotten row shares its features with a retained example. The refit still classifies `f` correctly. All winners agree with `stale`, yet its class B score on `p` differs by 2/39.

```json
{
  "features": ["x"],
  "rows": [
    {"id": "a", "role": "train",  "label": "A", "x": [0]},
    {"id": "b", "role": "train",  "label": "B", "x": [2]},
    {"id": "f", "role": "forget", "label": "A", "x": [0]},
    {"id": "p", "role": "probe",  "label": "B", "x": [3]}
  ]
}
```

Include 4–128 rows, at least one of each role, 2–16 classes all covered by `train`, and 1–128 distinct features. Use unique IDs and finite numeric values of magnitude at most one million. IDs, labels and feature names use 1–64 ASCII letters, digits, dots, underscores or hyphens, starting with a letter or digit. Reserve `id`, `role` and `label` as metadata columns.

## Choose once and read the evidence

The actor receives four data-dependent flags in `changed`. `count` tests exact inequality. Each of `mean`, `variance` and `scale` is true if the original and retained scalers differ by more than 1e−8 on any feature in that field. For example, `center` keeps the original mean, so a true `mean` flag rules out a match. The packet withholds counts, numeric statistics, feature identities, labels and probe data. Reply with `{"op":"test","arm":"scale"}` or substitute another cached arm. `{"op":"abstain"}` stops before fitting.

| Arm | Scaler | Head training rows |
| --- | --- | --- |
| `parent` | Original | Train and forget |
| `fresh` | Refit | Train |
| `stale` | Original including count | Train |
| `center` | Refit except original mean | Train |
| `scale` | Refit except original variance and divisors | Train |

Only the last three are choices. `stale` always fails the count check after any removal. It provides a simple baseline for seeing whether that discrepancy also affects behavior. A test charges all five fits, scoring and raw-map replays, a separate retained-only ridge solve and comparisons. A numerical cross-check failure stops the run.

- Read `arms` for per-control checks and `cases` for IDs, scores, winners, ties and strict hits. Only a unique correct maximum counts. Ties display the first maximum in sorted class order.
- The `forget` and `retain` groups audit training behavior. Only `utility` rows stay out of both fits. `vs_fresh` and `vs_parent` list gains and losses from each baseline to the control. `protected_losses` lists original hits lost on retain or utility IDs.
- `same_features` lists other IDs with exactly equal numeric vectors regardless of labels. Every ID stays in the totals. `distinct_utility` separately counts probes whose vectors occur just once across all rows.

## Interpret the verdict

Read two checks separately.

1. `arms[chosen].matches_refit` tests agreement with the retained-only fit. The count, winners, ties and strict hits must match exactly. Fitted parameters, raw slopes and intercepts, and scores use absolute tolerance 1e−8.
2. `preservation` counts original and refit hits separately. To support preservation, the original model must have at least one strict hit on retained rows and one on a utility vector unique across all rows. Every original protected hit must survive. Every utility vector must be distinct.

A refit mismatch or any protected loss refutes the joint claim, even with missing baseline hits elsewhere. Otherwise a missing original hit in either required group or overlapping utility probes makes the result inconclusive. For example, if both models miss every probe, they can agree perfectly while providing no evidence of utility preservation. A new hit from the refit cannot supply a missing original hit. Support applies only to the selected control and supplied cases.

This adapts the retraining comparison from [TOFU](https://arxiv.org/abs/2401.06121) and separate utility assessment from [MUSE](https://arxiv.org/abs/2407.06460). It does not run either language model benchmark, measure privacy leakage, certify erasure, delete records or authorize deployment.

## Keep operator data private

With one row removed, training counts and means before and after removal can reveal that row’s full feature vector. The flags still reveal which fields changed beyond tolerance. Repeated observations or outside knowledge can reveal more. Share packets only with authorized actors. The operator’s spec and run directory remain sensitive. They contain raw cases, IDs, outcomes and `unlearn-heads.json`, which preserves all five classifiers and their fitted statistics, including the original.
