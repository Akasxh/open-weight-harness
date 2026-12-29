# Find losses hidden by average accuracy

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md)

`owh scores` compares two local CSVs of class scores against a label manifest. Each row has one correct class. Higher scores win. It reads saved scores offline without running a model or contacting a service.

## Try a four-case review

Use a fresh directory and the installed Open Weight Harness CLI.

```sh
owh scores sample example
owh scores example/labels.csv example/before.csv example/after.csv --out review
```

Open `review/report.html` and filter the paired results to losses. The strict hit count stays at **2 of 4**. The protected group also stays at 1 of 2. Inspect `review/report.json` for the individual margins.

| ID | Gold | Before → after | What changed |
|---|---|---|---|
| `01` | red | red → red | A tie with blue cuts the margin from 1 to 0. The greedy choice stays red but the strict win is lost. |
| `1` | blue | red → blue | A new strict win offsets that loss. |
| `03` | green | red → blue | Both answers miss. |
| `4` | green | green → green | The strict win survives. |

Add `--fail-on-loss` to stop a pipeline on **any** lost strict win. This example prints the full JSON report and exits 1.

```sh
owh scores example/labels.csv example/before.csv example/after.csv --fail-on-loss
```

## Supply your own tables

Keep the manifest fixed across both evaluations. The header must be exactly `id,group,label`. A group is a slice you want to check separately. Each case belongs to one group.

```csv
id,group,label
01,protected,red
1,protected,blue
```

Each score table starts with `id` followed by the class names. For example, a before table could contain these scores.

```csv
id,red,blue,green
1,5,1,0
01,3,2,0
```

The after table can reorder both rows and columns.

```csv
id,green,blue,red
01,1,3,3
1,0,5,2
```

All three files must contain exactly the same IDs, once each. Matching uses the exact text. `01` and `1` are different IDs. Both score files need the same distinct class names, and every gold label must name a column. Logits and probabilities both work. Convert any scores where lower is better before comparing.

- Supply regular UTF-8 CSV files up to 16 MiB each. An initial UTF-8 BOM is accepted. Symlinks, blank records and unequal row widths are rejected.
- Use 1–4,096 data rows and 2–128 classes. IDs, groups, labels and class names must be printable, 1–96 characters long and free of leading or trailing whitespace. The column name `id` is reserved.
- Scores must be finite decimals up to 64 characters, optionally signed or in scientific notation. Each score must retain its decimal value through Python's `float` conversion and shortest string representation. For instance, `0.10` passes and `1.00000000000000001` fails because it would collapse to `1.0`. Margins use float64 arithmetic and must stay finite.

## Read the result

The margin is the true class score minus its strongest competitor. A strict hit requires a positive margin. Any tie at the highest score is flagged, even if the true class ranks below the tie. The **before** column order breaks greedy ties in both tables. Class order in the second file cannot silently change the comparison.

`rows` follows manifest order and includes the ID, group, label and each side's winner, hit, tie and margin. Both `total` and every entry of `groups` include counts, net gain and ID lists for strict hits, gains, losses, ties and changed greedy winners. `wrong_to_wrong` lists changed winners on two strict misses. `hidden` means a loss occurred while the strict hit count stayed flat or increased. The loss flag applies across all groups, regardless of net gain.

By default the command writes JSON to stdout only. `--out` requires a new directory under an existing parent. It also writes `report.json`, one Open Weight Harness run under `display/` and an interactive offline `report.html`. The timeline shows up to 384 pairs per step. JSON includes the run ID, stream head and HTML digest. **Keep results private.** The HTML and timeline include IDs, group names and outcomes. JSON also contains labels, predicted classes and margins. The comparison cannot establish where scores came from or how a model behaves on other inputs.

Exit 0 means the command completed and any requested loss check passed. Exit 1 means `--fail-on-loss` found at least one loss. Exit 2 means an input or operation error. Validation precedes output creation.

For the Python interface, call `wsp_studio.score_tables.compare(labels, before, after, out=None)` with file paths. It returns the report dictionary. Use `report["total"]["losses"]` to enforce your own policy.

## Record which files were compared

Adding seven to every score in the example's after table leaves all winners and margins unchanged. To distinguish those files, request a provenance record. The three IDs below are optional examples.

```sh
owh scores example/labels.csv example/before.csv example/after.csv \
  --provenance --before-checkpoint base-1 --after-checkpoint child-2 \
  --evaluator-revision rev.3 --out audit
```

The JSON on stdout and in `audit/report.json` includes `provenance` with schema `owh.scores.provenance.v1`. The default report format stays the same without `--provenance`.

- `inputs.labels`, `inputs.before` and `inputs.after` each contain `bytes` and the lowercase `sha256` of the exact bytes parsed. A BOM, line ending or row order change affects the digest. To check a file later, compare its digest from `shasum -a 256 example/after.csv` with `provenance.inputs.after.sha256`.
- `operator_asserted` contains only the supplied `before_checkpoint`, `after_checkpoint` and `evaluator_revision`. The tool cannot verify these claims or identify a model from scores. Use each option once with `--provenance`. Use 1–96 ASCII characters, starting with a letter or digit and continuing with letters, digits, dots, underscores, colons or hyphens. Keep paths and secrets out of IDs.
- `flags` records `fail_on_loss` and `export`. `limits` records the caps on CSV bytes, rows, classes, name length and score length. The HTML and timeline omit the provenance record.

Use trusted directories and stop writers before comparing. OWH checks file identity, size and timestamps around each read and again before export. These checks cannot lock files or authenticate the report. Keep a trusted copy separately.

For Python, pass `provenance=True` to `compare` and supply any of `before_checkpoint`, `after_checkpoint` or `evaluator_revision` as keyword arguments. The CLI loss gate stays off in Python.
