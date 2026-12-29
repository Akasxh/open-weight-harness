# Open Weight Harness score desk

Use the score desk to answer two questions about a classifier. Which cases could have lost a correct answer? Does any **single** edit improve enough target cases while keeping every protected hit?

## Start with the built-in example

With Open Weight Harness installed in a Python 3.12 environment, run

```sh
owh desk scores-demo
cd scores-demo
```

Open `Start.html` in a browser. The folder must be new. You can also generate it with `python -B -m wsp_studio.desk scores-demo`. Both methods write the same two standalone tools, start page, CSV example, panel JSON, format guide and `SHA256SUMS`. No server, model, account or network connection is needed. The terminal commands below use the installed package.

On the start page, switch between **Left**, **Right** and **Both**. The open circle marks the original margin. The filled diamond marks the edit. When they overlap, the margin stayed the same. A margin of zero is a tie.

Choose **Compare edits** and try the split fixes example. The original misses both targets and gets the protected case right. Every column below represents one complete score file.

| Case | Before | Left | Right | Both |
|---|---|---|---|---|
| Target `t1` | Miss | Fixed | Miss | Fixed |
| Target `t2` | Miss | Miss | Fixed | Fixed |
| Protected `p` | Hit | Kept | Kept | Lost on a tie |

At a required gain of two, no candidate qualifies. At one, Left and Right each qualify on their own. The two partial fixes cannot be pooled. Select the protected loss to see the unchanged displayed winner and the zero label gap that costs the hit. Try **Passing example** to see two qualifying alternatives at a gain of two.

[![Net gains against protected losses. The numbered point groups Left and Right.](../docs/assets/compare.png)](../README.md#try-it-without-python)

The horizontal axis shows net target gain. The vertical axis counts protected losses. The heavy segment on the zero-loss line marks qualifying gains. Select a numbered point repeatedly to move through edits with the same result, or use the named rows in the table.

## Compare your own edits

Choose **Change files**. Use one original checkpoint. Give every edit the same cases and the same classes. Choose the minimum gain and the protected cases before examining outcomes.

| Input | First line | What to include |
|---|---|---|
| Labels | `id,group,label` | A unique case ID, `target` or `protected`, and the correct class. Include both groups. |
| Before | `id,red,blue` | One score per class. Use your own class names and put larger scores on better predictions. |
| After | Same classes as Before | One complete file per candidate. Select 1–16 after files together. |

Row order and class order may differ. IDs are case sensitive. `1` and `01` remain distinct. The browser accepts plain unquoted CSV with anonymous ASCII IDs, 2–4,096 labeled cases, 2–128 classes, at most 131,072 scores per table and 4 MiB per file. Use the on-page format guide for the exact decimal and input rules.

A strict hit requires the correct class to score higher than every rival. **Net gain** equals targets fixed minus target hits lost. Any loss of a previously correct protected answer disqualifies the edit, even if a different protected answer improved. If the original had no protected hits, the protection check has nothing to preserve. **After ties** counts tied top scores in the candidate file. The **Ties** case filter includes ties on either side.

Use **Show file names** to check which file corresponds to each numbered edit. **Save private JSON** writes the current threshold, case IDs and hit flags with one job, a hold rival and no sign test. Save the file order separately. The JSON omits source filenames, class names and raw scores.

## Inspect a pair when labels are scarce

Open **Inspect scores** with `Data/example/before.csv` and `Data/example/both.csv`. Select strict scoring. The tool suggests `t2` because it has the largest original lead among possible losses. Its independent label is `blue`. This case improved, but two cases remain unresolved, including the protected loss on `p`.

Select `p` and switch to **Margins**. The original correct class goes from +2 to 0. The same class can still win a tie-break after it loses its unique lead. For your own files, check an independent label or skip before reviewing the proposed case. Skipping leaves it unresolved.

The equivalent terminal check is

```sh
owh-check-one --endpoint strict Data/example/before.csv Data/example/both.csv
```

Enter `blue` for this example. For your data, use a label from a separate source or press Enter to skip. The optional `--endpoint winner` rule resolves ties in the before file’s class order. Use the same rule throughout a comparison.

Exit 0 means no possible loss or no loss on the single checked case. Exit 1 confirms a loss, 2 indicates an input error and 3 means the check was skipped. Read the `unresolved` count before drawing a conclusion.

## Reproduce the panel from CSV

From the directory containing `Start.html`, run

```sh
d=Data/example
owh-panel "$d/checked.json" --details
owh-from-scores "$d/labels.csv" "$d/before.csv" \
  edit01="$d/left.csv" edit02="$d/right.csv" edit03="$d/both.csv" \
  --job job --min-gain 2 --out rebuilt.json
owh-panel rebuilt.json --details
cmp "$d/checked.json" rebuilt.json
```

Both reports should say `BLOCKED`. The generated JSON should be byte-for-byte identical to `checked.json`. Give the converter a fresh output path each time. A browser export can also be passed directly to `owh-panel`.

The converter accepts up to 64 named candidates. It defaults to a minimum gain of **one**. The browser starts at **two**. Pass the same threshold explicitly. Keep source files fixed during conversion. The converter checks file identity and contents and reports digests in argument order. Keep provenance, checkpoint hashes, failed attempts and costs separately.

## Interpret a panel

Use `Data/FORMAT.md` in the generated folder for the complete `owh-panel-1` JSON contract. Each job needs one independently deployable choice. Cases sharing a patch belong in the same job. If jobs compete for a common budget or require a shared choice, this calculator cannot establish feasibility.

| Verdict | Meaning for the supplied options and required rivals |
|---|---|
| `OPEN` | A choice based on measured options can meet every comparison. |
| `BLOCKED` | Even the optimistic upper bound fails a required comparison. |
| `UNKNOWN` | An unresolved option or a missing rival result could change the verdict. |

A completed calculation returns exit 0. Add `--require-open` for exit 1 on `BLOCKED` or `UNKNOWN`. Invalid input returns exit 2. Use `--details` only in a private terminal. The shorter report omits individual job, case and action IDs but still includes rival names.

## Keep the scope clear

Use trusted local files and anonymous IDs. Clear the browser tools after use. Clearing a page leaves any downloaded files intact. The tools cannot authenticate a checkpoint, determine which attempts were omitted, predict what an editor will find, establish privacy or certify that a training record was erased.
