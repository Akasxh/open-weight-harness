# Open Weight Harness score desk

Compare classifier scores before and after a weight edit. Files stay in the browser.

| Inputs | Tool |
|---|---|
| Labels, original scores and 1–16 edits | **Compare edits** measures target gains and protected losses. |
| Original and edited scores | **Inspect scores** lists possible losses. Supply an independent label to check one. |

Unzip the [score desk](https://github.com/Akasxh/open-weight-harness/releases/download/v1.2.0/open-weight-harness-desk-1.2.0.zip) and open `Start.html`. With the Python package installed, generate the same tools in a new directory.

```sh
owh desk scores-demo
cd scores-demo
```

The browser pages work offline with JavaScript. The commands below run from the directory containing `Start.html`.

## Compare your own edits

Open **Compare edits**. Use the same checkpoint, cases and classes for every candidate. Set the minimum gain and protected cases before reviewing results.

| Input | First line | What to include |
|---|---|---|
| Labels | `id,group,label` | A unique case ID, `target` or `protected`, and the correct class. Include both groups. |
| Before | `id,red,blue` | One score per class. Use your own class names and put larger scores on better predictions. |
| After | Same classes as Before | One complete file per candidate. Select 1–16 after files together. |

Row order and class order may differ. IDs are case sensitive. `1` and `01` remain distinct. The browser accepts plain unquoted CSV with anonymous ASCII IDs, 2–4,096 labeled cases, 2–128 classes, at most 131,072 scores per table and 4 MiB per file. Use the on-page format guide for the exact decimal and input rules.

A strict hit requires the correct class to score higher than every rival. The [classifier host](docs/host.md) uses a separate rule that breaks ties by lowest class index. **Net gain** equals targets fixed minus target hits lost. Any loss of a previously correct protected answer disqualifies the edit, even if a different protected answer improved. If the original had no protected hits, the protection check has nothing to preserve. **After ties** counts tied top scores in the candidate file. The **Ties** case filter includes ties on either side.

Use **Show file names** to check which file corresponds to each numbered edit. **Save private JSON** writes the current threshold, case IDs and hit flags with one job, a hold rival and no sign test. Save the file order separately. The JSON omits source filenames, class names and raw scores.

### Example scores

Choose **Compare example edits** from the start page or **Example · 3 edits** on the comparison page. The examples are available when no input files are selected. **Clear** resets the page.

[![The combined edit gains two target hits but loses the protected case. The numbered point groups Left and Right.](../docs/assets/compare.png)](../README.md#try-it-without-python)

The horizontal axis shows net target gain. The vertical axis counts protected losses. The heavy line marks qualifying gains at zero losses. Select a numbered point to cycle through overlapping edits.

In this example, the combined edit brings case `p` from a margin of +2 to a tie. **Top scores** shows **Tie · red 2, blue 2**. The protected label `red` loses its strict hit. Neither single edit reaches the required gain of 2. Set the gain to 1 and **Left** and **Right** each qualify. Results are per edit. Gains from separate edits cannot be pooled.

## Inspect scores without labels

Open **Inspect scores**, choose the before and after files, and select **Compare files**. A possible loss is a case where a previously winning class could have been correct. Check a label from an independent source. Changing the scoring rule clears the check.

For the bundled `Data/example/before.csv` and `Data/example/both.csv` files, use strict scoring. The tool suggests `t2` because it has the largest original lead among possible losses. Its independent label is `blue`. This case improved, but two cases remain unresolved, including the protected loss on `p`.

Select `p` and switch to **Margins**. The original correct class goes from +2 to 0. Both pages list tied classes and their scores in Before column order. For more than three tied classes, expand the row to read the rest. **Resolved winner** shows the tie-break separately. It selects `red` on case `p`. Skipping the label check leaves that case unresolved.

To run the same check in the terminal, use the example files.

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

## Limits

Use trusted local files and anonymous IDs. Clear the browser tools after use. Clearing a page leaves any downloaded files intact. The tools cannot authenticate a checkpoint, determine which attempts were omitted, predict what an editor will find, establish privacy or certify that a training record was erased.
