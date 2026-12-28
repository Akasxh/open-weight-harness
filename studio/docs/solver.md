# Find a sparse edit for a small classifier

[Weightloom setup](../../README.md) · [Task catalog](../README.md)

Use `weightloom solve` to search a linear classifier on your own labeled rows.
The solver is a deterministic Python script. It runs locally, requires NumPy
and makes no model calls.

## Try the four-row example

Run these commands from a working directory where you can create a new folder.

```sh
scratch=$(mktemp -d)
weightloom host-sample "$scratch/task.json"
weightloom solve "$scratch/task.json" "$scratch/solve" --cells 1
weightloom solve "$scratch/task.json" "$scratch/solve" --check
```

The example replaces feature 0, class 0 with `-0.25`. Target hits go from
0/1 to 1/1. The same two protected rows stay correct. Open
`$scratch/solve/report.html` to inspect the per-row transitions, selected
weight change and cost of the search. Add `--watch` to the first solve command
to open the live loopback viewer. After the decision, press Ctrl-C to close it.

The command prints a JSON summary. Keep its `receipt_sha256` separately.
Use it to pin a later check to the exact run you saw.

```sh
weightloom solve "$scratch/task.json" "$scratch/solve" --check --receipt-sha256 "$HASH"
```

Set `HASH` to your saved digest. Without that digest, the check establishes
internal consistency. A local file hash cannot authenticate the operator.

## Supply a task

Use the [version 1 host schema](host.md#bring-your-own-rows) with 1–4 features,
2–3 classes and 2–8 rows total. Include at least one `target` row and one
`protected` row. Keep IDs unique even if feature vectors repeat. Tiny integer
weights and features work well. All scores use the supplied rows.

```text
weightloom solve FILE OUT [--cells 1|2] [--watch]
weightloom solve FILE OUT --check [--receipt-sha256 HASH]
```

Choose a fresh `OUT` for each search. The default limit is two changed cells.
Each edit is `[feature_index, class_index, replacement_value]` using zero-based
indices and absolute values. The original file stays unchanged. A check uses
the recorded limit and writes nothing.

| Exit | Outcome | What to use |
| --- | --- | --- |
| 0 | Verified save | The new head and reversible patch in `OUT/operator/` |
| 1 | Verified abstention | The recount and report. No head or patch was exported. |
| 2 | Input, execution or verification failure | Withhold all artifacts, including any partial host export. |

A save requires a strict increase in total target hits and zero losses among
originally correct protected IDs. A gain on another protected row cannot
cancel a loss. The guarantee covers only these assignments.

## What the solver checks

For every allowed set of cells and every subset of target IDs, the script
writes the conditions for those targets and the originally correct protected
rows to win. A tie goes to the lowest class index. The solver intersects the
resulting open and closed bounds with exact fractions and rounds one witness
per feasible region to float64. NumPy and a scalar sum must agree on every
predicted class. Among verified witnesses the script prefers more target hits,
then fewer replacements, then the first witness in deterministic order.
Rounding can spoil a witness. Abstention leaves open whether another
floating-point edit could pass.

The host receives at most one trial. It scores the original, trial and
reloaded export on all rows. On abstention it scores only the original.
Weightloom replays the host log, verifies the saved patch in both directions
and independently recomputes the original and final predictions.
A subsequent `--check` repeats the search and verification, checks both
event streams and rebuilds the report in memory. Use the same Weightloom
version and numerical environment for replay.

## Python API

Run this from the directory containing your `task.json`, or pass its full path to both functions.

```python
from wsp_studio.linear_lab import run, check

result = run("task.json", "new-solve", cells=2, watch=False)
verified = check("task.json", "new-solve", expected=result["receipt_sha256"])
print(verified["decision"], verified["counts"]["groups"])
print(verified["cost"], verified["check_cost"])
```

Both functions return a verification summary for a save or an abstention.
Failures raise exceptions. `cost.search` includes all coordinate sets, systems,
constraint rows and projected inequalities. Its `logical_rows` counts a full
panel for the original and every feasible witness, including cache hits and
failed or discarded witnesses. Its `physical_rows` counts rows started by
NumPy and the independent scalar scorer separately. Constraint rows measure
inequality construction and are reported separately from scoring.

`cost.host` tracks the submitted session. `cost.verification` adds host replay
and the final scalar recount. The top-level row counts inside `cost` include
all three stages. `check_cost` reports the extra work of one read-only check.
For the one-cell example, the initial run charges 64 logical rows and 72
physical rows. The later check adds 52 logical rows and 60 physical rows.

Keep `OUT` private. It contains the full task snapshot, both receipts and
any exported weights. The two streams under `display/` and the standalone
report use ordinal row IDs. They still reveal correctness transitions,
counts and weight changes. Review them before sharing.
