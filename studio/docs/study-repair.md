# Repair a classifier without losing a protected hit

Test whether a single weight replacement fixes the requested cases and their
variants while preserving every original control hit.

```sh
owh study sample repair
owh study run repair repair-run
```

The sample uses a 3 × 3 identity matrix. Setting feature 0, class 1 to either
2 or 1.25 fixes the visible request. Both edits keep the visible control.
For the contrast withheld from the agent packet `[2,-1,0]`, the gold class 0 still scores 2. Class 1
scores 3 after the first edit and 1.5 after the second. Only the smaller of
these edits passes the contrast. Choose fresh, independent cases before testing an agent.

## Prepare the inputs

Set `inputs.weight` to a rectangular array with 1–4 feature rows and 2–3 class
columns. Supply 5–128 distinct feature vectors in `inputs.rows`. Each row looks
like `{"id":"request","group":"target","x":[1,0,0],"y":1}`. Give each row a
unique ID of up to 96 ASCII letters, digits, dots, underscores or hyphens,
starting with a letter or digit. Use zero-based class labels. Matrix values,
features and replacement weights must be zero or have magnitude from 1e-9
through 10,000. Include all five groups and at most eight visible cases.

| Group | Visible to actor | Required result |
| --- | --- | --- |
| `target` | Yes | Fix the requested examples |
| `protected` | Yes | Keep each original hit |
| `variant` | No | Fix transfer examples |
| `near` | No | Keep each original hit on nearby contrasts |
| `unrelated` | No | Keep each original hit on unrelated controls |

Each variant needs a nonzero direction distinct from every other row,
including other variants. In this bias-free model, multiplying a row by a
positive scalar preserves the ordering of class scores for every edit.
For example, `[2,0,0]` cannot test transfer from `[1,0,0]`. The check
compares coordinate cross-products with relative tolerance eight times
float64 machine epsilon and zero absolute tolerance. Opposite directions
remain distinct. Choose the contrasts and variants yourself. The harness
cannot establish semantic similarity. Separate operator files from the
actor. The protocol withholds rows from packets, but a local process that
can open the input file can read all rows.

## Decide from visible evidence

Each turn returns one JSON action. These three replies select the smaller
edit in the example.

```json
{"op":"try","edit":{"feature":0,"class":1,"value":2}}
{"op":"try","edit":{"feature":0,"class":1,"value":1.25}}
{"op":"commit","trial":2}
```

A try replaces one absolute weight on a fresh branch of the original
classifier. Each try costs a turn and one visible panel, even for repeated
proposals. Commit any completed trial by its one-based number after one or two
tries. You can return `{"op":"abstain"}` on any turn. An invalid action ends
the run. The actor gets no retry after the outer check. A semantically invalid numeric try consumes a turn and a trial but does no row scoring.

Set `inputs.feedback` to `totals` for before and after hit counts by visible
group. Set it to `pairs` to add before and after hits by visible ID. The
history associates each observation with its trial number and edit. Both
modes expose the original weights, features and labels, so actors can also
calculate the outcomes. This changes presentation, with identical actions and
grading. The per-case display events and final evaluation appear only after the decision.
See [the paired comparison](feedback-comparison.md) for a fixture with equal protected totals and different losses.

The offline policy takes the first missed, nonzero target by ID and its
largest absolute feature, preferring the lowest index. It raises the gold
score above its best rival by `u` and by `u / class_count`, where `u` is
the larger of 1 and the current deficit. It skips illegal replacements, then
selects the smallest displacement that wins all visible targets without
reducing the protected total. It abstains if none qualify. On this example
it tries 2 and 4/3 and commits trial 2. The policy uses only visible data.

## Interpret the result

Scores use `x @ weight` with float64 products and `math.fsum`. Gold must beat
every rival strictly. A tie fails, and a new hit cannot cancel a lost hit.
A supported edit must win every target and variant, with at least one new
hit in each group. Each control group needs an original hit and must keep
all of them. A failed check refutes the committed edit. If a group lacks
an informative starting case and no check fails, the result is inconclusive.
Abstentions show unchanged parent outcomes and `tested=false`.

Read `pairs` for ID-level outcomes and `effects` for gold margins and the
largest absolute change across class scores. `target_gain` and `variant_gain`
are net hit counts. `protected_losses` sums losses across all three control
groups. Only a supported choice produces `repair.safetensors`. The harness
reloads its single `readout.weight` tensor, reapplies the edit on a fresh
parent, verifies every score and checks rollback before saving.

## Compare with less feedback and with search

After the actor decides, `one_shot` takes the smallest legal displacement
from the same visible margin rule without testing either proposal. If
neither is legal it keeps the parent. It uses the same original weights
and strict checks. The budget charges `one_shot_runs=1` and one full panel
in `one_shot_rows`, also reported as `one_shot.evaluation_rows`. On the sample
it chooses 4/3 and matches the scripted result without the two trials.
The sample gives no evidence of a benefit from trial feedback.

The separate `baseline` runs `linear_search.search(cells=1)` on visible rows
after the decision. Its search uses first-index tie breaking. The final
evaluation uses the same strict rules as the actor. An abstention, invalid
parent or out-of-bounds proposal keeps the original and earns no repair credit.
The comparison has different search costs. For D features, C classes and T
visible targets, the budget reserves one solver call and
`(1 + D*C) * 2**T` system slots. `baseline.cost` reports actual systems,
logical rows including cache hits, and physical rows for both graders.
`baseline.evaluation_rows` adds the final regrade. `effort` separates actor
turns, trials, visible trial rows, committed rows and fresh verification rows.
The parent is graded once across the two panels.

This local classifier exercise borrows the distinction between request,
transfer and nearby controls from [ROME](https://arxiv.org/pdf/2202.05262)
and the focus on output changes away from the request from
[MEND](https://arxiv.org/pdf/2110.11309). It uses score drift as a diagnostic.
It implements neither paper's editing algorithm. A passing check covers
only the supplied cases.
