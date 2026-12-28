# Find a matching prefix for a vocabulary swap

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md)

Given an unchanged batch, `wsp_studio.twins.plan` looks for the original row whose token IDs reproduce the **active input lookups** of a proposed [two-row vocabulary exchange](vocabulary.md). It uses NumPy, performs no inference and never tokenizes text.

A donor is a candidate for reusing **baseline** scores. Look up that donor's original final-position score vector, then exchange the two selected output columns once. A missing donor requires physical evaluation. A found donor still needs verification against the physical edit.

## Try a five-row batch

```python
from wsp_studio.twins import plan

ids = [
    [0, 2, 4],
    [0, 3, 4],
    [0, 2, 4],  # duplicate of the first row
    [0, 7, 4],  # neither target is visible
    [0, 2, 5],  # no matching [0, 3, 5]
]
mask = [[0, 1, 1]] * len(ids)
p = plan(ids, mask, 2, 3, scope="shared", tied=True)
assert p.donors == (1, 0, 1, 3, None)
assert p.missing == (4,)
assert p.exposed == (True, True, True, False, True)
assert p.positions == ((0, 0, 1),) * 5
p.validate(ids, mask, position_ids=p.positions)

independent = plan(ids, mask, 2, 3, scope="output_only", tied=True)
assert independent.donors == (0, 1, 2, 3, 4)
```

All indices are zero-based. The duplicate at index 2 and the original at index 0 both point to index 1. When several matching donors exist, the first one wins. Every assignment remains a separate evaluation case. Never use `None` to index an array or silently replace it with the original row.

## Why the lookup works

Suppose the output and input tables share storage and a shared edit exchanges rows *a* and *b*. Each active occurrence of *a* now retrieves the original embedding of *b*, and vice versa. If an original prefix has exactly those exchanged IDs, its hidden state is a candidate for the edited prefix. The output table also changes, which is why the two output columns must still be exchanged.

| Input path | Donor rule |
|---|---|
| `scope="output_only"`, or `tied=False` | Use the row itself because input lookups stay fixed. |
| Shared, tied, neither target visible | Use the row itself even if duplicates exist. |
| Shared, tied, target visible | Exchange **every** active occurrence simultaneously. Find the first exact physical match, or return `None`. |

Use the actual storage relation from `vocabulary.inspect(model).tied` or a validated recipe's `parent.tied`. Check that both token IDs are in the model vocabulary. The planner has no vocabulary file or model dimensions.

A text substitution can produce extra tokens or change neighboring tokens. For example, replacing ID 2 in `[2, 9]` requires exactly `[3, 9]`. A candidate tokenized as `[7, 3, 9]` fails the lookup even if its decoded words look right.

## What must stay fixed

- Pass rectangular CPU arrays or nested sequences of nonnegative integer IDs and an explicit binary attention mask with the same shape. Each mask row has zero or more leading zeros followed by at least one 1. Use up to 4,096 rows, 8,192 columns and 1,048,576 total slots. The two selected IDs must be distinct nonnegative Python integers fitting signed 64 bits.
- Positions start at zero on the first visible token. Masked positions also use zero. Optional `position_ids` must match the cumulative mask minus one clamped at zero. Within one fixed-width batch, visible length determines the entire mask and position sequence.
- Padding IDs stay in the lookup key, even when a selected ID doubles as padding. Only active occurrences count toward `exposed`. This assumes attention fully isolates masked positions. A shared exchange can still change an embedding at a masked slot.
- Keep `p.digest` with the baseline cache. It binds the ordered batch, mask, positions, matrix shapes, dtypes and strides, sorted pair, scope and tie state. `p.validate(ids, mask, position_ids=...)` raises on batch drift. A different padding width, reordered rows or changed context can invalidate a same-shaped cache. When the scope, tie or pair changes, build a fresh plan.
- Bind the model revision, actual weight digests, tokenizer, runtime, scoring position and external assignment order separately. These are outside the plan. A batch digest can identify repeated inputs, so keep it private where needed.

This reasoning assumes ordinary token embeddings, a biasless linear output head, fixed evaluation mode, deterministic row-independent computation and no other way to read token IDs. Model state, routing, precision and batch arithmetic can all affect actual scores. If those assumptions are uncertain, evaluate the physical branch. For a verification run keep the full batch layout, compare every available forecast against its own row, report missing rows separately and retain failures in the denominator. Rebatching only the missing rows can change numerical behavior.
