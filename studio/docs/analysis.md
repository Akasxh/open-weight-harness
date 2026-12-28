# Which predictions actually changed?

[Weightloom setup](../../README.md) · [Task catalog](../README.md)

Averaging two accuracies hides the IDs that changed sides. Start with an explicit population, attach a role to every case and compare the same IDs in every branch. These tools run locally on the rows you supply. They do not need a model or an editor.

## Compare two branches

```sh
weightloom analyze predictions <<'JSON'
{
  "groups":{"a":"target","b":"protect","c":"target","d":"protect"},
  "labels":{"a":1,"b":1,"c":1,"d":0},
  "before":{"a":0,"b":1,"c":0,"d":0},
  "after":{"a":1,"b":0,"c":2,"d":null}
}
JSON
```

`a` is repaired, `b` is lost and `c` changes from one wrong answer to another. `d` is ungraded. Check `counts` by role, `changed_ids` for label changes and `wrong_to_wrong_ids` for movement hidden by accuracy. A missing key is an error. A null prediction is explicit uncertainty. Preserve its cost. Use a stable identifier with no personal data.

## Does the combination matter?

Run each of the four conditions from the same parent with the same scoring rules. Keep the pairing intact even when an edit failed to improve the average.

```sh
weightloom analyze factorial <<'JSON'
{
  "groups":{"a":"target","b":"protect"},
  "base":{"a":false,"b":true},
  "left":{"a":false,"b":true},
  "right":{"a":false,"b":true},
  "both":{"a":true,"b":false},
  "margins":[{"a":-3,"b":3},{"a":-2,"b":1},{"a":-1,"b":1},{"a":2,"b":-1}]
}
JSON
```

Read the four bits as **base, left, right, both**. `0001` identifies `a`, rescued only in combination. `1110` identifies `b`, lost only in combination. Both endpoints have one correct prediction overall. `interaction` is the signed margin difference `both − left − right + base`, here 2 and 0. Even an additive margin can cross a decision threshold. The four conditions alone do not identify a neural circuit or show that an editor could find these interventions.

The Python functions `wsp_studio.evidence.predictions` and `factorial` accept the same keyword arguments. `margins` is optional. Supply four finite, aligned maps if using it. Inputs are bounded at 4,096 unique assignments and the CLI accepts at most 1 MiB of JSON. The [event guide](agents.md) explains how to send pairs to the viewer.

## Rank coordinates for a two-token contrast

Use balanced calibration examples. Save another set for verification. `hidden` contains the vectors *after* the last normalization, one per example. `unembedding` has the two corresponding output rows. Label the first token +1 and the second −1. `gain` contains the learned normalization scales.

```python
from wsp_studio.contrast import select

plan = select(
    hidden=[[1, -2, -2, -1, 5], [-1, 2, 2, 1, -5]],
    unembedding=[[7, 1, 1, 1, -8], [0, 0, 0, 0, 0]],
    labels=[1, -1], gain=[1, 1, 1, 2, 0], limit=2,
)
assert plan.adverse == (1, 2)
assert plan.single == (1,)
assert plan.weight == (0, 3)
assert plan.distinct
```

`adverse` ranks the most negative mean signed contributions among live coordinates. `single` keeps just the first. `weight` ranks by absolute scale times output-row difference at the same width. No adverse features is a legitimate result. Compare the original, all three alternatives and a matched control. A repeated plan gives no additional contrast.

On a separate, trusted CPU model with an ordinary diagonal last normalization and no shared read paths, `zero_parameters(model, path, plan.adverse)` proposes edits to the gains and any nonzero shifts. Enter `with apply_set(model, patches)` to evaluate, then check a restored forward and a fresh reload. Both helpers live in `wsp_studio.contrast`. Record subgroup losses, unrestricted top-token changes and scores with sign and scale. A better mean margin can hide a shift toward just one label.

See [module traces](torch-sites.md), [weight edits](torch-edit.md), [cached readout](final-head.md) and [one-dimensional feasibility](readout.md).
