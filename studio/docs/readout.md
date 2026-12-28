# Can one edit scale fix the target and preserve the controls?

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md)

Use `wsp_studio.readout.analyze` on **your own rows with fixed features**.
It finds the open interval of scales where a requested class beats every competitor
and intersects those intervals across the mandatory IDs. It also reports the
outcomes at one scale you supply. It makes no model calls and writes no weights.

## A repair that costs a control

Take a two-class head with one input feature equal to 1 in both cases. Its base
weights are `[[0], [1]]`. Add `alpha * [[2], [0]]`. The editor wants class 0 for
the target and class 1 for the control. The rows share the same feature, so
moving this weight helps one at the expense of the other.

```python
from fractions import Fraction
from wsp_studio.readout import analyze

expected = {
    "fix":  {"group": "target",  "gold": 0},
    "keep": {"group": "control", "gold": 1},
}
rows = [
    dict(id="fix",  group="target",  base=[0, 1], delta=[2, 0]),
    dict(id="keep", group="control", base=[0, 1], delta=[2, 0]),
]
result = analyze(rows, expected=expected, alpha=1)
assert result["counts"]["total"]["fixed"] == 1
assert result["counts"]["total"]["lost"] == 1
assert result["joint"]["feasible"] is False
assert result["joint"]["lower"] == dict(id="fix", competitor=1, at="1/2")
assert result["joint"]["upper"] == dict(id="keep", competitor=0, at="1/2")

tie = analyze(rows, expected=expected, alpha=Fraction(1, 2))
assert tie["counts"]["total"]["after_correct"] == 0
```

The target needs `2 * alpha > 1`. The control needs `2 * alpha < 1`. At 1/2
both tie. No scale can meet both requirements, even though the total number
correct stays the same between 0 and 1. For this example the editor needs
a feature that separates these two cases.

## From a weight change to rows

For an output-by-input matrix `W`, bias `b`, proposed change `D` and fixed
feature vector `x`, compute `base = W @ x + b` and `delta = D @ x`.
Add a proposed bias change to `delta` if needed. Use `.tolist()` on NumPy vectors.
Supply the full class order for every row. Omitting competitors changes the
question. Logits at two settings alone cannot establish linearity of a hidden
layer edit, a quantized update or a model with changing features.

- Freeze the manifest, class order, direction and mandatory IDs before use.
  The manifest maps each unique ID to exactly `group` and zero-based `gold`.
  Supply one row with `id`, `group`, `base` and `delta` for each ID in any order.
  IDs and groups are nonblank printable strings up to 96 characters. The tool
  checks alignment and rejects duplicate rows. The caller must establish the
  provenance of logits and labels.
- Use 1–256 rows of 2–256 classes. Rows and vectors accept Python lists or tuples.
  Logits and direction entries accept finite Python floats and integers of
  absolute value at most `2**53 - 1`. The comparison uses the exact rational
  value of each supplied number, including binary rounding already in floats.
- `required` defaults to all IDs. Supply a nonempty list or tuple of distinct
  known IDs for a predefined subset. Every ID remains in the fixed-scale
  comparison and group counts. Keep required controls mandatory.
- The search covers all real scales, including negative scales and zero.
  `alpha` defaults to 1 and controls the separate fixed-scale comparison.
  It also accepts `Fraction` with numerator and denominator up to 6,400 bits each.
  Apply any narrower operational bounds separately.

## Reading the witnesses

For gold class `g` and rival `j`, the margin is
`base[g] - base[j] + alpha * (delta[g] - delta[j])`. A positive slope imposes
an exclusive lower bound at the zero crossing. A negative slope imposes an
exclusive upper bound. A constant tie or loss rules out every scale.

`intervals[id]` and `joint` report the tightest `lower` and `upper` witnesses.
Each identifies the row, rival class and exact crossing `at`. A missing bound
is `None`. A nonempty `blocked` identifies a constant tie or loss against one
competitor. Otherwise, bounds that meet or cross explain infeasibility. Equal
bounds on the same side keep the first witness by sorted ID then class.

If feasible, `suggestion` chooses zero when allowed, the midpoint for two finite
bounds, or one unit inside a single bound. Parse it as
`Fraction(result["joint"]["suggestion"])` and pass it as `alpha` for an exact
check. Even an open interval can lie between adjacent machine floats.
Recheck the actual rounded weights and outputs in the target runtime before
using an edit. No scale is suggested for an infeasible intersection.

`intervals[id]["before"]` and `["after"]` report a strict win, tie or loss at
zero and the chosen scale, with the strongest rival. The lowest rival index
breaks a tie between competitors. A gold tie counts as a miss.
`pairs` and `counts` use Open Weight Harness's paired tally format across all rows.
Keep sensitive IDs and results private. Never fit a scale on reserved data.
