# Can any single edit satisfy the test?

This operator tool checks a finite menu of actual outcomes. Use it on **development** results. It does not execute a model or measure what an agent can discover. Keep the reports away from future actors. A menu outcome is only as trustworthy as its source.

## One job, one checkpoint

The example has two missed targets and one correct protected answer. Two different changes fix one target each. The only scored change that fixes both also loses the protected answer. A fourth attempt failed. A fifth result is pending.

```json
{
  "schema": "owh-panel-1",
  "independent": true,
  "min_gain": 1,
  "sign_test": false,
  "jobs": {
    "demo": {
      "target": {
        "t1": 0,
        "t2": 0
      },
      "protected": {
        "p": 1
      },
      "actions": {
        "a": {
          "t1": 1,
          "t2": 0,
          "p": 1
        },
        "b": {
          "t1": 0,
          "t2": 1,
          "p": 1
        },
        "c": {
          "t1": 1,
          "t2": 1,
          "p": 0
        },
        "d": "failed",
        "e": "pending"
      }
    }
  },
  "rivals": {
    "hold": {
      "hits": [],
      "margin": 1
    },
    "blind": {
      "hits": null,
      "margin": 1
    }
  }
}
```

Here the gain threshold is one. Two measured options satisfy it. The comparison to the unknown rival stays UNKNOWN. At a threshold of two, none of the three measured options qualify. A pending option could still work. If that attempt instead ends in failure, the two-hit test is BLOCKED.

## Contract for `owh-panel-1`

* One UTF-8 JSON object, no duplicate keys, no extra fields, at most 8 MiB. Every displayed field is required. Use short anonymous IDs matching `[A-Za-z0-9_][A-Za-z0-9_.:/-]{0,95}`. Matching is case sensitive. A zero-padded ID such as `01` differs from `1`.
* `independent` must be `true`. This asserts the operator may deploy a different edit per **job**, without a shared choice, resource constraint or conflict. Rows that must use the same checkpoint belong to the **same job**. This assertion concerns the action space. Statistical independence is a separate question.
* `min_gain` and each rival's `margin` are integers from 1 to 4,096. Set them before testing. `sign_test` is a boolean. False uses only the net count margin. True also requires a two-sided exact paired sign probability strictly below 0.05 on each comparison.
* `jobs` maps 1–512 distinct IDs to jobs. Each job has exactly one parent. `target` and `protected` are nonempty disjoint maps of case IDs to the original hit, up to 4,096 cases combined. A hit must be the integer 0 or 1. Choose one hit definition in advance and keep it on all options. The Open Weight Harness CSV adapter uses a strict top score. A tie for first always misses.
* `actions` holds 0–64 distinct named options per job. Supply one flat hit map covering **every** target and protected ID exactly once per measured option. Preserve all legal options including failures. `"failed"` means a terminal attempt that cannot earn a success. `"pending"` means an unresolved option. A hold is always implicit. Include jobs with no improvement or no choices. Never mark an unresolved action as a failure merely to close a question.
* `rivals` maps 1–64 distinct names to independent comparison records. `hits` lists the unique job IDs on which that rival met the same target and protection criterion. An observed zero uses `[]`. Use `null` if any outcome remains unknown. These are externally supplied claims. A rival can use a different menu. Its hits outside the proposed menu remain paired losses. The checker cannot verify rival provenance, resource parity, menu completeness or the identity of a model. Keep the original files, checkpoint digests, verifier receipts and full costs separately.

## Reading the result

A qualifying action needs **net** target gain of at least `min_gain` and zero lost protected hits on the very same action. A newly correct protected answer cannot cancel a lost one. The report flags target regressions and jobs with zero initially correct protected answers. On the latter, this protection test has no positive example to preserve. Strengthen the test design on fresh data if that matters.

Let L contain jobs with at least one observed qualifying action. U also includes any job that still has a pending option and enough original target misses for it to qualify. Failures never expand U. Against a known rival set R and for each of L and U, pair by ID. Wins count hits unique to the proposed set. Losses count hits unique to R. The net difference must reach the rival's margin. For w wins and l losses the optional exact test doubles the lower tail of a fair binomial with n = w + l through min(w,l), capped at one. Compare the fraction with 1/20 exactly. Zero discordances give p = 1.

Every positive-margin pass can only get easier by adding hits to the proposed set. A new hit creates a win or removes a loss. In the first case, the previous lower tail is averaged with a smaller tail. In the second, the new lower tail was the smaller term of the previous average. With separately deployable jobs and free hold, a perfect chooser can attain L on every comparison at once. U is optimistic about pending options. An unknown rival is tested only for impossibility even against a hypothetical zero-hit control. Its measured result remains null.

| Status | What follows |
|---|---|
| BLOCKED | Even the upper set fails a mandatory requirement, possibly against an unknown rival's most favorable bound. A better chooser cannot pass this finite comparison. |
| OPEN | The observed qualifying set passes every measured requirement and all mandatory rivals are known. A perfect chooser could pass. An actual editor may still fail. |
| UNKNOWN | Pending outcomes or a missing rival prevent a conclusion. |

Never change thresholds, remove competitors or drop hard cases to rescue a comparison. A count test cannot establish generalization, statistical power, a causal mechanism, equal cost or a guarantee of safety. A sign probability has a sampling interpretation only under the relevant assumptions on paired signs. Many comparisons on related examples and repeated draws do not supply independent replications.
