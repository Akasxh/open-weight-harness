# Does the edited answer actually win?

[Weightloom setup](../../README.md) · [Task catalog](../README.md)

You can raise a token above one named rival while another token still wins. You can also change a protected winner without changing either named score. This report compares the two named answers, the strongest remaining token, the number of tied maxima in that remainder and the greedy output. It runs on one paired set of next-token observations.

## Try the eight-case example

Use a fresh folder and the installed CLI on Python 3.12.

```sh
umask 077
weightloom tokens sample demo
weightloom tokens compare demo/before.json demo/after.json review
```

Open `review/report.html`. Two of three pairwise gains fail to become strict vocabulary wins. Select **Pair only**. Case `01` still loses to token 2. Case `tie` now wins by the smallest-ID rule, but the scores tie. The separate case `top` becomes a strict win without a pairwise gain. It already beat the old answer.

Select **Winner changes**. On protected case `move`, tokens 0 and 1 kept their scores while the leading rival changed from 2 to 3. A change can help or hurt. Decide which outcomes you need to preserve before looking at the results.

Record the `receipt_sha256` printed during comparison separately. Replace `DIGEST` with that original value. Use the same Weightloom version to regenerate both reports and check the receipt.

```sh
weightloom tokens check demo/before.json demo/after.json review --expected DIGEST
```

This verifies the measured files against a saved commitment. The commitment covers the normalized, ordered snapshot contents and exact report bytes. Whitespace in an input can change without changing its meaning. The check cannot verify that a model produced the numbers.

## Capture your own evidence

Use raw unfiltered logits from the **same prompt at the same token boundary** before and after a weight operation. Keep tokenizer revision, ID mapping, width, masks, precision and decoding policy fixed. Choose prompt IDs and their roles in advance. Use a fresh output name for each pass.

```python
from pathlib import Path
import numpy as np
from wsp_studio import token_audit as audit

def record(path, vectors):
    rows = [
        audit.reduce_logits(logits, case_id=identity, role=role,
                            new_id=new, old_id=old)
        for identity, role, new, old, logits in vectors
    ]
    audit.write(path, {"format": 1, "vocabulary": "local-example-v1", "rows": rows})

record(Path("left.json"), [
    ("goal", "target", 0, 1, np.array([1., 2., 4., 0.])),
    ("keep", "protect", 0, 1, np.array([1., 2., 4., 0.])),
])
record(Path("right.json"), [
    ("goal", "target", 0, 1, np.array([3., 2., 4., 0.])),
    ("keep", "protect", 0, 1, np.array([1., 2., 0., 4.])),
])
report = audit.compare(audit.load("left.json"), audit.load("right.json"))
assert report["counts"]["pair_gains_without_top"] == 1
assert report["counts"]["winner_changes"] == 1
```

Try `weightloom tokens compare left.json right.json comparison`. For a real single unpadded PyTorch example, pass the one-dimensional tensor of next-token logits converted with `outputs.logits[0, -1].detach().cpu().numpy()`. Convert bfloat16 to float32 first. For a padded batch, use the correct last attended position for each example. Use a vocabulary commitment in place of `local-example-v1` and keep your own record linking it to the tokenizer and inputs.

## Interpret the counts

- **Target.** A positive pair margin means new beats old. A positive vocabulary margin means new beats the maximum of old and every remaining token. A gain crosses from a nonpositive to a positive margin. A loss crosses the other way. A greedy win means new has the smallest ID among all tokens at the maximum, including ties.
- **Protect.** `old_supported` counts original strict preferences for old over new. `old_losses` counts losses of that preference, including a tie. `winner_changes` compares the actual greedy ID on every protected example, including those without old support.
- **Coverage.** The reporter asserts the logits cover the whole vocabulary. A truncated top-k list or a change of tokenizer can invalidate the interpretation. Do not infer sequence quality, factual correctness, unlearning, causal influence or permission to release from these counts.

## Limits

Use 1–4,096 rows, a single vocabulary width of 3–2,000,000 and finite NumPy float16, float32 or float64 vectors with absolute value at most 10²⁰. Use ASCII case and vocabulary IDs of 1–96 characters, beginning with a letter or digit and otherwise using letters, digits, dots, underscores or hyphens. Each snapshot must be a regular JSON file up to 8 MiB. Exact string IDs are paired, preserving the order in the before file. Roles and token indices must match. The reducer keeps the two scores, the remaining peak, its smallest token ID and multiplicity. It scans each full vector and never writes into it.

The output includes scores, token IDs and example IDs. These can be sensitive. Keep reports private. For smaller named class tables with gold labels and accuracy, try [scores](scores.md). To follow the actual edit, use [a live Python callback](watch-example.md).
