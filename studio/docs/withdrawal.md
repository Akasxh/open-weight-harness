# Compare classifiers after withdrawing records

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md)

`owh withdrawal` compares six classifiers after removing selected additions by ID. Supply text, numeric features and class labels. Compare each answer with the full classifier and with rollback. **The lab never chooses a winner or exports a model.**

## Compare six methods on two withdrawals

The sample uses four numeric features and two classes, storage (0) and dispatch (1). It runs locally without a model download.

```sh
work=$(mktemp -d)
owh withdrawal sample "$work/museum.json"
owh withdrawal run "$work/museum.json" "$work/comparison"
```

Open `comparison/report.html` under the temporary folder. Add `--watch` to the run command for a loopback viewer that stays up until **Ctrl-C**.

- **Step 1** withdraws `r005` and `r007`. A copy of `r005` remains at `r008`. No copy of `r007` remains.
- **Step 3** compares the full fit with rollback. Rollback drops all additions, including the three outside the request.
- **Step 4** compares rollback with a direct fit on retained rows. Both classify 2 of 3 protected rows correctly. Direct fixes target `r009` and ordinary row `r011` but loses nearby row `r010`. Select **Lost** and pin `r010` to compare methods. The full fit gets both withdrawn rows right. Direct gets only `r005` right.
- **Steps 5–8** compare the remaining methods with rollback. Step 5 matches all rollback predictions. The weights can still differ.
- **Step 10** shows the verification results and hit counts. The six columns include training rows. Judge the evaluation groups separately.

The paired table includes every input row, so its combined loss count can exceed the protected losses in a headline. Protected rows are the **nearby and ordinary** groups. Each change map shows gains and losses against both rollback and full. Negative values count losses. Each reference uses its own original set of correct answers.

## Supply your own data

Use the generated JSON as a template. The top-level keys are `version` (1), `classes` (an integer 2–64), five arrays of rows and a `withdraw` list.

| Array | Meaning |
|---|---|
| `base` | Original supervised examples kept in all six choices |
| `additions` | Later records. Each becomes either `keep` or `revoked` according to its ID. |
| `withdraw` | Distinct IDs drawn only from additions. You can withdraw all additions. |
| `target` | Labeled cases for the behavior you want |
| `nearby` | Labeled, related cases to protect |
| `ordinary` | Labeled, ordinary cases to protect |

Each row has exactly these fields.

```json
{"id":"print","text":"Moon print","x":[1,0,0,0],"y":0}
```

- Use strict UTF-8 JSON up to 4 MiB. Every array must be nonempty. Limit base and additions together to 128 rows and the entire task to 256 rows.
- Use globally distinct printable IDs of 1–96 characters with no surrounding whitespace. Reports assign `r001`, `r002` and so on in base, additions, target, nearby and ordinary order. Reordering IDs changes the task.
- Supply 1–4,096 characters of text without NUL. The same upper limit applies after NFKC normalization and case folding. Text supports lexical comparisons. Numeric features alone cannot reconstruct it.
- Supply equal-width vectors of 1–16,384 finite numbers. Integer literals must fit within ±(2⁵³ − 1). Each `y` is a zero-based integer below `classes`. Freeze the class order and any feature extractor before comparing methods. For example, supply the mean of a fixed model's final-layer features over active tokens. This tool never opens the model.
- Assign genuinely independent evaluation rows yourself. Different IDs can represent identical material. The receipt lists retained copies with equal text, vector and label, and separately lists retained rows with equal vectors but different labels. These diagnostics do not detect every possible overlap.

## Classifier definitions

| Choice | Rule |
|---|---|
| Rollback | Dense ridge on base only |
| Direct | Dense ridge on base plus kept additions |
| Half | Arithmetic midpoint of rollback and direct weights |
| Regularized | Dense retained fit with penalty 4 |
| Lexical | Retained ridge on TF-IDF word and character-trigram features |
| Neighbor | Earliest retained example with maximal lexical cosine if at least 0.5, otherwise rollback |

Ridge uses squared error with one-hot targets, no intercept and penalty 1 unless indicated. Dense rows are L2-normalized. Zero vectors stay zero. Class ties go to the lowest index. Full uses direct ridge with **all** additions, including withdrawn IDs. It is outside the six choices.

## Verify and interpret the receipt

Save the returned `receipt_sha256` separately in a trusted location. Substitute it below.

```sh
owh withdrawal check "$work/museum.json" "$work/comparison" \
  --receipt-sha256 TRUSTED_DIGEST
```

The comparison reserves logical work before each pass. In the sample, the first pass and its fresh rebuild together charge ten ridge solves, 58 fit rows and 168 predictions. Shared stages within a pass count once. A later check reports another five solves, 29 fit rows and 84 predictions under `check_cost`. These counts exclude feature extraction and elapsed time. Failed passes retain their reserved work. Withhold incomplete outputs.

A verified result means the same implementation reproduced the numerical state digests and every predicted class after reconstructing the retained IDs. The checker also compares the source digest, recorded events, costs and HTML bytes. Keep the same software and numerical environment for replay. Without a trusted digest, a check establishes local consistency alone.

The source stays intact. The output consists of `receipt.json`, `report.html` and a display stream. These omit source text, input vectors and original IDs. Ordered outcomes, hashes and group membership may still be sensitive. This fixed-feature exercise cannot establish data erasure, privacy, or removal of knowledge from a language model.
