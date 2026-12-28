# Did the refit still use a deleted row?

[Weightloom setup](../../README.md) · [Task catalog](../README.md)

Suppose a training row was wrong. You removed it and refitted the classifier on cached features. If the feature standardizer learned from all the original examples, even a complete match of predicted classes on a test set can hide a different scoring function.

`weightloom pipeline` builds a local numeric classifier from scratch and lets you compare five variants. It is a diagnostic for a specified training recipe. It does not modify your deployed pipeline, erase data from storage, or remove knowledge from a language model. You need NumPy and Weightloom. No provider account or extra estimator is required.

## Try a reproducible error

```sh
umask 077
weightloom pipeline sample fruit.csv
weightloom pipeline run fruit.csv fruit-review
```

Open `fruit-review/report.html`. Someone weighed a whole tray instead of a single fruit in row `tray07`. Removing it reduces the standard deviation of mass from roughly 491 to 44 grams. The refit using the old scaler gets 8/9 probes right. The complete refit gets 9/9. Choose **Cached scaler**, then **First flip** to inspect `p08`. Select **Old center** next. The old average remains visible in the stored statistics even though this version scores like the complete refit. Select **Old divisors** to reproduce the problem with the original scale. The example is synthetic.

For a separate timeline, use `weightloom pipeline run fruit.csv another-review --watch`. The read-only server listens on a random loopback port. Short fits can finish before the browser opens. Press Space to play through them. When the terminal reports completion, keep the receipt digest separately, press Ctrl-C and open `another-review/timeline.html` for the offline copy. The timeline uses probe ordinals. The interactive report has the actual supplied IDs.

Save `receipt_sha256` from the first run somewhere you trust. To check the output folder against that digest and repeat the computation, substitute it for `DIGEST`.

```sh
weightloom pipeline check fruit.csv fruit-review --expected DIGEST
```

Check requires the unchanged CSV bytes and the original, unmodified output folder. It verifies file hashes, assignment hashes, the complete event chain and a fresh numerical replay including a new set of fits. It costs another full run of the solver. A different numerical environment can fail exact replay. A matching digest verifies agreement with a particular receipt. The digest alone does not establish the authority to remove a record.

## Read the terminal summary

Start with `original_to_refit`. It measures what changed from the original model to the full retained-only refit. Then read `cached_to_refit`. It measures what changed when the refit also replaced the cached scaler. A value of zero for the second count can coexist with fixed or broken predictions in the first.

Each object reports the strict hit counts and tie counts on both sides. It counts gains, losses and changed winners separately. A change between two wrong labels moves a winner without producing a gain or loss. A tie can lose a strict hit even when the chosen class stays the same. In `audit.json`, open `versus_parent.fresh` for the refit’s gains and losses from the original. Use `versus_fresh.stale` to inspect the cached scaler against the refit.

For compatibility the top-level `changed_predictions`, `stale_gains` and `stale_losses` still compare fresh → stale. The latter two run in the opposite direction to `cached_to_refit`. The viewer compares fresh → selected variant. All of these are diagnostic. The command cannot approve a deployment.

## Use a private CSV

Keep one row per distinct example ID. A role of `train` retains the example, `forget` omits it in the refit and `probe` evaluates the classifiers without contributing to training. Both `train` and `forget` enter the original pipeline. Include at least one row of each role. Keep at least one `train` row for each class. The short CSV below illustrates the format. The generated fruit example contains more rows.

```csv
id,role,label,mass_g,firmness_n
s01,train,snack,98.3,64.2
t01,train,table,208.6,58.3
tray07,forget,table,2348.7,61.4
p08,probe,table,181.2,64.3
```

- Give exact header fields `id,role,label` followed by 1–128 distinct feature names. IDs, labels and names use 1–64 ASCII letters, digits, dots, underscores or hyphens, starting with a letter or digit. Keep ID and label columns out of features. Columns are ordered. No missing values or text features.
- Use finite decimals of magnitude at most one million. Use a regular UTF-8 CSV up to 8 MiB, up to 4,096 original training rows and 1–1,024 probes. Retain examples from every class, with 2–16 classes. Exact copies with separate IDs remain separate.
- Supply only data you can use. Work locally in a private directory on a trusted machine. The original source remains unchanged. The output deliberately contains **all five classifiers**, including the original, learned statistics, class labels, feature names, per-probe IDs, predictions and differences. A report embeds data even offline. Keep the source and outputs private.
- For other model types, use the [score CSV comparison](scores.md). To check a human-approved withdrawal list, see [scope](scope.md). For a fixed, untrained text transform, see [text removal](text-lab.md).

## Read the controls

| Selection | Standardizer | Head fitted on |
|---|---|---|
| Original model | Original | Original |
| Fresh refit | Retained | Retained |
| Cached scaler | Original | Retained |
| Old center | Original mean, retained divisors | Retained |
| Old divisors | Retained mean, original variances and divisors | Retained |

The last two are deliberate fault injections with retained counts. Start by checking the count, then compare actual statistics. The count catches an untouched full-data scaler, even without reading its predictions. A matching count cannot exclude a single stale field.

The solver uses population standard deviations, unit scale for a constant feature, ±1 class columns, FP64, a free intercept and ridge penalty one. Written in raw coordinates, each slope is its standardized weight divided by the feature scale. Subtract the dot product of the original units' means and the raw slopes from the fitted intercept. This exposes the function the classifier computes. A free intercept absorbs a different center after refitting. The scale changes the effective penalty on the raw slope.

`heads.json` stores the fitted coordinates. `audit.json` includes raw slopes and intercepts, class scores, comparisons against the complete refit and original, and the charged row counts. `receipt.json` pins the source, assignments, data files and display. A maximum absolute difference above 1e−8 flags numerical disagreement. The first maximum in sorted class order wins. Only a unique correct maximum is a hit. Both tie masks and sharp changes near the decision boundary matter. Exit 0 means the requested operation completed. **It never authorizes release.** A failed run leaves evidence. Choose a fresh destination for any separately authorized attempt.
