# Remove rows from a local text classifier

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md)

`owh text` hashes text into counts, fits a ridge classifier, subtracts selected rows and checks the saved weights against an independent fit on retained rows. Supply a UTF-8 CSV, fixed class names and a directory you control. It runs offline with NumPy and Open Weight Harness.

**The original CSV stays intact. The private output directory keeps a complete `source.csv` copy, including every ID and every text selected for removal, and a `source.npz` feature bundle.** These files support replay. Choose a protected local directory. Keep it separate from any Open Weight Harness display you intend to share. This exercise covers one linear classifier. It makes no claim about privacy, erasure from storage or changes to a language model.

## Run the text example in a new directory

```sh
work=$(mktemp -d)
owh text tour "$work/demo"
owh text check --out "$work/demo/operator" --root "$work/demo/display"
printf '%s' 'reset login' | owh text predict --stdin \
  --out "$work/demo/operator" --root "$work/demo/display"
```

Open `$work/demo/report.html`. The synthetic example starts with six training records and two probes. Two training records about account access deliberately carry the billing label. One repeats the text of a retained access record. After removing those two records, one retained answer and one probe improve. Both removed records lose agreement with their supplied labels. The total number of correct answers stays the same.

The export check answers a different question. It checks all 256 weights, 16 scores and eight class decisions against the retained-only fit. The example passes, and the query above predicts `access`. The report shows aggregate outcomes for the three groups. It omits text, class names, source paths and row IDs. Aggregates can still be sensitive.

## Prepare your CSV

Reuse the temporary folder from the example or run `work=$(mktemp -d)` first.

```sh
owh text sample "$work/example.csv"
owh text run "$work/example.csv" --classes billing access \
  --width 128 --penalty 1 --out "$work/private"
owh text check --out "$work/private"
```

For your data, replace the sample path and class names. Use a fresh output directory. The command requires the exact header and at least one row of each role. Quote fields containing commas, embedded quotes or line breaks using standard CSV escaping.

```csv
id,role,label,text
t1,train,billing,invoice payment
t2,train,access,password login
p1,probe,billing,refund payment
d1,forget,billing,login login password
t3,train,billing,refund invoice
t4,train,access,reset password
d2,forget,billing,password login
p2,probe,access,reset login
```

| CSV role | Included in the original fit | Included in the retained fit | Report group |
| --- | --- | --- | --- |
| `train` | Yes | Yes | `retain` |
| `forget` | Yes | No | `forget` |
| `probe` | No | No | `fresh` |

- Supply **2 to 64 distinct labels** in a fixed order via `--classes`. Choose this inventory before examining the rows. The program never learns class order from any split. Every label must match exactly. The first supplied class wins exact score ties.
- Give each row a stable, globally unique ID. Distinct training IDs can have identical text. Selecting one leaves the others in place. IDs and labels are case-sensitive, 1–96 printable characters, with no outer whitespace.
- Probes are checked alongside training examples. They never enter a fit. The program rejects a probe repeating a normalized training token sequence, including a forget row. Choose genuinely independent probes yourself. Reordered words, close paraphrases and common sources can still overlap.
- Use at most 4 MiB and 4,096 data rows in total. Each text needs 1–4,096 characters, no NUL and at least one Unicode word character. The feature width is an integer from 1 to 256. The penalty must be positive and finite.
- For a local display, add `--root "$work/display"` to both `run` and `check`. Reuse the same display directory for that receipt. Keep the display and operator directories separate, with neither inside the other.

## Check what the probes measure

Read `probe_vector_summary` and `probe_vector_audit` in the JSON from `run`, `check`, `tour` or `predict`. The HTML report covers the ridge comparison. The separate audit reports counts and flags without publishing texts, IDs, labels, feature vectors or per-row hashes.

The token check rejects a probe that repeats a normalized training sequence. A different sequence can still produce **exactly the same float64 feature vector**. For instance, `blue sky` and `sky blue` pass the sequence check but have identical word counts. Hash collisions and L2 normalization can also create matches. The audit compares the final vectors at the chosen width, ignoring labels.

| Audit field | Meaning |
| --- | --- |
| `probe_rows` | All probe rows, including duplicates |
| `matching_forget_rows`, `matching_retain_rows` | Probe rows matching at least one withdrawn or retained vector, respectively |
| `matching_both_rows` | Probe rows counted in both groups |
| `matching_training_rows` | Probe rows matching either group, counting each row once |
| `duplicate_probe_rows` | Extra probe rows beyond the first occurrence of each probe vector |
| `distinct_unseen_vectors` | Unique probe vectors absent from both training groups |

The flags `has_training_overlap`, `has_duplicate_probes` and `all_probes_overlap` summarize these counts. In the example at width 128, both probe vectors are distinct and unseen. At width 1, every nonempty input maps to the same vector. Both probes then match both training groups, leaving zero unseen vectors.

A successful refit can coexist with complete probe overlap. The `fresh` group identifies rows excluded from fitting. The audit never drops rows or changes the export decision. Even zero exact matches cannot establish independent sampling, generalization or erasure.

## Verify once and predict locally

Save the **text** `receipt_sha256` returned by the original successful `run` or `tour` somewhere trusted, separately from the files. In the following example, `TRUSTED_DIGEST` holds that value for `$work/private`. The nested `removal_receipt_sha256` refers to a different receipt.

```sh
owh text check --out "$work/private" --receipt-sha256 "$TRUSTED_DIGEST"
printf '%s' 'invoice refund' | owh text predict --stdin \
  --out "$work/private" --receipt-sha256 "$TRUSTED_DIGEST"
```

`check` rebuilds every feature, label and row assignment from the private CSV snapshot. It compares the numeric bundle, recounts exact vector matches for version 2 receipts and calls the [saved-head verifier](removal.md) to refit and check the result. Keep the same numerical environment and Unicode version for replay. The external source CSV is no longer needed. Without an external pin the check establishes local consistency. An actor replacing all the files could also replace the receipt.

`predict` reads a single query until EOF with `--stdin`. You can also give `--text "invoice refund"` for nonsensitive examples. Command arguments may appear in history and process lists. The tool prints a label, zero-based class index, raw winning ridge score and tie flag. Scores are uncalibrated. Unseen words can give all-zero scores or collide with known words. The query is neither echoed nor written to the operator directory.

- **Pinned prediction** uses the trusted text digest with no `--root`. It checks the pinned class order and feature rule, exported verdict, nested receipt digest, head file and tensor digest, shape and dtype. It checks the structure and arithmetic of the pinned audit and relays the recorded counts. It skips training, source files, vector reconstruction and the display. The result says `pinned_head`.
- **Full prediction** repeats `check` when the pin is omitted or `--root` is supplied. If the original run produced a display, supply that root for full verification. The result says `full_check` and lists the extra verification work.

New `wsp.text.v2` receipts bind the audit to the text receipt digest. Older `wsp.text.v1` receipts keep their original format and digest on replay. Their `probe_vector_audit` is `null` and the summary explains that the counts are unavailable. To obtain an audit, run the CSV again in a new directory.

Use only a successful `exported` result. A verified `held` verdict exits with code 1, produces no head and blocks prediction. Errors exit with code 2. Keep partial or failed directories separate and withhold any artifacts. An independent refit may be simpler if you only want a new classifier. The comparison here pays for the reference fit and verification.

## Python API

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from wsp_studio import text_lab

with TemporaryDirectory() as tmp:
    file, out = Path(tmp) / "sample.csv", Path(tmp) / "private"
    text_lab.sample(file)
    first = text_lab.run(file, classes=["billing", "access"], out=out)
    pin = first["receipt_sha256"]
    result = text_lab.check(out=out, expected=pin)
    print(result["probe_vector_summary"])
    if result["status"] == "exported":
        print(text_lab.predict("reset login", out=out, expected=pin))
```

`text_lab.features(text, width=128)` applies Unicode NFKC normalization and case folding, then finds runs of Python Unicode `\w+` characters. For each token, read the first eight bytes of its UTF-8 SHA-256 digest as an unsigned big-endian integer and take the remainder modulo width. Sum one count per token, including repeats and bucket collisions. Divide the row by its own L2 norm in float64. Word order disappears. No vocabulary, corpus frequencies or normalization parameters are fit.

The checked head lives at `removal/head.npz` under the private output. It contains only the width-by-class `ridge.weight` matrix. The [removal receipt](removal.md) binds the numeric inputs, ordered groups, operation and saved head. The enclosing `receipt.json` binds the raw CSV digest, feature rule, Unicode version, class inventory and removal summary. Keep both receipts. The printed `csv_sha256` identifies the raw CSV and `source_sha256` identifies the numeric bundle.
