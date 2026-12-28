# Remove rows from a local text classifier

[Weightloom setup](../../README.md) · [Task catalog](../README.md)

Start with a UTF-8 CSV, a fixed list of class names and a directory you control. The tool hashes each text into counts, fits a ridge classifier, subtracts selected training rows and checks the saved weights against an independent fit on the retained rows. It needs NumPy and the installed Weightloom package. It runs offline.

**The original CSV stays intact. The private output directory keeps a complete `source.csv` copy, including every ID and every text selected for removal, and a `source.npz` feature bundle.** These files support replay. Choose a protected local directory. Keep it separate from any Weightloom display you intend to share. This exercise covers one linear classifier. It makes no claim about privacy, erasure from storage or changes to a language model.

## Try it in a new directory

```sh
work=$(mktemp -d)
weightloom text tour "$work/demo"
weightloom text check --out "$work/demo/operator" --root "$work/demo/display"
printf '%s' 'reset login' | weightloom text predict --stdin \
  --out "$work/demo/operator" --root "$work/demo/display"
```

Open `$work/demo/report.html`. The synthetic example starts with six training records and two probes. Two training records about account access deliberately carry the billing label. One repeats the text of a retained access record. After removing those two records, one retained answer and one probe improve. Both removed records lose agreement with their supplied labels. The total number of correct answers stays the same.

The export check answers a different question. It checks all 256 weights, 16 scores and eight class decisions against the retained-only fit. The example passes, and the query above predicts `access`. The report shows aggregate outcomes for the three groups. It omits text, class names, source paths and row IDs. Aggregates can still be sensitive.

## Prepare your CSV

Reuse the temporary folder from the example or run `work=$(mktemp -d)` first.

```sh
weightloom text sample "$work/example.csv"
weightloom text run "$work/example.csv" --classes billing access \
  --width 128 --penalty 1 --out "$work/private"
weightloom text check --out "$work/private"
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

## Verify once and predict locally

Save the **text** `receipt_sha256` returned by the original successful `run` or `tour` somewhere trusted, separately from the files. In the following example, `TRUSTED_DIGEST` holds that value for `$work/private`. The nested `removal_receipt_sha256` refers to a different receipt.

```sh
weightloom text check --out "$work/private" --receipt-sha256 "$TRUSTED_DIGEST"
printf '%s' 'invoice refund' | weightloom text predict --stdin \
  --out "$work/private" --receipt-sha256 "$TRUSTED_DIGEST"
```

`check` rebuilds every feature, label and row assignment from the private CSV snapshot. It compares the numeric bundle, then calls the [saved-head verifier](removal.md) to refit and check the result. Keep the same numerical environment and Unicode version for replay. The external source CSV is no longer needed. Without an external pin the check establishes local consistency. An actor replacing all the files could also replace the receipt.

`predict` reads a single query until EOF with `--stdin`. You can also give `--text "invoice refund"` for nonsensitive examples. Command arguments may appear in history and process lists. The tool prints a label, zero-based class index, raw winning ridge score and tie flag. Scores are uncalibrated. Unseen words can give all-zero scores or collide with known words. The query is neither echoed nor written to the operator directory.

- **Pinned prediction** uses the trusted text digest with no `--root`. It checks the pinned class order and feature rule, exported verdict, nested receipt digest, head file and tensor digest, shape and dtype. It skips training and does not recheck source files or the display. The result says `pinned_head`.
- **Full prediction** repeats `check` when the pin is omitted or `--root` is supplied. If the original run produced a display, supply that root for full verification. The result says `full_check` and lists the extra verification work.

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
    if result["status"] == "exported":
        print(text_lab.predict("reset login", out=out, expected=pin))
```

`text_lab.features(text, width=128)` applies Unicode NFKC normalization and case folding, then finds runs of Python Unicode `\w+` characters. For each token, read the first eight bytes of its UTF-8 SHA-256 digest as an unsigned big-endian integer and take the remainder modulo width. Sum one count per token, including repeats and bucket collisions. Divide the row by its own L2 norm in float64. Word order disappears. No vocabulary, corpus frequencies or normalization parameters are fit.

The checked head lives at `removal/head.npz` under the private output. It contains only the width-by-class `ridge.weight` matrix. The [removal receipt](removal.md) binds the numeric inputs, ordered groups, operation and saved head. The enclosing `receipt.json` binds the raw CSV digest, feature rule, Unicode version, class inventory and removal summary. Keep both receipts. The printed `csv_sha256` identifies the raw CSV and `source_sha256` identifies the numeric bundle.
