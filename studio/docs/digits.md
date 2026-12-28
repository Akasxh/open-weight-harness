# See which handwritten digit changes after a deletion

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md)

A classifier can get more answers right after a deletion and still lose a previously correct answer. Compare each affected test image, its true digit and the two leading class scores. The explorer also shows the classifier’s weight changes.

## Use the public example

Supply the original 591,292-byte UCI archive. The example runs on CPU with NumPy. No dataset comes with Open Weight Harness.

1. Run `owh digits source`. Get the [ZIP from UCI](https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip) once, and save it as `optdigits.zip`. Keep the original ZIP intact. Open Weight Harness checks its exact SHA-256 and the training and test members. An updated or repacked ZIP will fail.
2. Run the following in a fresh working folder with that archive. Keep the printed receipt digest separately. The test never modifies the ZIP.
3. Open `example/digits.html` to inspect the images and signed margins. Open `example/timeline.html` to follow any shared test ID across the different removal requests.

```sh
set -e
umask 077
owh digits run optdigits.zip example > result.json
pin=$(python -c 'import json; print(json.load(open("result.json"))["receipt_sha256"])')
owh digits check example --expected "$pin"
```

The **run** reloads each saved classifier and compares it against a separate fit. The **check** verifies stored bytes against an external digest without refitting. It detects changes relative to a trusted copy. If either fails, withhold the output. Do not treat a recorded step alone as a complete check. The workflow retains the original input, every model, scores and labels.

## Read the result

Each request starts with the same 384 training rows. The 48 disjoint removal sets have sizes one, four and nineteen, sixteen of each size. Every classifier is checked on the same 160 external test rows. A hit requires the true class to strictly beat all nine alternatives. A tie can remove a strict hit even when the displayed winner is unchanged. The smallest class index wins a greedy tie.

Select **Losses**, **Gains**, **Other changes** or **All 160**. The first hidden loss in the fixed request order opens by default when one exists. An unchanged or higher count can conceal a regression. In the weight explorer, select a class and tap a cell. Each cell contributes the displayed input count divided by 16 times the difference in that class's coefficient. Add the intercept change and all 64 cell contributions to get the total score change, up to floating-point rounding. The scores are linear outputs. They have no probability calibration.

A 65 × 10 ridge head uses the 64 scaled counts plus a constant. Unit regularization applies to every coefficient. Subtract the rows' contributions from the original sufficient statistics, solve in FP64, and check against augmented least squares on the retained training set. Require maximum absolute weight and score errors at most 1e−8, identical greedy winners and identical strict hits and first-place tie flags. This validates one objective. It does not establish information erasure, privacy or a safe deployment.

For your own scores try the [aligned CSV comparison](scores.md). For your own features see [classifier removal](removal.md). For authorization boundaries see [reviewing IDs](scope.md).

## Source and transformations

E. Alpaydin and C. Kaynak. [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, 1998. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Data are adapted into a deterministic subset and rendered as 8 × 8 block-count grids. The classifier, removal sets, scores and visualization are additions. No writer identification is attempted. Input SHA-256 is `0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0`.

Zero-based IDs refer to the original training or test file separately. Order by SHA-256 of ASCII `optdigits-v1/` or `optdigits-test-v1/` followed by the unpadded decimal ID, breaking ties by ID. Take the first 384 and 160 respectively. Partition training IDs in order. The official training and test writers are separate. All 48 branches share one parent and panel, so they cannot be counted as independent replications.
