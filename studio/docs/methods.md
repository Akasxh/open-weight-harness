# Research methods behind the five studies

Use a fresh output directory for each command. The first four examples use synthetic data. The fifth needs local weights. Open Weight Harness (OWH) adapts controls from the studies below. The actions, budgets and pass criteria are specific to OWH.

## Repair a classifier without losing a protected case

`owh study run repair repair-run`

[Stanford’s MEND](https://arxiv.org/pdf/2110.11309#page=3) learns to transform an edit gradient. Its [training loop](https://github.com/eric-mitchell/mend/blob/e04fdb9cc784188906feffeb171025872933a5a8/trainer.py#L208-L230) scores related examples separately and penalizes changes in the output distribution on unrelated inputs.

OWH tries up to two single-cell replacements on the original classifier. Commit one or abstain before scoring variants, nearby contrasts and unrelated controls. Compare the result with the one-cell solver and include its search cost. In the sample, setting the weight at feature 0, class 1 to either 2 or 4/3 fixes the visible request. Only the smaller change preserves the nearby case. Check every original control hit by ID.

## Test whether an activation change transfers

`owh study run patch patch-run`

[Zhang and Nanda](https://arxiv.org/pdf/2309.16042#page=3) show how corruption and scoring affect localization. They recommend aligned token substitutions and logit differences. Their [indirect object identification experiments](https://arxiv.org/pdf/2309.16042#page=14) used [name substitutions](https://github.com/redwoodresearch/Easy-Transformer/blob/66acd787f6936d5d6ada970a4826a773ccea0506/ioi_dataset.py#L340-L367). [Wang et al. at Redwood Research and UC Berkeley](https://arxiv.org/pdf/2211.00593#page=5) measured the [logit gap between the two names](https://github.com/redwoodresearch/Easy-Transformer/blob/66acd787f6936d5d6ada970a4826a773ccea0506/ioi_utils.py#L395-L412) and [isolated paths between heads](https://github.com/redwoodresearch/Easy-Transformer/blob/66acd787f6936d5d6ada970a4826a773ccea0506/ioi_utils.py#L1028-L1147).

OWH swaps features in supplied vectors at one boundary. Choose A, B or both on discovery pairs. On every discovery and transfer pair, restoring clean values must recover the target and increase its probability. Swapping in corrupt values must make the alternative (foil) win and reduce target probability. Both wins must be strict across all classes. Controls with the same number of features must change the selected values, keep the original winners and produce smaller signed margin effects.

A joint rescue alone cannot establish interaction. Suppose the target-minus-foil margins for the baseline, A, B and both are −3, −1, −1 and +1. Only the joint patch beats the foil, yet `AB − A − B + base` is zero.

## Test sensitivity to an earlier token

`owh study run heads heads-run`

[Michel et al. at Carnegie Mellon and FAIR](https://proceedings.neurips.cc/paper/2019/file/2c601ad9d2ff9bc8b282670cdd54f69f-Paper.pdf#page=3) [masked individual BERT heads](https://github.com/pmichel31415/are-16-heads-really-better-than-1/blob/c47e20282b5803a9a023498d1fd12a7aeea9a33b/experiments/BERT/heads_ablation.sh#L12-L21). [Olsson et al.](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) distinguish matching an earlier prefix from promoting the following token.

OWH tests one preselected head. Forecast a positive, near-zero or negative mean effect before scoring. Replace the earlier target or a control token with the same fresh ID, keeping length and prediction position fixed. Measure each prompt’s drop in target log probability after ablation. The effect is the drop after replacing the control minus the drop after replacing the earlier target. The [uniform-attention example](matched-heads.md) produces a positive mean despite having no prefix matcher.

## Audit preprocessing after row removal

`owh study run unlearn unlearn-run`

[SCRUB from the University of Warwick and Google DeepMind](https://arxiv.org/pdf/2302.09880) reports [forget, retained and test errors](https://github.com/meghdadk/SCRUB/blob/98ffb1196ffbec2665092598c13ad3b6ec3d095d/small_scale_unlearning.ipynb) separately. [Carnegie Mellon’s TOFU](https://arxiv.org/pdf/2401.06121#page=8) [compares answer likelihood ratios](https://github.com/locuslab/tofu/blob/bdc209ea7c6cc2e7079ea1afb6468d3ddcc65f8e/aggregate_eval_stat.py#L10-L28) on questions about fictional authors with those from a retained-only model. [MUSE](https://arxiv.org/pdf/2407.06460) [tests privacy leakage separately from retained knowledge](https://github.com/swj0419/muse_bench/blob/fcd6651da8bcf34744fb9a1cc69bb856ab3eb277/eval.py#L67-L112).

Choose whether to reuse the entire scaler, its mean or its scale. OWH refits the ridge classifier on retained rows. Its reference refits both the scaler and classifier on those same rows. Check fitted state, raw coefficients, scores, ties and lost hits. Matching predictions can hide a stale mean because the intercept can compensate. Check utility probes for duplicate feature vectors. This audit cannot certify erasure or privacy.

## Test one output row on Pythia

`owh study run pythia pythia-run --model-dir /path/to/snapshot`

[ROME](https://arxiv.org/pdf/2202.05262), from MIT CSAIL, Northeastern and Technion, edits an internal MLP and [scores rewrites, paraphrases and neighbors](https://github.com/kmeng01/rome/blob/0874014cd9837e4365f3e6f3c71400ef11509e04/experiments/py/eval_utils_counterfact.py#L44-L77). [AlphaEdit](https://arxiv.org/abs/2410.02355) [builds a projector](https://github.com/jianghoucheng/AlphaEdit/blob/b84624f44dfe8fc6cd9e41df916c44124a0c46dc/experiments/evaluate.py#L426-L443) from directions with small singular values to limit interference with prior knowledge.

Install the `sdk` extra and use the pinned [Pythia-70m snapshot](https://huggingface.co/EleutherAI/pythia-70m/tree/a39f36b100fe8a5377810d56c3f4789b9c53ac42). The NumPy CPU adapter accepts up to 128 tokens. OWH changes one output row. The minimum-norm update follows the request vector. When feasible, the projected update uses the part of the request vector orthogonal to two calibration vectors. Use only those three prompts to choose an update or abstain. A fresh load checks for new strict wins on the request and transfer prompt. Both calibration prompts, a neighbor and an unrelated prompt must keep their original winners. If a constant increase to the target logit also passes, the panel cannot establish an advantage for the weight change.

Keep activation evidence separate from edit results. [Hase et al. at UNC Chapel Hill and Google Research](https://arxiv.org/pdf/2301.04213) [varied the edited layer](https://github.com/google/belief-localization/blob/0886d8d6b99905a23e0d726b730f68fa4eca519e/third_party/experiments/evaluate.py#L815-L853) and found that causal tracing failed to identify the best layer for factual rewrites.
