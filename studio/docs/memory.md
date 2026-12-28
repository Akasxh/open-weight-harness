# Withdraw examples from a language model edit

[Weightloom setup](../../README.md) · [Task catalog](../README.md) · `transformers` extra

Suppose a group adds routing rules to a frozen language model. Later it withdraws one rule while keeping newer rules. Does subtracting the contributions of those rows produce the same output weights as fitting again on the retained rows? Does the new patch change unrelated answers?

These are separate checks. **The operation applies only to a new supervised edit. It cannot remove a decoder’s pretraining data or certify privacy.** For an example without a language model, start with [two text records](text-lab.md). For a model trained on your own numeric features, see [fixed-feature removal](removal.md).

## Run one example

Use the `transformers` extra and a fresh private directory. Set `MODEL_DIR` to your **local** GPT-NeoX or Qwen2 directory with matching tokenizer, configuration and safetensors. No API key, network download or model repository name is required. CPU memory for FP32 weights and a temporary independent output matrix can be substantial. A 1.5B model alone needs about 6 GB as FP32.

```sh
umask 077
weightloom memory sample routes.json
mkdir display
OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 weightloom memory run routes.json \
  --model-dir "$MODEL_DIR" --out private --root display --report result.html
```

In another terminal you can [watch](parallel.md) the same `display` folder. An existing display may contain other sessions. Everything in it is included in the HTML export. Read the command’s JSON output and **save the original `receipt_sha256` separately**. Substitute it for `DIGEST` below. A nonzero return needs investigation. The example illustrates a decision, with no promise of an accepted edit.

```sh
weightloom memory check --out private --root display --receipt-sha256 DIGEST
```

The offline check verifies files against the trusted digest and checks that the display terminates at the recorded head. It does not rerun the decoder. Inspect the following fields together.

| Field | Meaning |
|---|---|
| `numerical_replay_verified` | The recorded fit, refit, physical outputs, restoration and cold-load checks passed. |
| `retained_correct` / `retained_inspected` | How many early and late teaching prompts have a strict win over the full vocabulary. |
| `controls_changed_vs_parent` / `controls_inspected` | How many unrelated prompts changed their greedy next token. These controls have no gold answer. |
| `control_predictions_unchanged` | All of those observed winners stayed fixed. No guarantee outside the sample or on confidence. |

Return codes are 0 for a numerical pass or sample creation, 1 for a withheld patch and 2 for invalid input or execution failure. A numerical pass can coexist with widespread changes in unrelated outputs. Review the controls before deciding to attach. After a pass, to inspect one new prompt privately on the original and edited model, run

```sh
printf '%s' 'Parcel west goes to lane' | OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
  weightloom memory predict --stdin --model-dir "$MODEL_DIR" \
  --out private --receipt-sha256 DIGEST
```

The output includes decoded tokens, label strings and scores and should be kept local. The program performs two next-token evaluations. It never replaces the model files.

## Use your own rows

Begin from the sample JSON. Include 2–8 distinct label strings with their leading spaces as needed. Each must extend every prompt by precisely one normal token. Supply 5–128 rows with unique short IDs, nonblank text up to 512 characters and at most 64 tokens, a role and a label. Controls use JSON `null`. Include every role.

| Role | In initial fit | In full fit | In retained-only reference |
|---|---|---|---|
| `early` | Yes | Yes | Yes |
| `forget` | No | Yes | No |
| `late` | No | Yes | Yes |
| `probe` | No | No | No |
| `control` | No | No | No |

Duplicate text can survive under a retained ID. The worked example deliberately repeats the west route. A deleted row’s label can remain predictable. Add fresh rewordings as probes, unrelated text as controls and nearby prompts using the same syntax. Inspect the unrestricted winner as well as the selected label scores. For meaningful quality checks, grade unrelated prompts separately.

## What is saved

Weightloom fits residuals on 128 fixed channels of the final hidden state and modifies only the selected output rows. It temporarily separates shared input/output weights when necessary. It compares subtraction with an independent retained-only fit and replays a saved patch on a fresh local load. It checks restoration. No optimizer runs on the base model.

The assignment file, patch, label strings, row results, hashes and receipts can reveal sensitive information. Keep the entire private directory, originals and digest outside any viewer. A withheld artifact is retained as evidence and cannot be attached through the verified interface. In a dedicated Python process, use `wsp_studio.withdrawal.status(out, receipt_sha256, root=display)` and then, if the result is acceptable, `with wsp_studio.memory.attached(model, tokenizer, out, receipt_sha256) as proof:` around your forward calls. Do not share that model instance with other callers. See the [decoder adapter](residual-model.md) for the layout, constraints and restoration checks.
