# Write a new answer and test it on new wording

[Weightloom setup](../../README.md) · [Task catalog](../README.md) · `transformers` extra

Start with a fictional mailbox assignment. Can a local model answer three questions differently while leaving nearby answers alone? The tool constructs eight alternative changes to the **last MLP** of each job’s original Qwen2 model. It freezes all of them before reading a second set of prompts, replays every stored patch on another load and restores the original parameters. This is a numerical workflow. No language model chooses the action.

## One local job

Use Python 3.12 with the `transformers` extra. Set `MODEL_DIR` to your [local Qwen2.5-1.5B snapshot](checkpoints.md), including the configuration, tokenizer and safetensors. Reserve several GB of RAM for FP32 weights and working memory. The replay loads the model a second time.

```sh
export HF_HUB_OFFLINE=1
dir=$(weightloom checkpoints qwen2.5-1.5b --location "$MODEL_DIR" --path) &&
work=$(mktemp -d) &&
weightloom compile sample "$work/cases" &&
weightloom compile run "$work/cases" "$work/session" --model-dir "$dir" --watch
```

The viewer opens on loopback and stays open after replay until Ctrl-C. Without `--watch` the process exits after verification. Open `$work/session/writes.html` to compare the methods and `$work/session/timeline.html` for chronological playback. Keep the printed `receipt_sha256` in a separate record. Later, with `RECEIPT` set to the original value, check the folder without re-running the model.

```sh
weightloom compile check "$work/session" --receipt-sha256 "$RECEIPT"
```

## Bring your own task

Start with `compile sample` and edit the two JSON files **before** running. Both are lists of 1–12 objects with exactly these fields.

| Field | Meaning |
|---|---|
| `id` | Unique job name, same order in both files |
| `target` | Desired single next token, spelled identically in both files |
| `prompts` | Three distinct questions or prefixes asking for that answer |
| `controls` | Five distinct prefixes whose original winning tokens should stay fixed |

Use ordinary tokens and 1–64 token prefixes. Appending the target directly must add just that one token on all three prompts. For the second file, `transfer.json`, give a different writer the intended fact and have them supply new wording and new nearby controls. No transfer string may tokenize like a fitted string. Pick controls that would expose a plausible shortcut, for instance the same subject under a different property. This separation guards against accidental fitting. It cannot hide a file from an editor with access to the machine.

A **fit pass** requires at least two new target hits on the training prompts, retaining every old hit and keeping all five original control winners. A **transfer pass** uses the same rule on the second file. Joint requires both on the same patch. A verified replay can fail both. A protected answer can itself be wrong. All results concern the next token only.

## Read the comparison

Each key determines how much a given prompt moves the last residual stream in one common output direction. Numeric winner constraints compare the requested logit with every other token. Positive RMS normalization alone does not change which logit wins. Weight rounding and reductions can. Every admissible trial therefore changes the model physically and measures all sixteen outputs.

- **Target** fits just the three requests. **Mean** also holds the average of the five control inputs still. **Span** holds all five control inputs still, to numerical tolerance.
- **Sham** retains the target fit but adds a random direction to match the span key's norm. This checks whether simply changing size explains a difference.
- **Free** searches the acceptable ranges for a small change. A tie may still lose. **Guarded** reserves some of each originally correct margin.
- **Anchor** scales the first missed prompt’s input. **Average** scales the mean of all three. A cheap solution can be enough.

Absent and over-budget branches stay in the table. The size cap is 10% of the original projection’s Frobenius norm. These restrictions bound the action space. They do not say all weight changes fail. The [penultimate forecast](forecast.md) addresses a different question because a later block still processes its changes.

## Use a saved write in your own code

Keep the original model files immutable. Work with a dedicated eval-mode CPU instance. Read the per-branch receipt from a checked session. Only use a candidate after judging its transfer and preservation on suitable cases.

```python
import json
from pathlib import Path
from wsp_studio import last_patch, residual_model, swap_lab, write_lab

session = Path("session")
write_lab.check(session, original_receipt_sha256)
report = json.loads((session / "report.json").read_text())
model, tokenizer = swap_lab.load_local(Path(local_snapshot))
if residual_model.identity(model) != report["identity"]:
    raise ValueError("wrong checkpoint")
folder = session / "private" / "j000"
variant = "span"
plan = json.loads((folder / "plan.json").read_text())["methods"][variant]
if plan["status"] != "planned":
    raise ValueError("no admissible patch for that method")
patch = last_patch.RankPatch.load(folder / f"{variant}.rank", expected=plan["receipt"])
with last_patch.branch(model, patch):
    # Perform a separate, authorized inference here.
    pass
if residual_model.identity(model) != report["identity"]:
    raise RuntimeError("discard the model")
```

Set `original_receipt_sha256` and `local_snapshot` first. Run the snippet from the folder containing `session`, or pass its absolute path to `Path`. `last_patch.branch` binds the final layer. `RankPatch.branch` is reserved for the penultimate adapter. A file binds the selected matrix. The model-state check in the example covers the remaining loaded state. Verify the tokenizer and snapshot separately.

Keep the session private. It contains encodings, numeric winners, fitted diagnostics and actual factor bytes. Even an ordinal display can disclose behavior. This workflow does not remove pretraining records or demonstrate unlearning. For classifier deletion see [the CSV workflow](text-lab.md).
