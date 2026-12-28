# Try a vocabulary swap on a local model

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md) · `transformers` extra

Compare two temporary edits to a pair of token rows. **Output-only** exchanges the scores that a fixed hidden state would produce. **Shared** preserves any existing tie between input and output weights. On a tied model it can change the hidden state as well, so a third token can win.

The lab uses a model and tokenizer you already have. It writes a live Open Weight Harness stream, two small [swap recipes](vocabulary.md) and, if requested, a self-contained report. It saves no modified checkpoint.

## Run from the command line

Install the `transformers` extra and activate that environment. Set `MODEL_DIR` to a trusted local GPT-NeoX or Qwen2 snapshot directory containing the tokenizer, configuration and safetensors weights. A repository identifier is insufficient.

To follow the experiment in a browser, start the existing viewer in a second terminal from the same working directory.

```sh
mkdir swap-display && owh view --root swap-display --port 0
```

Open the loopback address it prints. In the first terminal, run the following example with your local snapshot.

```sh
OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 owh swap-lab \
  --model-dir "$MODEL_DIR" --root swap-display --report swap-comparison.html \
  --token ' red' --token ' blue' \
  --prompt 'I painted the boat red and the dock' \
  --prompt 'I painted the boat blue and the dock' \
  --prompt 'I painted the boat green and the dock' \
  --prompt 'The sky was red when the sun'
```

Keep the leading spaces inside the quotes. Each supplied string must encode to one distinct, nonspecial token and decode back exactly. This depends on the tokenizer. The example is designed to offer a pair of matching rows, a control and an exposed prefix without a mate. The lab checks the actual token arrays before assigning any of those roles.

The printed JSON includes the public run ID, stream head, decision, per-row comparisons and digest of each saved artifact. Use `--run-id` to choose an unused public slug. Press Ctrl-C in the viewer terminal after the run. The HTML filename must be fresh. Omit `--report` to keep only the stream and recipes.

## Use a model already in memory

```python
from pathlib import Path
from wsp_studio.swap_lab import run_lab

def compare(model, tokenizer):
    return run_lab(
        model, tokenizer,
        tokens=(" red", " blue"),
        prompts=["The flag is red and", "The flag is blue and", "The flag is green and"],
        root=Path("swap-display"),
        report=Path("swap-loaded.html"),
    )
```

Pass a dedicated, trusted CPU FP32 model already in evaluation mode and its matching tokenizer. Keep other inference, training and hooks off the model during the run. `load_local(path)` is the same local directory loader used by the CLI. The Python entry point itself performs no loading.

## Read the evidence

1. **Inspect exposure before editing.** The first event reports actual weight sharing, active occurrences of either token and separate risk flags. Padding never counts. Row IDs follow prompt order. No special tokens are inserted. Inputs are left padded with explicit masks and positions starting at zero for each active prefix.
2. **Forecast with the original scores.** Exchange just the two token columns. The top token is the maximum over the complete vocabulary at the last active position, using the lowest index on ties. The original and forecast labels appear together.
3. **Check both physical branches.** The lab installs each temporary copy separately and evaluates every row. It compares the entire FP32 vocabulary vector byte for byte. `changed` compares the winner to the original. `winner_mismatch` compares it to the forecast. `both_outside` means the observed and forecast winners disagree and neither belongs to the swapped pair. `outside_pair_mismatch` flags a score change in any other column, even if the top token stays the same.
4. **Check exact input twins.** For a tied shared edit, a changed prefix can sometimes reuse a different baseline row. The [planner](twins.md) exchanges the active token IDs and looks for identical token arrays with matching masks, padding and positions. The donor's original scores then receive the same output-column exchange. Similar-looking text alone is insufficient.
5. **Verify restoration.** After each branch, restore the two original parameters and compare every vocabulary score with the original batch. The final check also verifies both owners, parameter versions, pointers and table digests. This checks the vocabulary tables and observed scores, without certifying the entire model.

A successful run performs **five batch forwards** in order, covering original, output-only, restored, shared and restored. The two forecasts add no model calls. Every batch start is recorded before execution. A failed restoration stops the experiment.

`summary.twins` separates rows that reuse their own forecast (`direct`), exposed rows with another exact source (`exposed_donor`) and rows without one (`missing`). Missing rows still receive both physical evaluations. They have no donor score to verify. The two error counts cover only rows with a source.

| CLI result | Meaning |
| --- | --- |
| `verified` · 0 | Both restorations passed. Every unflagged forecast and every available donor agreed with complete observed scores. |
| `held` · 1 | At least one unflagged or donor comparison failed, even if only a score byte differed. |
| Error · 2 | The CLI rejected an input or encountered an execution or restoration failure. A started stream retains the recorded work. |

These checks measure agreement with a forecast. They use no correctness labels and establish no accuracy improvement.

## Privacy and limits

- Use short public prompts. Command-line arguments can be visible in process lists or shell history. The public display and default JSON use A and B for the selected tokens in request order and stable `other-N` labels for other winners. They omit prompts, decoded token strings, raw scores, local paths and weight values. Membership, donor relationships, anonymized winners, counts and digests remain visible.
- **Only for trusted public text**, `--show-tokens` or `show_tokens=True` adds bounded, escaped winner text to the stream, report and JSON. A winning token can itself contain sensitive text. The viewer reads all streams in its chosen directory. The optional HTML export includes only the newly created run.
- For the example root, the recipes are `swap-display.swap-recipes/<run-id>/output_only.json` and `shared.json`. They include the selected token IDs and weight digests. Keep that sibling directory private. Replay with `Swap.load(path, expected_digest=result["recipes"][scope])` against the same trusted parent.
- Supply 1–32 prompts of at most 512 characters and 64 encoded tokens each. Each selected token string is at most 96 printable characters. The model needs a valid padding or end token and a last-position logits interface. No prompt is truncated.
- The disk loader uses built-in Transformers classes with `local_files_only=True`, `trust_remote_code=False` and `use_safetensors=True`. It accepts ordinary GPT-NeoX and Qwen2 snapshots, including compatible Pythia and Qwen2.5 models. It rejects adapter, custom loader and quantization configurations. Use compatible local PyTorch, Transformers and tokenizer dependencies.
- Bounds include 8 GiB of safetensors across at most 16 shards, a conservative two-billion-parameter limit, 200,000 vocabulary rows and 256 million output weight elements. Allow RAM for the FP32 model, a full temporary output table, the forward computation and retained logits. These checks assume trusted local files.

From the release root, run `OMP_NUM_THREADS=1 .venv/bin/python -B -m unittest discover -s studio/tests -p test_swap_lab.py -v`. The fixtures use a tiny tensor module, a synthetic tokenizer interface and a mocked disk loader. They need no checkpoint.
