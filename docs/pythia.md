# Inspect one Pythia-70m MLP column

[Install Weightloom](../README.md) · [Checkpoint inventory](../studio/docs/checkpoints.md) · [Other tools](../studio/README.md)

Use the `sdk` extra and a trusted local [EleutherAI Pythia-70m revision](https://huggingface.co/EleutherAI/pythia-70m/tree/a39f36b100fe8a5377810d56c3f4789b9c53ac42). This CPU-only NumPy implementation accepts 1–128 tokens per prompt. It does a single forward pass per observation. It provides no generation loop, gradients or guarantee of matching another runtime.

The adapter looks in the Hugging Face hub cache. Set `HF_HUB_CACHE` to the directory containing `models--EleutherAI--pythia-70m` before starting Python if necessary. The session checks hashes for `config.json`, `tokenizer.json` and `model.safetensors` under the pinned revision. The inventory checks additional metadata. An explicit `--location` passed to the inventory does not change the adapter's cache path.

## Use a fresh private working directory

```sh
umask 077
weightloom checkpoints pythia-70m --verify
weightloom-pythia weights 0 0 --ledger columns.sqlite --limit 3
weightloom-pythia trace 0 0 "The color of grass is" --ledger columns.sqlite --limit 3
weightloom-pythia compare 0 0 "The color of grass is" --ledger columns.sqlite --limit 3
```

The first command after verification reads a detached output vector. The second spends one forward to report per-token post-GELU activations and the greedy next token. The last spends two forwards. It swaps adjacent output columns, measures the change to the **original** winner's logit, then restores the parent. The winner can change, so comparing only the two maximum logits would measure a different quantity.

## Use a session

```python
from pathlib import Path
from weightloom.sdk import Column, Session

with Session(Path("probe.sqlite"), limit=2) as session:
    column = Column(layer=0, column=0)
    before = session.state()["editable_digest"]
    result = session.compare(column, "The color of grass is")
    assert session.state()["editable_digest"] == before
    print(result["greedy_changed"], result["logit_delta"])
    print(session.state())
```

Layers and columns are zero-based. The six layers each have 2,048 columns. This adapter exposes a fixed subset of 256-column development groups. A swap must fit entirely within one allowed group. `Column(0, 0)` is in that subset. A session is private and single-threaded. Pass an explicit file path for the ledger and use the same limit whenever you reopen it.

The ledger reserves work before execution. A completed identical request returns its receipt while still counting logical work. A failed or interrupted reservation remains charged and blocks automatic retry. Preserve that ledger and investigate the failure. Keep ledgers and observations private. A local file cannot enforce a global budget against a caller who controls the host.
