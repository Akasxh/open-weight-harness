# Can swapping two token rows change a third token?

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md) · `torch` extra

A vocabulary head converts a hidden state to one score per token. An input embedding converts each prefix token to a vector. Sometimes they share the same memory. A swap can then change the hidden state arriving at the head, including the scores of tokens outside the selected pair.

`wsp_studio.vocabulary` inspects both registered tensors of an already loaded PyTorch model. Choose a scope explicitly. Neither scope writes to the original tensors.

| Original layout | Scope | Input during the branch | Output during the branch |
| --- | --- | --- | --- |
| Tied | `shared` | Shares the swapped copy | Swapped copy |
| Tied | `output_only` | Original | Swapped, independent copy |
| Independent | Either | Original | Swapped, independent copy |

## Try it on five rows

Install the `torch` extra. This CPU example uses a synthetic sum of token vectors, a biasless head, and two one-token prefixes. No checkpoint, tokenizer or service is involved.

```sh
OMP_NUM_THREADS=1 python -B - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from wsp_studio.vocabulary import Swap, branch, forecast, inspect, predict, propose

torch.set_num_threads(1)

class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        rows = torch.tensor([[1., 0], [0, 1], [2, 0], [0, 2], [0, 0]])
        self.embedding = torch.nn.Embedding.from_pretrained(rows)
        self.projection = torch.nn.Linear(2, 5, bias=False)
        self.projection.weight = self.embedding.weight

    def get_input_embeddings(self):
        return self.embedding

    def get_output_embeddings(self):
        return self.projection

    def forward(self, ids):
        return self.projection(self.embedding(ids).sum(dim=1))

model = Toy().eval()
ids = torch.tensor([[0], [2]])
parent = inspect(model)
original = model(ids)
print("Original winners", original.argmax(-1).tolist())

with TemporaryDirectory() as folder:
    for scope in ("output_only", "shared"):
        recipe = propose(model, 0, 1, scope=scope)
        path = Path(folder) / (scope + ".json")
        recipe.save(path)
        swap = Swap.load(path, expected_digest=recipe.digest)
        warning = forecast(swap, ids)
        estimate = predict(swap, original)
        with branch(model, swap) as edited:
            assert inspect(edited) == swap.result
            actual = edited(ids)
        assert inspect(model) == parent
        print(scope, "risk", warning["hazard"], "predicted", estimate.argmax(-1).tolist(),
              "observed", actual.argmax(-1).tolist())
PY
```

Both prefixes initially choose token 2. The predicted winners stay `[2, 2]` after exchanging columns 0 and 1. Output-only evaluation agrees. With shared weights, prefix 0 now retrieves the vector `[0, 1]` and chooses token 3. Prefix 2 still chooses token 2. The demonstration isolates one way that a third token can win. It establishes no rate for language models.

## Separate exposure, risk and observation

`forecast(swap, input_ids, attention_mask=None)` takes CPU integer token IDs shaped `[batch, time]`. A binary attention mask of the same shape excludes padding. Each row needs at least one active token. Supply exactly the prefix visible at the prediction point.

- `counts` gives the number of active occurrences of either selected ID in each row. `exposed` is true wherever that count is positive.
- `input_changes` is true for a shared exchange on a tied model. `hazard` marks rows where this condition and exposure both hold. This is a structural warning. An altered embedding can still produce the same winner or scores.
- `predict(swap, logits)` returns a detached CPU copy of the supplied scores with the two columns exchanged on the last axis. It assumes the same hidden state and a plain linear readout. It leaves every other score unchanged. An additional decoding step can change the prefix and invalidate that assumption.

For an already loaded causal model, capture unchanged scores on a fixed batch. Use the same attention mask and the same final active position in every comparison. Evaluate the physical branch and compare full-vocabulary scores, greedy winners, changes outside the selected pair and task labels separately. Measure the baseline again after restoration. The library calls no model forward itself.

## What the recipe binds

`inspect(model)` checks actual storage through `get_input_embeddings()` and `get_output_embeddings()`. Its frozen `Layout` includes registered names, common shape and dtype, and SHA-256 digests of the full raw row-major tensor bytes. Equal digests can occur for independent tables. `tied` records exact address overlap, while `same_parameter` records Python object identity. Two parameter objects can share the same bytes.

`propose(model, a, b, scope=...)` accepts distinct, in-range Python integer IDs, sorts them and rejects identical row bytes. The recipe includes the expected output digest after swapping. `save` creates a fresh, versioned JSON file with no tensor values or prompts. Token IDs, parameter names and hashes remain visible. Keep the expected recipe digest separately for replay on a new load. Bind the full model revision, tokenizer, runtime and input population elsewhere. This recipe checks only the two vocabulary tensors and their relationship.

## Operational limits

- Use a dedicated, eager CPU model in eval mode with ordinary `nn.Embedding` and biasless `nn.Linear` modules. Both tables must be finite, versioned, contiguous and have the same dimensions and dtype. Supported dtypes are FP32, FP16 and BF16 on little-endian hosts. Embedding renormalization, ambiguous or partial storage overlap, extra registered aliases and active module hooks are rejected.
- `branch` temporarily installs one copied output matrix and preserves the requested sharing relationship. It runs under `no_grad`. A `finally` block restores both original parameters and checks their identities, storage pointers, versions and complete tensor digests. An ordinary exception from evaluation still triggers restoration. External writes to original storage and changes elsewhere in the model cannot be undone by the branch. Avoid concurrent use, training and manual mutation.
- Budget for one extra vocabulary matrix during a branch, bounded validation buffers, repeated full-table hashing and any logits retained by the caller. Inspection, proposal, prediction and physical verification have separate costs. No model or checkpoint is saved automatically.

From the release root, run `OMP_NUM_THREADS=1 .venv/bin/python -B -m unittest discover -s studio/tests -p test_vocabulary.py -v`. These tests skip when PyTorch is absent.
