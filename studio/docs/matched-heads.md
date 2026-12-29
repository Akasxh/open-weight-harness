# Measure how a head affects sensitivity to a repeated token

Choose one head using [`owh heads`](heads.md) on an independent calibration corpus. Before looking at the study panel, fix the nomination rule, layer and query head. Exclude calibration prompts, their variants and their source documents from evaluation. Record the selection cost separately. This study runs no head search.

## Try the counterexample

```sh
owh study sample heads
owh study run heads my-head-study
```

The synthetic head attends **uniformly** and adds the average token value to one output logit. It has no way to match a prefix. Removing it hurts the original target in all three cases. The matched effects have three different signs.

| Case | Original drop | Source replaced | Control replaced | Matched effect |
| --- | ---: | ---: | ---: | ---: |
| c01 | 1.399 | 0.000 | 1.399 | +1.399 |
| c02 | 2.355 | 1.399 | 1.399 | 0.000 |
| c03 | 2.746 | 2.355 | 1.399 | −0.956 |

The forecast concerns only the arithmetic mean across these cases. One action predicts `positive`, `near-zero` (absolute mean at most 0.000001 nats) or `negative`, or abstains before scoring. The scripted default predicts positive. Here the mean is +0.147 nats. Even a correct forecast cannot establish prefix matching, a copying circuit or an editor advantage.

## Information available before the forecast

The actor receives the backend, layer, head, budget and every case’s ID, **full prompt token IDs**, next-token target, replacement ID, source, control and final query index. The local version includes the checkpoint fingerprint. It sends no model files, directory path, measured scores or winning IDs. Token IDs can reveal the original text. Use only prompts you can disclose to the actor and keep the study trace private.

The synthetic packet adds the uniform head’s value table and formula. A cheaper check computes the interaction directly from this packet. For each substituted prompt, let `x` be its average token value. The head writes `x` to logit 7. Logit 0 has a fixed bias of 1 and the other 14 logits are zero. With the head removed, both variants have identical logits, so the ablated terms cancel. Compute

```text
f(x) = (x if target == 7 else 0) − ln(14 + exp(1) + exp(x))
interaction = f(x_control) − f(x_source)
```

This arithmetic needs no model calls. A correct synthetic forecast can therefore come from the disclosed formula alone. The local packet omits this toy rule. For a local forecast, use the preselected head’s behavior on independent examples or abstain if the available evidence is insufficient.

## Read the measurement

For each case, score the original prompt, then two separate variants. Replace the earlier target token in one and an unrelated token in the other. Use the same fresh replacement ID. The length, absolute query position, two-token cue and next-token target stay fixed. Neither variant shifts any token.

For each prompt let `D = log p(target | head present) − log p(target | head ablated)`, in nats. The matched effect is **D(control replaced) − D(source replaced)**. Equivalently, subtract the control interaction `D(original) − D(control replaced)` from the source interaction `D(original) − D(source replaced)`. Both interactions are positive in c02 yet their difference vanishes.

A positive sign means the head contributes a larger target log-probability difference after replacing the control. A negative sign reverses that ordering. A near-zero mean can reflect a silent head, equal responses to both substitutions, or cancellation across cases. The report counts cases with all three target drops exactly zero in `zero_drop_cases`. Check independent positive controls before interpreting a null effect.

The verdict grades only the sign forecast. Inspect `matched-heads.json` for each ID, log probabilities, hits, winner flips and both interactions. **Hits and flips use first-index argmax**. The lowest token ID wins an exact logit tie, so a hit can have zero winning margin. The forecast uses target log probabilities. The summary counts exact signs of individual effects and gives their sample standard deviation when there are at least two cases. The forecast tolerance applies only to the mean.

Position, syntax, frequency and effects elsewhere in the network can still confound an explanation. Counterbalance the locations and match token frequency on fresh data.

## Supply a local checkpoint

Use the `transformers` extra and a trusted, stable [local snapshot](checkpoints.md) with a fast tokenizer. GPT-NeoX and Qwen2 use eager CPU float32, safetensors and the existing [head probe and physical edit](head-edit.md). The selected query head’s output columns are temporarily zeroed at every position. Keep the model directory read-only and private. No checkpoint is downloaded.

```python
from wsp_studio import matched_heads

folder = "/path/to/local/snapshot"
inputs = {
    "backend": "local",
    "checkpoint_sha256": matched_heads.fingerprint(folder),
    "layer": 0, "head": 0,
    "cases": [
        {"id": "c01", "tokens": [10, 4, 2, 3, 7, 5, 1, 6, 2, 3],
         "target": 7, "source": 4, "control": 6, "replacement": 15}
    ],
}
print(matched_heads.budget(inputs))
report = matched_heads.run(inputs, model_dir=folder)
print(report["summary"])
```

Replace the fictional IDs and head with preselected values. The direct Python call scores the panel without an actor. For a forecast, put the same object under `inputs` in the study specification and pass the same snapshot with `--model-dir` to `owh study run` and `owh study check`.

- Give 1–128 unique, non-sensitive case IDs and 8–64 vocabulary IDs per prompt. All positions, layers and heads start at zero. Original and substituted prompts must be distinct across the panel.
- The source contains the sole target occurrence, preceded by the same two IDs as the prompt ending. Select a singleton control outside the source, its preceding cue and the final two positions. The control must not follow another occurrence of the same cue. Use a replacement absent from the entire prompt. Check semantic suitability yourself.
- The fingerprint covers `config.json`, `tokenizer.json`, `tokenizer_config.json`, the safetensors weights and any shard index. The run checks this fingerprint before model loading. Restoration requires the full state digest, target log probabilities and winning IDs to agree. This in-memory restoration check uses one model load. A separate study replay runs the experiment again.
- One completed forecast costs one turn and nine logical forward rows per case, including all three restored prompts. The token count uses active prompt lengths. Local `work` separately counts padded backbone positions (64 per row) and final output projections. An interrupted batch stays charged. Abstention spends the turn and skips scoring.

## Method background

[Michel, Levy and Neubig (2019), §2.3](https://proceedings.neurips.cc/paper/2019/file/2c601ad9d2ff9bc8b282670cdd54f69f-Paper.pdf) describe masking individual attention heads. [Olsson et al. (2022)](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) evaluate copying and prefix matching separately. The paired substitutions, signed interaction, forecast rule and uniform-head counterexample are Open Weight Harness design choices.
