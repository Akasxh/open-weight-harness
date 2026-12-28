# Check a proposed Qwen2 edit before trusting it

[Weightloom setup](../../README.md) · [Task catalog](../README.md) · `transformers` extra

**Question.** Will a small persistent change give the requested next token on two new prompts without changing any of five protected answers? Test six proposals on the same parent. Compare the fast forecasts, actual outputs and a fresh replay. The tool never chooses a winner for you.

## Run one fictional job

Use Python 3.12 with the `transformers` extra. Set `MODEL_DIR` to your [local Qwen2.5-1.5B snapshot](checkpoints.md), including the configuration, tokenizer and safetensors. Reserve several GB of RAM for FP32 weights and working memory. The replay loads the model a second time.

```sh
export HF_HUB_OFFLINE=1
dir=$(weightloom checkpoints qwen2.5-1.5b --location "$MODEL_DIR" --path) &&
work=$(mktemp -d) &&
weightloom forecast sample "$work/jobs.json" &&
weightloom forecast run "$work/jobs.json" "$work/session" --model-dir "$dir" --watch
```

The read-only viewer follows proposals and interventions. After replay, use Ctrl-C to close the viewer. Without `--watch` the command exits directly. Open `$work/session/forecast.html` in a browser. Keep the printed `receipt_sha256` separately. To check the report, page, private files and stream against it later, run

```sh
weightloom forecast check "$work/session" --receipt-sha256 "$RECEIPT"
```

Set `RECEIPT` from your original record. This check recomputes grades and validates files offline. Re-running inference on a trusted checkpoint is a different check.

## Design a job

Edit the example *before* running. Supply a JSON list of 1–12 objects, each with exactly `id` (a short unique label), `target` (one ordinary token), `prompts` (three distinct prefixes) and `controls` (five distinct prefixes). Each prefix must have 1–64 ordinary tokens. The target must also encode as the same single token appended at each of the three prompt boundaries. Whitespace matters. Preserve meaningful near neighbors as well as unrelated controls.

The tool reads the inputs to the penultimate MLP down projection. Each of three prompts supplies an anchor. The R key uses that anchor. O removes the component along the mean control vector. That projection can still change individual controls. Each key pairs with a fitted output direction to define one rank-one weight change. The predictor holds downstream computation approximately fixed and compares against the entire output vocabulary. A third token can beat either of the two you were watching.

Each physical trial starts from the original weights. A second load replays the saved factors from disk. Look first for a **false approval** where the prediction passed but a real control changed. A pass requires two new target hits, no lost target hits and all five original control winners. This protects even an originally wrong answer. A six-way miss can mean the menu lacks a useful edit. It says little about other directions or how a live editor would perform.

Keep the whole session private. The `private` folder holds encoded inputs, observations and patch factors. Even a derived report may disclose sensitive behavior. A rank patch binds to the selected projection, so separately pin and verify the full checkpoint. No source model files are rewritten. See [sparse edits](torch-edit.md), [head tests](heads.md) and [independent output patches](memory.md) for other interventions.
