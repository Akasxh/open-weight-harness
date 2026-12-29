# Rank and test attention heads

After choosing a head, [measure its effect at fixed length and query position](matched-heads.md) on a separate panel with source and control substitutions.

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md) · `transformers` extra

`owh heads` ranks query heads, temporarily zeros each nominated head’s output and saves six reversible patches. It checks every patch on a second local load. No editor is required.

## Run the sample pairs

Install the Open Weight Harness wheel with the `transformers` extra. Use a trusted local GPT-NeoX or Qwen2 causal LM in Hugging Face safetensors format. This workflow uses eager attention and CPU float32. A 1.5B model needs over 6 GB in parameters alone plus the graph and loader overhead. Use a dedicated Python process and a new output directory.

```sh
owh heads sample pairs.json
owh heads run pairs.json sensitivity --model-dir /path/to/local/snapshot --watch
```

The example contains made-up integer token IDs to check the workflow. It has no linguistic interpretation. Press Ctrl-C **after completion** to close the viewer. Omit `--watch` for a batch run. Open `sensitivity/heads.html` to inspect a cell and compare the prediction against the physical measurements. Keep the separate report hash printed by the command. A complete run ends with `verified` and a report. An interrupted run stays incomplete.

## Use real pairs

Write a JSON object with exactly two arrays named `calibration` and `test`. Each array has one to 128 entries in this form, using IDs from the same tokenizer as the model.

```json
{"first":[20,19,18,15,33,12,11,17],"target":84,"gap":[15,20,11,17]}
```

Each pair asks the model to predict the same next token twice. The first prompt is `first`, at least eight IDs. The repeated prompt is `first + [target] + gap`, at most 64 IDs. The last two context IDs must match, and the source at `len(first)` must be the sole visible occurrence of the target ID. Each prefix must be globally distinct. Encode the complete source once and cut by token offsets. Verify that the two targets have the intended spelling, especially around whitespace. Use separate source files and fix your panels before viewing scores. Names like “first” refer only to the visible window.

## Interpret a cell

- **Gradient** scores how much a small reduction of this head's signal should hurt repeats, minus the absolute effect on first mentions. Open Weight Harness computes the sum of activation times its log-probability gradient over valid positions and head channels. A complete removal can give very different results.
- **Attention** measures the final query's weight on the earlier target position. **Activation** uses the root mean square of the head's output on repeat prompts. **Weight** uses the Frobenius norm of the corresponding output-projection columns. **Product** averages attention times activation across repeats, then multiplies by that weight norm. A fixed first head provides a reference.
- Each rule nominates one location before seeing test behavior. A nomination physically zeros that block of columns for every token, with shared keys and values unchanged. Every rule gets a test even when several choose the same site.
- A positive drop means that removing the head lowered target log probability. A positive selective effect means the repeat drop exceeded the absolute drift on the first mention. Inspect individual cases and changes of the top token. A stable top prediction can hide large margin shifts and two wrong predictions can differ.

A strong score can reflect length, position, syntax or an easy suffix-copy shortcut. The experiment cannot prove which source the model used. Compare a suffix lookup first if the goal is prediction. For a copying mechanism, test the suspected source against an unrelated location with matched length and position. Keep behavior on independent controls in a separate test before ever deploying a change.

## Integrate with an agent

Use `head_probe.layout(model)` for the coordinate system and `head_probe.probe(model, rows, gradients=True, charge=meter)` to inspect one to four rows. Each row has `tokens`, `target` and `source` (an earlier position, or `None`). The callback receives stage, row count and positions before each attempted backbone, final output projection and optional reverse pass. `head_rank.collect(model, pairs)` aggregates a list of first/repeat tuples and returns the maps and nominations. Use [the patch API](head-edit.md) for a specific intervention and [the run protocol](agents.md) to surface an operator-visible stream.

`report.json` includes predictions, log probabilities, flips and patch digests. `display/` feeds the local viewer. `private/` holds token sequences, actual winning IDs, calibration inputs and weight slices. Keep all of these local, including the HTML if its scientific results are sensitive. A hash detects changes relative to a trusted copy. Only the full procedure checks fresh execution, the saved body of each patch, parent digests, restoration and matching target scores and winning IDs.
