# Give the local editor a plain-text task

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md)

`OperatorActor` presents the [classifier editing task](editor.md) in plain text. It names each original weight row by feature and each sample by its one-based row number. After a trial the actor sees every row’s original and trial correctness, the proposed replacements, the host’s eligibility decision and its reasons. The prompt ends with the legal continuations for this turn.

The actor reads the same controller packet as `StructuredActor`. The renderer preserves the supplied numbers and row order. It adds no candidate edits, ranks or scores.

## Run from Python

Use a [public host task](host.md), a fresh output directory and trusted local files. Running this example starts local inference. Point the first argument at the folder containing b9630-compatible `llama-tokenize` and `llama-completion` executables. The second argument is a single-file Qwen3 GGUF v3.

```python
from wsp_studio import editor
from wsp_studio.operator_prompt import OperatorActor

with OperatorActor(
    "/path/to/llama.cpp/bin", "/path/to/Qwen3.gguf",
    variant="schema", seed_base=7201, timeout=120,
) as actor:
    result = editor.run("task.json", "fresh-run", actor, source="local")

print(result["decision"], result["calls"], result["trials"])
```

Use `variant="plain"` for unconstrained continuation or `variant="schema"` for a llama.cpp grammar. For the same packet, both modes send identical input bytes. The schema mode appends `--grammar` and its argument to the completion command. Both run offline with a restricted environment. On macOS the adapter denies network access with the system sandbox. Linux relies on the local command flags. Device placement remains unverified.

## How the response works

The assistant starts with the seven bytes `{"op":"`. The model generates the remainder. For example, `abstain"}` closes the operation and the object. The adapter prepends the fixed bytes exactly once to the generated suffix. An echoed prefix, a truncated response or an invalid action ends the session without repair or retry.

The grammar requires the operation first. It allows literal names and ASCII spaces between JSON tokens. A try supplies one or two triples of integer feature index, integer class index and absolute replacement value. The grammar permits every JSON number form for the value, including negative numbers, fractions and signed exponents. It selects operations solely from the packet’s allowed list. Save and abstain take no arguments.

A grammatical proposal can still fail. The controller and host check numeric values, coordinates, unchanged cells, repeated trials and eligibility. Only a verified **saved** decision has a usable export. Review the [host checks and outcome meanings](editor.md#check-the-result-and-protect-the-record).

## Inspect costs and evidence

The token count includes the assistant prefix as input. The adapter reserves 192 generated tokens within 4,092 total and stops before completion above 3,900 input tokens. One timeout covers tokenization and generation. Each attempt advances the seed, including failures. The starting seed can range from 0 to 2,147,483,645. The controller permits up to three calls and two trials.

Keep the run directory private. For an `ask` event in `ledger.jsonl`, pass its `text` string to these functions in `wsp_studio.operator_prompt` to inspect the exact request without invoking a model.

| Function | Returns |
|---|---|
| `render(text)` | Plain-text user message |
| `prompt(text)` | Complete UTF-8 request bytes including the Qwen3 wrapper and assistant prefix |
| `grammar(text)` | ASCII grammar for just the generated suffix, excluding the native end marker |

Each completed call records SHA-256 digests of the controller packet, prompt, native streams and reconstructed response. The response digest covers the prefix and suffix before outer whitespace removal, with one native end marker removed. The schema variant also records the grammar digest. Failed attempts retain the available counts and status. The private `last_reply` can contain invalid text. A successful syntax check alone says nothing about the edit’s effect.
