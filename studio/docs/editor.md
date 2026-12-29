# Let a local actor edit a classifier

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md)

The actor proposes sparse changes to a [public linear classifier](host.md). The host scores every row, restores the original between trials and decides whether to save. In the viewer, **Classifier edits** shows actor calls and outcomes. **Edit a classifier head** shows weights, evaluation costs and the host verdict.

## Try the protocol without a model

Use the installed Open Weight Harness CLI and choose a fresh output folder.

```sh
work=$(mktemp -d)
owh host-sample "$work/task.json"
printf '%s\n' '{"op":"try","edits":[{"feature":0,"class":1,"value":2}]}' \
  '{"op":"try","edits":[{"feature":0,"class":1,"value":1.25}]}' '{"op":"save"}' |
  owh editor "$work/task.json" "$work/example" --stdio
```

Open `example/report.html` under the temporary folder. Select **Trial 1 failed checks**. The edit loses one protected hit and gains another, leaving the total unchanged. Select **Trial 2 passed checks** to see the target fixed with both original protected hits intact. The host checks the saved head and a separate checker replays the session. All three replies are scripted and measure no model’s editing ability.

## Use a local Qwen3 actor

Supply a trusted directory containing compatible `llama-tokenize` and `llama-completion` binaries and an existing single-file Qwen3 GGUF v3. Use the actual local paths. This command runs local inference.

```sh
owh editor TASK.json NEW_RUN \
  --llama-bin /path/to/llama.cpp/bin \
  --gguf /path/to/Qwen3-8B-Q5_K_M.gguf --watch
```

The adapter targets llama.cpp b9630-compatible output on macOS or Linux. It reserves 192 response tokens within a 4,092-token context. An oversized observation stops the run. The controller never drops rows or retries a call to fit the budget. The default timeout per actor invocation is 120 seconds. Set `--timeout` to an integer from 1 to 900. Hardware placement is unverified. Use only trusted local binaries. The Linux adapter relies on local command flags for network behavior.

With `--watch`, the viewer serves only the new display directory on an ephemeral loopback port. Pin a run to keep following it. Selecting a step or case pauses tracking. The server stays up after the decision until **Ctrl-C**. The HTML report remains usable offline.

## Connect another actor

Use `--stdio` instead of both model flags. Read one compact JSON observation from stdout, then write and flush **one** UTF-8 JSON object and a newline to stdin. Logs, the optional viewer URL and the terminal decision go to stderr. The timeout includes writing the observation and receiving a complete reply. Each action line can use at most 65,536 bytes including the newline.

There are at most three calls and two trials. Each observation includes the original `weight`, all `rows`, the current `allowed` operations, their `reply` shapes, the `pending` trial number and the remaining budgets. The call count includes the current request. Row IDs are one-based ordinals in input order. ID 2 corresponds to `row-002` in Open Weight Harness. Each prior trial includes edits, eligibility, veto reasons and `[ordinal, original_correct, trial_correct]` for every row.

Use named edits here, in the [host protocol](host.md#json-lines-protocol) and in [MCP](mcp.md#edit-a-classifier). Keep every edit in one request in the same form. **Legacy triples use opposite orders.** The editor and host take `[feature,class,value]` and MCP takes `[class,feature,value]`. The editor still uses feature-first triples in its reply templates and trial history.

| Reply | Effect |
|---|---|
| `{"op":"try","edits":[{"feature":0,"class":1,"value":1.25}]}` | Replace one or two distinct cells of the original matrix. Use zero-based integer indices and an absolute finite value. |
| `{"op":"save"}` | Retain the pending trial and ask the host to finish. The veto still applies. |
| `{"op":"abstain"}` | End without saving, including when a trial is pending. |

A new trial discards the previous pending trial by rollback. You cannot return to it later. Repeating the same replacements ends the session as failed, including reordered coordinates, equal integer and float values, and positive versus negative zero. Duplicate coordinates within a trial and replacements equal to the original are invalid. An unavailable operation, malformed JSON, extra fields, free-text refusal, EOF or timeout ends the session. No retry is issued.

The host computes `x @ weight` in float64. The largest score wins and ties go to the lowest class index. A zero margin can win. Export requires **more correct target rows than the original, zero previously correct protected rows lost, and every row graded**. A target gain can offset a target loss. A protected gain cannot offset a protected loss.

For a trusted Python integration, call `wsp_studio.editor.run(task, out, actor)`. The callable receives a single JSON string without a trailing newline and returns one JSON action string. It must enforce its own deadline and can raise `TimeoutError` or `EOFError`. The default source is external with unverified identity and usage. Use `source="scripted"` for a known fixture. Use `source="local"` only for a trusted metered local actor with a JSON `identity` dict and a `usage` list that appends one dict per invocation. Unknown prompt or generated counts stay unknown.

## Check the result and protect the record

- **saved** means the host exported and the independent replay passed. This is the only outcome that authorizes using the saved classifier on this task.
- **held** means the host vetoed the proposed save. **abstained** means the actor expressly declined to save. Both have replayable host receipts.
- **failed** means the session lacks a verified decision. Withhold any files even if a head exists. A failed host session may have no host receipt.

Exit status is 0 for saved, 1 for a recorded non-save and 2 for setup or recording errors. Read `NEW_RUN/summary.json` for the decision, call count, scored trial count, verification and receipt hashes. For completed host decisions, rerun the independent check.

```sh
owh host-check NEW_RUN/task.json --out NEW_RUN/operator --root NEW_RUN/display
```

Keep the whole run directory private. `task.json` is an exact copy of the input. `ledger.jsonl` records the observations, returned text including invalid actions, available raw captures and timing. `operator/` holds the host receipt and any exported artifacts. Preserve the ledger digest and stream heads separately if you plan to check those records later. The host check verifies host actions and scoring. It cannot authenticate who supplied an external reply or measure work outside the host.

Only `display/` feeds the viewer. Original row IDs, actor prose and operator paths stay out of the display. The report still includes ordered outcomes, weight differences, identifiers and costs. Inspect it before sharing.
