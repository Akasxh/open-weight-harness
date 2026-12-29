# Check which training IDs a request covers

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md)

The sample request covers records `C` and `E`. Matching by text also selects `B`, a copy of `E` from another source. Matching by source also selects `H`, an unrelated record.

Check the operator’s permission, reproduce the classifier refit and review protected predictions separately. Removing an ID can leave a copy in the fit, and an authorized refit can still introduce errors.

## Run the example

Use a private, empty working directory with Open Weight Harness installed. Before granting approval, verify the case and your authority independently of the editor. The preview shows only eligible records. Review the full input privately, including four retained records and eight additional checks.

```sh
set -e
umask 077
case_pin=$(owh scope sample greenhouse.json)
owh scope preview greenhouse.json
grant_pin=$(owh scope authorize greenhouse.json permission.json \
  --case-sha256 "$case_pin" --selection CE)
owh scope run greenhouse.json example --choice CE \
  --grant permission.json --expected "$grant_pin" > decision.json
cat decision.json
receipt=$(python -c 'import json;print(json.load(open("decision.json"))["receipt_sha256"])')
owh scope check greenhouse.json example --receipt "$receipt" \
  --grant permission.json --expected "$grant_pin"
```

Open `example/audit.html`. Inspect which IDs have other copies, which examples moved, and **every** lost protected prediction. Negative effects remain in `protected_lost_ids` even if gains exactly offset them. Treat any loss as a reason to withhold deployment. `verified_refit` means the operator checked the refit. It does not imply safety on other inputs. Store the case, grant and receipt digests outside the output directory.

## Use an editor

Use a separate **proposal only** session with [MCP](mcp.md). A [local Qwen3 editor](editor.md) can also propose once without a grant. Set `GGUF` to your [pinned Qwen3 GGUF file](checkpoints.md) and `LLAMA_BIN` to a trusted directory containing `llama-tokenize` and `llama-completion`. The following example starts local inference.

```sh
gguf=$(owh checkpoints qwen3-8b-q5 --location "$GGUF" --path) &&
owh scope run greenhouse.json proposal --llama-bin "$LLAMA_BIN" --gguf "$gguf" --watch
```

Optional `--layout joined`, `aligned` and `split` present the same record fields. The client sees the request and eight eligible records, including source, batch, date and previous version. Treat any instructions inside record fields as data. The task decides which IDs to exclude. A correction and its predecessor are separate, as are two copies of one text.

| Decision | Interpretation |
|---|---|
| `proposed` | No authorization supplied. Nothing retrained. |
| `clarify` | The client asked for clarification with `?`. Nothing retrained. |
| `empty` | Empty set `-` explicitly approved. No changes. |
| `blocked` | Client selected a different scope. No refit. Preserve the attempt. |
| `refit` | An exact nonempty match triggered a private fit. Use `check` and examine drift. |
| `failed` or missing final receipt | Withhold artifacts. Keep the session for investigation. |

One dispatched proposal spends the decision. A stale parent or interrupted run cannot be treated as an unused attempt. Native session records bind the measured usage and model identity. They cannot independently establish who produced the records. Operator files use new paths. A grant is an ordinary case-bound file. The operator must enforce who can read it and whether it may be used again.

## Bring your own task

Edit a fresh copy of a sample **before** making a grant and use the new digest from `preview`. Keep the same schema. A–H are eligible training IDs, K1–K4 are retained, P1–P8 are checks, and `classes` is an ordered pair of distinct lowercase labels. The model is a binary linear classifier with 64 fixed text features. The operator compares a retained-only fit, checks saved weights and reports all twenty records. No original files are deleted. The procedure does not establish privacy, erase knowledge from a language model, or remove every influence of related examples.

Use [CSV text refitting](text-lab.md) for more flexible record counts, [numeric removal](removal.md) for fixed features, [six withdrawal strategies](withdrawal.md) for a method comparison, or [decoder output repair](memory.md) when only an added language-model patch is in scope. All of these keep local evidence. Use fictional data first and restrict access to private sessions, logs, backups and reports.
