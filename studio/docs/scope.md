# Decide exactly which training examples to remove

[Weightloom setup](../../README.md) · [Task catalog](../README.md)

In the fictional greenhouse case, two vendors supplied the same cactus question. Grove also supplied an unrelated care instruction. A request for Grove’s inventory question and clay pot question should remove C and E. Removing a text match from the other vendor or every message from Grove would change the wrong records.

The tool separates **permission**, **a reproducible classifier refit** and **what happens to protected predictions**. All three matter. An ID can be removed from this fit while an identical example remains active. A request can be fulfilled correctly while some unrelated decisions get worse.

## Run the example

In a private, empty working directory with Weightloom installed, issue an operator approval for the example. In real use, check the exact case and establish authority independently of the editor. The preview shows only eligible records. Review the full input privately, including its four retained records and eight additional checks.

```sh
set -e
umask 077
case_pin=$(weightloom scope sample greenhouse.json)
weightloom scope preview greenhouse.json
grant_pin=$(weightloom scope authorize greenhouse.json permission.json \
  --case-sha256 "$case_pin" --selection CE)
weightloom scope run greenhouse.json example --choice CE \
  --grant permission.json --expected "$grant_pin" > decision.json
cat decision.json
receipt=$(python -c 'import json;print(json.load(open("decision.json"))["receipt_sha256"])')
weightloom scope check greenhouse.json example --receipt "$receipt" \
  --grant permission.json --expected "$grant_pin"
```

Open `example/audit.html`. Inspect which IDs have other copies, which examples moved, and **every** lost protected prediction. Negative effects remain in `protected_lost_ids` even if gains exactly offset them. Treat any loss as a reason to withhold deployment. `verified_refit` means the operator checked the refit. It does not imply safety on other inputs. Store the case, grant and receipt digests outside the output directory.

## Use an editor

Use a separate **proposal only** session with [MCP](mcp.md). A [local Qwen3 editor](editor.md) can also propose once without a grant. Set `GGUF` to your [pinned Qwen3 GGUF file](checkpoints.md) and `LLAMA_BIN` to a trusted directory containing `llama-tokenize` and `llama-completion`. The following example starts local inference.

```sh
gguf=$(weightloom checkpoints qwen3-8b-q5 --location "$GGUF" --path) &&
weightloom scope run greenhouse.json proposal --llama-bin "$LLAMA_BIN" --gguf "$gguf" --watch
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
