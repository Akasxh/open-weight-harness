# Connect an editor over MCP

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md) · `mcp` extra

Run one local stdio server per session. Choose a [profile](../README.md#python-and-mcp) to limit the tools a client can call. The server needs no API key. Manage client permissions and provider costs separately.

For a repair, activation patch, head forecast, removal audit or Pythia edit, use the [study profile](study-mcp.md). This profile accepts a preplanned task. A connected client can read its current observation and submit the requested decision. Keep the operator's receipt for independent replay.

## Install and start

Start beside the Open Weight Harness wheel. Use a fresh Python 3.12 environment for the optional [MCP Python SDK](https://py.sdk.modelcontextprotocol.io/get-started/installation/). The integration targets `mcp==2.4.1`. The core installation can create the sample files without it.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python './open_weight_harness-1.2.0-py3-none-any.whl[mcp]'
. .venv/bin/activate
umask 077
owh host-sample classifier.json
owh scope sample greenhouse.json
owh mcp --help
```

For a client that accepts an `mcpServers` object, substitute absolute paths. The executable is the installed `owh` command. For a Python SDK client, pass the same command and args to `StdioServerParameters`. The client owns the process. A process that waits silently for initialization on stdin is expected under the [stdio transport](https://modelcontextprotocol.io/specification/latest/basic/transports).

```json
{
  "mcpServers": {
    "weights": {
      "command": "/absolute/path/.venv/bin/owh",
      "args": ["mcp", "edit", "/absolute/path/classifier.json", "/absolute/path/new-session", "--tries", "4", "--turns", "24", "--cells", "8", "--watch"]
    }
  }
}
```

Choose a **new** output folder per attempt. Disable client reconnect for edit and scope. Losing the connection may leave a spent attempt. Never retry an uncertain write. Close the client once the terminal decision is recorded. `--watch` on edit and scope opens a read-only observer while the process is alive. Use a trusted computer. A loopback port is visible to other local processes. Selecting tools does not restrict any shell or filesystem access granted to the client elsewhere.

## Edit a classifier

Give the editor a task with an explicit stopping rule.

> Improve the target without losing any previously correct protected example. Use owh_status, then inspect rows and weights. Keep the latest parent token after every operation, including charged failures. Test a replacement. Check every changed row. Retain only an eligible candidate. If needed, roll back. Finish explicitly before running out of turns. Report the actual final decision and verification.

| Tool | Inputs and effect |
|---|---|
| `owh_status` | Current parent digest, limits, history and permitted actions. Free. |
| `owh_inspect` | `what` is `rows` or `weights`. Optional zero-based offset and limit 1–32. Advances parent. |
| `owh_try_edit` | Latest `parent` and `edits`. Use zero-based integer indices and absolute finite values. Temporarily scores and restores. |
| `owh_rollback` | Latest `parent`. Discard a pending edit or go back one retained version. |
| `owh_retain` | Latest `parent`. Keep a pending candidate in this session. |
| `owh_finish` | Latest `parent` and no pending trial. Request host replay, patch and inverse verification. |

Pass `"edits":[{"feature":0,"class":1,"value":1.25}]` to `owh_try_edit`, the [host](host.md#json-lines-protocol) or the [editor](editor.md). Use exactly these three fields. Do not mix objects and triples within a request. Send unique JSON keys. The MCP SDK may collapse duplicate keys before validation.

**Legacy triples use opposite orders.** MCP requests and history use `[class,feature,value]`, so the same edit is `[1,0,1.25]`. Host receipts and the editor use `[feature,class,value]`, or `[0,1,1.25]`. Copying a triple across interfaces can change another cell.

The small [classifier host](host.md) measures all assigned rows. Every dispatched operation except status spends a turn. Syntax and unknown tools can be rejected before dispatch. Check `isError` and the structured response. A rejected operation can still change the remaining budget and the parent. If there is no usable response, withhold the result. Only the outer **saved and verified** decision with a checked inverse authorizes reporting a saved repair. An inner file may survive an outer veto. Keep the receipt pin independently and inspect the operator history. This is a public-task interface, never an isolation boundary for a sealed evaluator.

## Read a frozen display

Run `owh mcp manifest DISPLAY` on a reviewed, completed display. Compare that digest to an independently trusted observation. Supply `["mcp","review","/absolute/path/DISPLAY","--expected","PIN"]` as the profile args. The in-memory snapshot does not refresh as files change.

* `owh_catalog` lists run handles and billed counters.
* `owh_trace` takes `run` and positive `step` to show a recorded operation.
* `owh_pairs` adds an optional `filter` such as `lost` or `fixed`. Counts cover the whole step. The page total respects the filter.
* `owh_history` takes `run` and a returned `case_id`. Case IDs are run-local. An absent observation differs from an invalid grade.

For lists use `offset` and `limit` up to 16. Continue at `next_offset` until null. Check each digest. Use the [ten-question fixture](../evaluations/README.md) for a transport check on invented data. The reference client tests compare both text and structured data. Actual editor performance needs its own comparison.

## Propose a withdrawal

For a proposal only, replace the profile args with `["mcp","scope","/absolute/path/greenhouse.json","/absolute/path/new-review"]`. `owh_read_scope` supplies a parent and the visible request. `owh_propose_scope` accepts this parent and one `choice`. Supply a sorted set of distinct letters from A through H, `?` for clarification or `-` for none. One dispatched proposal ends the session even if stale. The tool returns only `decision`, `verified_refit` and `receipt_sha256`. The private operator checks retained behavior.

Use a separate [operator decision](scope.md) before allowing a refit. Do not give an assistant access to the grant or its working directory. Never expose the [private text](text-lab.md), the full evaluator, weights, credentials or unrelated files. If the model provider is remote, anything visible in tool calls or replies can leave the computer.
