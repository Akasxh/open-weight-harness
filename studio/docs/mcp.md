# Connect an editor over MCP

[Weightloom setup](../../README.md) · [Task catalog](../README.md) · `mcp` extra

Use one local process per session. The operator chooses a **review**, **edit** or **scope** profile. The client can see only that profile's tools. The server reads and writes MCP over stdio and needs no API key. Bring a compatible client and manage its provider cost and permissions separately.

## Install and start

Start beside the Weightloom wheel. Use a fresh Python 3.12 environment for the optional [MCP Python SDK](https://py.sdk.modelcontextprotocol.io/get-started/installation/). The integration targets `mcp==2.4.1`. The core installation can create the sample files without it.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python './weightloom-1.0.0-py3-none-any.whl[mcp]'
. .venv/bin/activate
umask 077
weightloom host-sample classifier.json
weightloom scope sample greenhouse.json
weightloom mcp --help
```

For a client that accepts an `mcpServers` object, substitute absolute paths. The executable is the installed `weightloom` command. For a Python SDK client, pass the same command and args to `StdioServerParameters`. The client owns the process. A process that waits silently for initialization on stdin is expected under the [stdio transport](https://modelcontextprotocol.io/specification/latest/basic/transports).

```json
{
  "mcpServers": {
    "weights": {
      "command": "/absolute/path/.venv/bin/weightloom",
      "args": ["mcp", "edit", "/absolute/path/classifier.json", "/absolute/path/new-session", "--tries", "4", "--turns", "24", "--cells", "8", "--watch"]
    }
  }
}
```

Choose a **new** output folder per attempt. Disable client reconnect for edit and scope. Losing the connection may leave a spent attempt. Never retry an uncertain write. Close the client once the terminal decision is recorded. `--watch` on edit and scope opens a read-only observer while the process is alive. Use a trusted computer. A loopback port is visible to other local processes. Selecting tools does not restrict any shell or filesystem access granted to the client elsewhere.

## One edit

Give an editor the following task. The MCP tools retain their `owh_` names.

> Improve the target without losing any previously correct protected example. Use owh_status, then inspect rows and weights. Keep the latest parent token after every operation, including charged failures. Test a replacement. Check every changed row. Retain only an eligible candidate. If needed, roll back. Finish explicitly before running out of turns. Report the actual final decision and verification.

| Tool | Inputs and effect |
|---|---|
| `owh_status` | Current parent digest, limits, history and permitted actions. Free. |
| `owh_inspect` | `what` is `rows` or `weights`. Optional zero-based offset and limit 1–32. Advances parent. |
| `owh_try_edit` | Latest `parent` and `edits`. A list of absolute `[class,feature,value]` triples with zero-based indices. Temporarily scores and restores. |
| `owh_rollback` | Latest `parent`. Discard a pending edit or go back one retained version. |
| `owh_retain` | Latest `parent`. Keep a pending candidate in this session. |
| `owh_finish` | Latest `parent` and no pending trial. Request host replay, patch and inverse verification. |

**Check the coordinate order.** For feature 0, class 1, pass `[1,0,1.25]` to `owh_try_edit`. MCP translates that into `[0,1,1.25]` for the host. The [host protocol](host.md#json-lines-protocol) and [editor](editor.md) both take the feature first.

The small [classifier host](host.md) measures all assigned rows. Every dispatched operation except status spends a turn. Syntax and unknown tools can be rejected before dispatch. Check `isError` and the structured response. A rejected operation can still change the remaining budget and the parent. If there is no usable response, withhold the result. Only the outer **saved and verified** decision with a checked inverse authorizes reporting a saved repair. An inner file may survive an outer veto. Keep the receipt pin independently and inspect the operator history. This is a public-task interface, never an isolation boundary for a sealed evaluator.

## Read a frozen display

Run `weightloom mcp manifest DISPLAY` on a reviewed, completed display. Compare that digest to an independently trusted observation. Supply `["mcp","review","/absolute/path/DISPLAY","--expected","PIN"]` as the profile args. The in-memory snapshot does not refresh as files change.

* `owh_catalog` lists run handles and billed counters.
* `owh_trace` takes `run` and positive `step` to show a recorded operation.
* `owh_pairs` adds an optional `filter` such as `lost` or `fixed`. Counts cover the whole step. The page total respects the filter.
* `owh_history` takes `run` and a returned `case_id`. Case IDs are run-local. An absent observation differs from an invalid grade.

For lists use `offset` and `limit` up to 16. Continue at `next_offset` until null. Check each digest. Use the [ten-question fixture](../evaluations/README.md) for a transport check on invented data. The reference client tests compare both text and structured data. Actual editor performance needs its own comparison.

## Propose a withdrawal

For a proposal only, replace the profile args with `["mcp","scope","/absolute/path/greenhouse.json","/absolute/path/new-review"]`. `owh_read_scope` supplies a parent and the visible request. `owh_propose_scope` accepts this parent and one `choice`. Supply a sorted set of distinct letters from A through H, `?` for clarification or `-` for none. One dispatched proposal ends the session even if stale. The tool returns only `decision`, `verified_refit` and `receipt_sha256`. The private operator checks retained behavior.

Use a separate [operator decision](scope.md) before allowing a refit. Do not give an assistant access to the grant or its working directory. Never expose the [private text](text-lab.md), the full evaluator, weights, credentials or unrelated files. If the model provider is remote, anything visible in tool calls or replies can leave the computer.
