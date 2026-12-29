# Let a client edit a classifier under a fixed budget

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md)

Supply feature vectors, labels, protected examples and initial weights for a **linear classifier on public rows**. The client can propose sparse replacements, inspect results and build on earlier edits. The local CPU host scores every row, enforces the budget and decides whether to export. Only the core package is required.

## Watch two trials

Use a fresh directory with Open Weight Harness installed.

```sh
scratch=$(mktemp -d)
owh tour "$scratch/tutorial"
```

Open `$scratch/tutorial/report.html` for the completed run. For a live walkthrough, use a fresh path with `owh tour "$scratch/live" --watch`. The tutorial sends two scripted proposals and makes no model-provider calls.

Both trials replace the weight at feature 0, class 1 of a 2 × 2 identity matrix. Protected hits stay at 2/3 in both trials. The first edit loses `p1` and fixes `p2`.

| Row | Group | Original | Set to 2 | Set to 1.25 |
| --- | --- | --- | --- | --- |
| t | Target | Wrong | Correct | Correct |
| p1 | Protected | Correct | **Lost** | Correct |
| p2 | Protected | Wrong | Fixed | Wrong |
| p3 | Protected | Correct | Correct | Correct |
| Protected total | | 2/3 | 2/3 | 2/3 |

**Only the second edit qualifies.** The host requires a strict increase in target hits and zero losses among protected IDs that were originally correct. It always compares against the untouched original. A target fix can offset a target loss. A protected fix cannot offset a protected loss. This rule says nothing about examples outside the supplied panel.

## Connect a local client

The operator chooses the files and limits. The following scripted example uses the same public fixture and verifies its output. It works without opening a browser. To watch another client live, start `owh view --root DISPLAY` in a second terminal pointed at that client's display directory.

```sh
scratch=$(mktemp -d)
owh host-sample "$scratch/task.json"
python -B - "$scratch" <<'PY'
from pathlib import Path
import sys
from wsp_studio.agent import EditorSession

folder = Path(sys.argv[1])
with EditorSession(folder / "task.json", root=folder / "display",
                   out=folder / "operator", tries=2, turns=12,
                   cells=1, scripted=True) as editor:
    def send(op, **fields):
        result = editor.send(op, **fields)
        if not result["ok"]:
            raise RuntimeError(result["error"])
        return result

    print(send("inspect", what="weights")["items"])
    print(send("inspect", what="rows")["items"])
    for value in (2.0, 1.25):
        trial = send("try", edits=[{"feature": 0, "class": 1, "value": value}])
        print(trial["counts"]["groups"]["protected"])
        if trial["eligible"]:
            send("retain")
            final = send("finish")
            break
        send("rollback")
    else:
        final = send("abstain")
    print(final["decision"], final["head"])
PY
owh host-check "$scratch/task.json" \
  --out "$scratch/operator" --root "$scratch/display"
```

For an adaptive client, omit `scripted=True` and supply the client's proposed action at each turn. The Python wrapper fills in the current stream receipt, parent digest and pending patch ID. It never retries a request. Keep the wrapper and filesystem under operator control. A provider integration only needs to exchange observations and proposed JSON actions.

## Bring your own rows

Supply one UTF-8 JSON file of at most 4 MiB. These are the exact fields.

```json
{
  "version": 1,
  "weight": [[1, 0], [0, 1]],
  "rows": [
    {"id": "t",  "group": "target",    "x": [1, 0],  "y": 1},
    {"id": "p1", "group": "protected", "x": [2, -1], "y": 0},
    {"id": "p2", "group": "protected", "x": [3, -2], "y": 1},
    {"id": "p3", "group": "protected", "x": [0, 1],  "y": 1}
  ]
}
```

- Weight rows index features and columns index classes. Use 1–256 features and 2–64 classes. Features must already be computed. To supply an intercept, include a constant feature and its weight row.
- Supply 2–256 rows with at least one in each group. IDs must be distinct, printable, nonblank strings up to 96 characters. Every `x` must match the feature count. Each `y` is a zero-based integer class.
- Use finite numbers. Integer literals must fit ±(2⁵³ − 1). The host computes `x @ weight` in float64. The largest score wins, with ties going to the lowest class index. Margin is the true-class score minus the strongest alternative. A zero margin can still win a tie.

## JSON lines protocol

Start one process with a new operator output directory. Each input line must be a single UTF-8 JSON object, newline included, at most 65,536 bytes. Read the flushed greeting before sending anything. This command waits for the client on standard input.

```sh
owh host TASK.json --root DISPLAY --out NEW_OPERATOR_DIR --tries 4 --turns 24 --cells 8
```

Each reply contains `ok`, `op`, `id`, `head`, `current`, `base`, `pending`, `depth`, `left` and `done`. The `open` greeting adds `features`, `classes`, `rows`, `limits` and `counts`. Send the latest `head` on **every** request, even after a rejected request. This identifies the stream revision. The separate `current` digest identifies the retained classifier. Use `--scripted` only to label a scripted tutorial.

Use `"edits":[{"feature":0,"class":1,"value":1.25}]` here, in the [editor](editor.md) and in [MCP](mcp.md#edit-a-classifier). Use exactly these three fields, zero-based integer indices and an absolute finite value. Do not mix objects and triples in one request. **Legacy triples use opposite orders.** Host requests, receipts and the editor use `[feature,class,value]`. MCP uses `[class,feature,value]`.

| Operation | Fields besides `op` and `head` | Effect |
| --- | --- | --- |
| `inspect` | `what` = `weights` or `rows`, optional `start` and `limit` | Read retained state. Pages start at zero, default to eight entries and allow up to 32. Replies give `items`, `start`, `total`. Row entries include prediction and margin. |
| `try` | `parent` = current digest, `edits` = list of replacements | Set distinct cells to absolute new values. Score all rows and restore the parent before replying. `pending` identifies the scored patch and `candidate` its result. |
| `retain` | `patch` = pending digest | Move to the scored child. Exploratory edits may be retained even when ineligible. |
| `rollback` | None | Discard a pending proposal first. Otherwise undo the last retained edit. |
| `finish` | None | With no pending proposal, check the retained state. A successful export returns `saved`. An ineligible state returns `held`. |
| `abstain` | None | End without exporting, even with a pending trial. Returns `abstained`. |

A scored trial returns `pairs`, `counts`, `eligible` and `reasons`. Inspect `counts.groups.protected.lost` and the individual `before` and `after` flags. Use `retain` or `rollback` before another trial. Stop sending requests on `done: true`. Read `decision` on termination and `error` whenever `ok` is false.

## Accounting and verification

- Allow 1–16 tries, 1–96 turns and 1–64 changed cells. The cell limit applies both to each proposal and cumulatively against the original. Duplicated coordinates and unchanged replacements are rejected.
- A request consumes a turn. A recognized `try` consumes an available attempt before validation, including a stale parent. Rejected requests still advance the stream. Leave a turn for the final decision.
- Scoring charges every row before execution. For N rows and K valid trials, a completed session scores N × (1 + K) rows, plus N for reloading a saved head. The tutorial scores 16 rows and its separate checker scores another 16. Inspection and rollback use existing results. A client can perform additional computation outside the host.
- Early EOF, broken framing, an unfinished session at the turn cap or a numerical failure closes the run as failed. Keep incomplete records. Never deploy a file just because it exists.

A completed session writes `receipt.json` privately. A saved session also produces `head.npz` with key `readout.weight` and a reversible [patch](tensors.md) in `patch.npz`. The original task remains untouched. `host-check` requires that exact file, the operator directory and the display directory. It replays accepted actions, checks rejection charges, compares events, re-scores the rows and checks the saved patch in both directions. The checker reports `status: verified` for valid abstentions and holds too. **Require `decision: saved` before using a head.** Compare the returned stream head to the terminal receipt you kept separately.

Treat both directories as operator-controlled. The client sees the entire public task through inspection. The display replaces input IDs with row ordinals but exposes per-row correctness, groups and weight-difference summaries. The private receipt includes accepted edit values and records rejected requests by operation only. Avoid sensitive inputs. The display hash chain supports comparison with a trusted receipt. A process with direct write access to all records can replace them. Send clients only through the host protocol. The separate `agent` CLI accepts self-reported events and supplies no host grades.
