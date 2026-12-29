# Connect an editor and watch its work

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md)

For a controlled task with a choice, baselines and a replayable verdict, start with [Study](studies.md). Connect a [Python actor](studies.md#connect-a-python-actor), [stdio client](studies.md#connect-a-line-oriented-client) or [MCP client](study-mcp.md).

The classifier host scores edits directly. External tools can log their own grades as **Self-reported**.

| Source | What you provide | What Open Weight Harness establishes |
|---|---|---|
| [Classifier host](host.md) | Public task, fixed budget and a client that chooses actions | The host scores and replays edits on every row and decides whether to save. |
| [PyTorch](torch-edit.md) or [interventions](torch-sites.md) | Trusted Python driver with an existing in-memory model | The adapter measures the specified operation. You design the grader and comparison. |
| `ObservedSession` | Open Weight Harness’s `sdk` extra and a pinned Pythia-70m snapshot | SDK trace, adjacent swap, cache accounting and restoration. |
| `agent` JSON logging | External experiment with its own execution and scoring | The client describes its activity. The UI labels those events **Self-reported**. |

## Watch a scripted callback

Use a new directory for each session. If your environment is in `.venv`, you can replace `owh` with `.venv/bin/python -B -m wsp_studio.entry`.

```sh
owh example first-edit --watch
```

Open the **host** and **callback** streams in the same read-only viewer. The scripted Python callback uses a loss on the first attempt to calculate the second edit. Let verification finish, press Ctrl-C to close the viewer and open `first-edit/report.html`. See [the Python callback guide](watch-example.md) to connect another editor and independently check the result.

## Instrument your own process

The next example shows the lower-level calls. It checks the recorded session and removes the temporary folder on exit. To watch a custom driver live, start `owh view --root display --port 0` in a separate terminal and **use that same display path in the driver**. Keep the task and operator files in separate private paths. Open the printed loopback address and stop the server with Ctrl-C. The display has no authentication.

Use one host process for each editing session. Keep the actor outside the host's trust boundary. The driver controls paths, budgets, permissions and records. Give the actor structured observations and accept bounded JSON requests. No provider keys or network clients ship here.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from wsp_studio.agent import EditorSession
from wsp_studio.host import check, sample

with TemporaryDirectory() as folder:
    task = Path(folder) / "public.json"
    records = Path(folder) / "operator"
    display = Path(folder) / "display"
    sample(task)
    with EditorSession(task, root=display, out=records, tries=2, turns=10,
                       cells=1, scripted=True) as client:
        # Replace this explicit scripted policy with a separately metered actor.
        # Set scripted=False for that integration.
        assert client.send("inspect", what="weights")["ok"]
        assert client.send("inspect", what="rows")["total"] == 4
        first = client.send("try", edits=[[0, 1, 2]])
        assert first["ok"] and not first["eligible"]
        assert client.send("rollback")["current"] == client.state["base"]
        second = client.send("try", edits=[[0, 1, 1.25]])
        assert second["ok"] and second["eligible"]
        assert client.send("retain")["current"] == second["candidate"]
        final = client.send("finish")
        assert final["ok"] and final["done"]
    result = check(task, records, display)
    assert result["decision"] == "saved" and result["head"] == final["head"]
```

The [wire protocol](host.md) exposes the same actions in any language. A model can choose its own cells and values. Validate its typed response, track its token and execution cost independently and never evaluate returned code inside the host. Source files and native Python access are trusted. The display is local and has no authentication.

## Measure an SDK session

Use the `sdk` extra with an existing `wsp.Session` and your own [local checkpoint](checkpoints.md). The operation consumes three logical examples. The selected column must have a legal neighbor in the same group.

```python
from wsp_studio import Run
from wsp_studio.bridge import ObservedSession

def observe(session, column, public_prompt, display):
    with Run(display, task="column", title="Try one local swap", actor="SDK operator",
             model="Pythia-70m", kind="Instrumented",
             goal="Measure a reversible swap and account for actual forward calls.") as run:
        observer = ObservedSession(session, run, detail=False)
        observer.trace(column, public_prompt)
        result = observer.compare(column, public_prompt)
        with observer.branch(column):
            pass
    return result, run.id, run.head
```

A comparison tracks the original winning token's logit. A changed winner needs a separate grade. Repeated observations can hit the SDK cache and still consume logical work. Only enable `detail=True` if activation summaries, token IDs and weight deltas may appear in the viewer. Keep ledgers and prompts elsewhere. The installed SDK supports 1–128 input tokens on its NumPy CPU backend. This integration does not load custom transformer checkpoints.

## Attach an existing tool by JSON

These requests do not score edits. Run in a new directory with `owh` on PATH. Replace the synthetic metrics with your own public measurements.

```python
import json, subprocess
from tempfile import TemporaryDirectory

with TemporaryDirectory() as display:
    def send(**obj):
        result = subprocess.run(["owh", "agent", "--root", display],
                                input=json.dumps(obj), text=True, capture_output=True, check=True)
        return json.loads(result.stdout)
    first = send(op="open", task="patch", title="Try a replacement", actor="Example",
                 model="Fixture", goal="Expose changes by case")
    event = dict(action="verify", title="Check a target and a control",
                 pairs=[dict(id="r1", group="target", before=False, after=True),
                        dict(id="r2", group="protected", before=True, after=False)],
                 expected={"r1":"target", "r2":"protected"}, cost={"rows":2})
    step = send(op="emit", id=first["id"], head=first["head"], event=event)
    end = send(op="finish", id=step["id"], head=step["head"])
    print(end)
```

Send exactly one JSON object per invocation. The current `id` and `head` prevent concurrent stale writes. Keep the final receipt separately. Use `fail` for an interrupted attempt. `read` takes an `id`. `tally` needs `pairs` and the exact `expected` assignment map. Every event needs `action` and `title`. Optional fields include `note`, `metrics`, `cost`, `tags`, `plots` and `changes`. Use Open Weight Harness's Python helpers for typed plots and changes. Credentials, customer inputs, sealed labels and raw replies do not belong in any event.

The command and `wsp_studio.agent.report_request` restrict event writes to self-reported runs. The lower-level `bridge.dispatch`, direct `Run` methods, Python and the filesystem are trusted operator interfaces. Do not expose them as untrusted tools. The JSONL chain detects changes against a known receipt. It cannot authenticate an actor, enforce external inference costs or establish that self-reported observations are true. A finished stream can legitimately describe a rejected edit.
