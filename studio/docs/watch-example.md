# Classifier edit and replay

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md)

Unzip the [offline replays](https://github.com/Akasxh/open-weight-harness/releases/download/v1.2.0/open-weight-harness-replays-1.2.0.zip) and choose **Replay trial 1** in `Start.html`. To verify a saved patch yourself, run the example in a fresh directory.

```sh
owh example first-edit --watch
```

Open the local address printed by the command. The read-only viewer serves `first-edit/display/` on loopback without authentication. Omit `--watch` to open `first-edit/report.html` offline.

The host breaks ties by lowest class index. The score desk’s strict rule instead treats a tie as a miss.

The script makes three Python calls and tests two edits to a 2 × 2 classifier. All four labels are public. There are no model-provider calls. In watch mode, the reported time includes a two-second pause per call.

## Trial results

1. In **Classifier edits**, select **Trial 1 failed checks**. The target improves. Protected accuracy stays at 2/3 because `row-002` becomes incorrect and `row-003` becomes correct. Click the striped band or the protected **Lost** count, then select `row-002` for its history.
2. In **Edit a classifier head**, select **Try sparse replacements**. The first proposal sets feature 0, class 1 to 2. The host restores the original weights after scoring. The host trace labels this result **Trial misses the gate**. **Discard the pending trial** records the rollback.
3. **Trial 2 passed checks** uses 1.25. The target needs a weight above 1 and the protected case ties at 1.5. The callback chooses the midpoint. The host verifies the saved patch and its inverse.

Press Ctrl-C after the terminal prints the decision. Both streams stay on disk.

## Verify the result

```sh
owh host-check first-edit/task.json --out first-edit/operator --root first-edit/display
```

Keep the original `host_id` and `host_head` separately. Check the returned `id` and `head` against both and require `status: verified` and `decision: saved`. A valid replay can also describe a hold or an abstention. A saved result covers only these four rows. The initial host scores 16 rows including reload. Each independent check scores another 16. Keep the whole run folder private, including the input, raw ledger, summary and operator files.

## Supply a callback

A callback receives one JSON observation string and returns one JSON action string. Reuse the first task with a new output directory.

```python
from wsp_studio.editor import run
from wsp_studio.watch_example import choose

def callback(observation: str) -> str:
    return choose(observation)

result = run("first-edit/task.json", "another-edit", callback,
             source="scripted", watch=True)
print(result["decision"], result["failure"])
```

Replace the function body with your own trusted policy. For an external actor set `source="external"`, enforce its deadline and account for usage separately. Only pass the observation to the actor. The operator owns paths and permissions. The [editor protocol](editor.md) allows at most three calls and two distinct trials. A repeated proposal ends the run as failed with no automatic retry. A vetoed save, a deliberate abstention and a failed run are separate outcomes.

The [tour](host.md) uses fixed replacements. Neither script measures language model performance.

From the release root, run `.venv/bin/python -B -m unittest discover -s studio/tests -p test_watch_example.py -v` to check that changing the limiting row changes the proposed value and a duplicate leaves no export.
