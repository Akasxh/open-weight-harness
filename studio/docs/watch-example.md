# Watch a Python callback revise an edit

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md)

To explore a recorded run, download the [offline replays](https://github.com/Akasxh/open-weight-harness/releases/download/v1.1.0/open-weight-harness-replays-1.1.0.zip), unzip them and open **Start.html**. Choose **Replay trial 1**. The download contains the public scripted examples and their viewer. For a new run with independent host verification, start in a writable directory with Open Weight Harness installed and choose a fresh output name.

```sh
owh example first-edit --watch
```

The command opens a read-only loopback viewer and prints its address. It serves only `first-edit/display/`. No second terminal is needed. The viewer has no authentication. Omit `--watch` to run offline and open `first-edit/report.html` afterward.

This scripted callback edits a real 2 × 2 classifier using four public rows. Every label is visible to it. It makes three Python calls, two scored proposals and **zero model-provider calls**. Watch mode adds two seconds per call to slow the demonstration. The displayed callback time includes those pauses.

## Follow a failed proposal

1. In **Follow the editing decisions**, select **Trial 1 misses the gate**. The target is fixed. Protected accuracy stays at two out of three, yet `row-002` is lost while `row-003` is fixed. Click the striped band or the protected **Lost** count. Select `row-002` to trace it across trials.
2. In **Edit a classifier head**, inspect **Try sparse replacements**. The first change sets feature 0, class 1 to 2. The host restores the parent immediately after scoring. **Discard the pending trial** then records the explicit rollback before a second try.
3. The callback reads which row was lost. The target needs a value above 1, and the lost row reaches a tie at 1.5. The callback picks their midpoint, **1.25**, against the original head. The second trial gains the target without losing a protected answer. Save requires an explicit callback request, host approval, replay and reversal checks.

In the live dashboard, select **Pin** to follow one stream. Once the terminal prints the decision, press **Ctrl-C** to close the foreground viewer. The report and both streams remain on disk.

## Verify the result

```sh
owh host-check first-edit/task.json --out first-edit/operator --root first-edit/display
```

Keep the original command’s `host_head` separately. Check that the returned `head` matches it and require both `status: verified` and `decision: saved`. A valid replay can also describe a hold or an abstention. A saved result covers only these four rows. The initial host scores 16 rows including reload. Each independent check scores another 16. Keep the whole run folder private, including the input, raw ledger, summary and operator files.

## Try your own callback

The example policy `wsp_studio.watch_example.choose` is a function from one JSON observation string to one JSON action string. This complete Python example reuses the first task with a **new** output directory.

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

The simpler [tour](host.md) uses two fixed replacements. Here the callback recomputes the second proposal from a protected margin. The fixture provides no evidence of generalization or a language model’s editing skill.

From the release root, run `.venv/bin/python -B -m unittest discover -s studio/tests -p test_watch_example.py -v` to check that changing the limiting row changes the proposed value and a duplicate leaves no export.
