# Give a coding agent one local editing task

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md)

Start by watching a **scripted rollback**. Four public examples are enough to show why an edit can improve accuracy and still deserve a veto. You need a [Open Weight Harness environment](../../README.md) on macOS or Linux. The tiny classifier is included. There are no downloads, API keys or agent calls.

## Watch before sending a request

Run this from the folder containing your `.venv` installation. If you activated a different environment, replace `.venv/bin/python` with `python`. The script uses the same CLI as `owh host-sample` and `owh view --root … --port 0`. It creates a private temporary folder, prints its path and starts the read-only viewer **before** opening a host. Open the printed loopback address, then press Enter in the terminal. Leave the display open for review.

```sh
.venv/bin/python -B -c '
import json, subprocess as sp, sys, tempfile
from pathlib import Path

work = Path(tempfile.mkdtemp(prefix="editor-brief-"))
print("Keep this folder", work, flush=True)
cli = [sys.executable, "-B", "-m", "wsp_studio"]
task, display, private = (work / s for s in ("task.json", "display", "operator"))
paths = [task, "--root", display, "--out", private]
sp.run([*cli, "host-sample", task], check=True)
viewer = sp.Popen([*cli, "view", "--root", display, "--port", "0"],
                  stderr=sp.PIPE, text=True)
try:
    url = viewer.stderr.readline()
    if not url.startswith("http://127.0.0.1:"):
        raise RuntimeError(url)
    print(url.split()[0], flush=True)
    input("Open the viewer, then press Enter to start. ")
    limits = ["--scripted", "--tries", "1", "--turns", "5", "--cells", "1"]
    with sp.Popen([*cli, "host", *paths, *limits], stdin=sp.PIPE,
                  stdout=sp.PIPE, encoding="utf-8") as host:
        def read():
            reply = json.loads(host.stdout.readline())
            if not reply["ok"]:
                raise RuntimeError(reply)
            return reply

        def send(state, op, **fields):
            if state["done"]:
                raise RuntimeError("session closed")
            request = dict(op=op, head=state["head"], **fields)
            print(json.dumps(request, allow_nan=False), file=host.stdin, flush=True)
            return read()

        state = read()
        if state["op"] != "open":
            raise RuntimeError(state)
        state = send(state, "inspect", what="weights")
        print("Weights", state["items"])
        state = send(state, "inspect", what="rows")
        print("Assignments", state["items"])
        trial = send(state, "try", parent=state["current"], edits=[[0, 1, 2]])
        print("Trial", trial["pairs"], trial["reasons"])
        state = send(trial, "rollback")
        final = send(state, "abstain")
    if host.returncode or not final["done"] or final["decision"] != "abstained":
        raise RuntimeError(final)
    print("Terminal receipt", final["id"], final["head"], flush=True)
    result = sp.check_output([*cli, "host-check", *paths], text=True)
    check = json.loads(result)
    if check["status"] != "verified" or any(
            check[k] != final[k] for k in ("id", "head", "current", "decision")):
        raise RuntimeError(check)
    print(check["status"], check["decision"], check["cost"], "replay", check["replay_rows"])
    input("Review the trial. Press Enter to close the viewer. ")
finally:
    viewer.terminate()
    viewer.wait()
    viewer.stderr.close()
'
```

Select **Trial misses the gate** and filter **Paired outcomes** by **Lost**. Protected `p1` (`row-002` on screen) broke as `p2` improved. Protected hits stayed at 2/3. The script discards the proposal and abstains. Expect **verified abstained**, no export and an intact baseline. A valid receipt can also describe a held edit. Only `saved` plus matching replay evidence identifies a checked export.

- **Count assignments once per score.** The same four IDs appear at several steps. Keep the same IDs across steps and never count those appearances as fresh examples. Five requests cost five turns and one try. The original and trial cost eight row evaluations. The separate checker spends another eight. Retaining or rolling back reuses scores. Reloading a saved export costs another full pass in each process.
- **Keep the evidence.** Save the terminal ID and stream head separately under operator control. Keep `task.json` byte-for-byte, `operator/receipt.json` and `display/`. For a saved decision also keep `operator/head.npz` and `operator/patch.npz`. The separate `host-check` process replays the host rules and checks the files. A writer who controls all records could replace them. The viewer has no authentication. Point it only at a dedicated display folder.

## Hand off a fresh public exercise

Use your own [public classifier JSON](host.md#bring-your-own-rows). Freeze unique IDs, target and protected groups, labels and initial weights. Every row is visible to the editor. Have a trusted operator start a fresh [EditorSession](agents.md) with `tries=2, turns=8, cells=1, scripted=False`. Keep the task and output paths under operator control. Give the agent only the greeting and subsequent replies. Keep shell, filesystem, network, provider credentials and grader access outside its permissions. Paste this brief into a constrained session.

> Improve target hits without losing any originally correct protected ID. You have two trials, eight requests and one changed cell relative to the original. Return one JSON object per turn, with no code or explanation. Start with `{"op":"inspect","what":"rows"}`. Inspect `weights` the same way. Check `total` and page with `start` and `limit` if needed. A `try` takes `edits` as a list of [feature index, class index, absolute value] triples. Choose your own proposal. Read individual losses and remaining budget. Resolve a pending proposal with `retain` or `rollback`. Leave a turn for `finish` with no proposal pending, or `abstain`. Stop on `done`. I supply the revision, parent and pending patch IDs.

The operator validates the fields and adds the latest `head` to every request, `parent=current` on `try` and `patch=pending` on `retain`. Send a single UTF-8 JSON line per request (65,536 bytes including newline at most) and wait for one reply. Check `ok`, `left` and `done` before continuing. Even rejected turns advance the revision. A recognized `try` spends an available attempt before validation. Keep invalids and failures, with no silent retry. Read the [full protocol](host.md#json-lines-protocol) for pagination and limits.

## Adapt the exercise

When comparing two editing approaches, use fresh tasks and the same budgets. Decide which cases you will score and what the editor can see before you start.

Count outside computations, calls, tokens, failed attempts, abstentions and replay separately. A replay checks one session. It cannot establish an advantage for an editor.

For your own trusted model, use [tensor tools](tensors.md), [module traces](torch-sites.md) or [weight edits](torch-edit.md) in an operator-owned driver with your own grader. Keep an untouched original and check each protected ID after restoration. Use [agent logging](agents.md#attach-an-existing-tool-by-json) only for public summaries. Open Weight Harness labels those events self-reported.
