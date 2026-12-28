# Follow several runs from one screen

[Weightloom setup](../../README.md) · [Task catalog](../README.md)

The viewer reads the operations that an instrumented host has emitted. It cannot see a model’s private reasoning, other applications, or changes that an operator never reports. Use one display directory per audience. Never point it at a home directory, model cache, private ledger or evaluation workspace. The local port has no authentication.

## Two producers and a viewer

Install Weightloom. In the first terminal, inside a new directory, start the viewer.

```sh
umask 077
mkdir display
weightloom watch --root display --port 0
```

Open the address printed on stderr. It binds to `127.0.0.1` on a random port. In a second terminal in that same directory, run

```sh
weightloom demo circuit --root display &
left=$!
weightloom demo merge --root display &
right=$!
wait "$left"
wait "$right"
weightloom verify --root display
weightloom report --root display review.html
```

These are fast scripted examples. For a longer walkthrough use `weightloom tour walk --watch` in a fresh folder. For actual model work pass the same dedicated `--root display` to [a vocabulary experiment](swap-lab.md), [an output patch](memory.md), or [an instrumented host](agents.md). Each producer needs its own run ID, output and private evidence. The viewer never starts a model.

## What to look for

* **Live runs** lists running, failed and completed jobs, including the last recorded operation and cumulative costs by unit. A hidden or unknown cost stays unknown. Concurrent wall times overlap and shared model loads can be charged to a single stream.
* **Auto follow** tracks the active job with the latest event. **Pin** stays with one run while others advance. The normal run picker also pins. Selecting a previous step pauses playback. Use **Follow run** to return to its live edge or unpin to follow all jobs.
* Select an ID in the outcomes table to follow it across edits in the selected run. A selected case and a pinned run are separate controls. Missing comparisons cannot establish preservation. A failed attempt stays in the record.
* **Link to step** gives a bookmark within the current display. The HTML report is a portable replay without live polling. Check the event stream against separately held terminal receipts before relying on it.

Stop the viewer with **Ctrl-C**. It does not stop a producer. The event files remain available. Only share a report after checking every stream for private information.
