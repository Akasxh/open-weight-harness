# Live dashboard

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md)

The viewer reads the operations that an instrumented host has emitted. It cannot see a model’s private reasoning, other applications, or changes that an operator never reports. Use one display directory per audience. Never point it at a home directory, model cache, private ledger or evaluation workspace. The local port has no authentication.

## Run the viewer

In a fresh directory, start the viewer.

```sh
umask 077
mkdir display
owh watch --root display --port 0
```

Open the `127.0.0.1` address printed on stderr. Run both examples from a second terminal in the same directory.

```sh
owh demo circuit --root display &
left=$!
owh demo merge --root display &
right=$!
wait "$left"
wait "$right"
owh verify --root display
owh report --root display review.html
```

The examples are scripted. To track a local model, pass `--root display` to [a vocabulary experiment](swap-lab.md), [an output patch](memory.md), or [an instrumented host](agents.md). Each producer needs its own run ID, output and private evidence. The viewer never starts a model.

## Run selection

* **Live runs** lists running, failed and completed jobs, including the last recorded operation and cumulative costs by unit. A hidden or unknown cost stays unknown. Concurrent wall times overlap and shared model loads can be charged to a single stream.
* **Auto follow** tracks the active job with the latest event. **Pin** stays with one run while others advance. The normal run picker also pins. Selecting a previous step pauses playback. Use **Follow run** to return to its live edge or unpin to follow all jobs.
* Select an ID in the outcomes table to follow it across edits in the selected run. A selected case and a pinned run are separate controls. Missing comparisons cannot establish preservation. A failed attempt stays in the record.
* **Link to step** gives a bookmark within the current display. The HTML report is a portable replay without live polling. Check the event stream against separately held terminal receipts before relying on it.

## Read the charts

**Paired outcomes** follows the same case IDs from before to after. A solid black band shows fixes, stripes show losses, gray shows retained or missed cases, and dots mark invalid comparisons. The width tracks the case count. Very small counts get a visible hairline. Use the printed counts for exact comparisons.

The group table always summarizes the full step. Select a group name to change the chart and the case list. Select a count to isolate one outcome in that group. The search box filters the IDs in the list only. Select an invalid band to inspect its exact transition. If either grade is unknown, the pair stays in the denominator. It cannot count as a confirmed loss or fix.

**Maps** use absolute magnitude for shading within each map. A striped bottom edge marks negative values. Narrow cells may show just the sign. Use **Expand** for rounded numbers and focus a cell for the recorded value. Arrow keys move between cells. **Peak** selects the first maximum by absolute value in row order.

On small screens, **Show titles** expands the numbered activity strip. **Run details** shows the run ID, task and start time. **Earlier results** apply only to their linked steps. Missing steps and gaps in a metric series are not zeros.

Stop the viewer with **Ctrl-C**. It does not stop a producer. The event files remain available. Only share a report after checking every stream for private information.
