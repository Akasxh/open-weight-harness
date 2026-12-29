# Open Weight Harness task guide

See which answers changed after a weight edit, trace a regression to an individual case, and check that the original weights can be restored.

[Setup](../README.md) · [Offline desk](DESK.md) · [Compare predictions](#compare-predictions) · [Unlearning](#check-unlearning) · [Agents](#connect-an-agent) · [Weights](#edit-weights) · [Local models](#work-with-local-models) · [Live view](#watch-and-verify)

## Start with one example

```sh
owh desk my-desk
```

Open **`my-desk/Start.html`** in a browser. All three [desk pages](DESK.md) work offline.

- **Have labels?** Use `Compare-edits.html` to find an edit that improves target accuracy without losing a previously correct protected answer.
- **Only have scores?** Use `Inspect-scores.html` to find cases that could have lost a correct answer. Supply an independent label to check one.

To try the visualizer without installing Python, unzip the [offline replays](https://github.com/Akasxh/open-weight-harness/releases/download/v1.1.0/open-weight-harness-replays-1.1.0.zip) and open **Start.html**. Choose **Replay trial 1** and select the protected loss. Follow `row-002` to see its outcome across trials. The [chart guide](docs/parallel.md#read-the-charts) explains signs, counts and missing observations.

You can also watch a [Python callback](docs/watch-example.md) revise an edit in real time.

```sh
owh example first-edit --watch
```

Select **Trial 1 misses the gate**. One protected answer improves while another breaks. The script uses that loss to choose a smaller change. The host rolls back before the second try. After the decision, press **Ctrl-C** to close the viewer. Keep `first-edit/report.html` for offline review.

Both examples run on the Python 3.12 core. Choose a fresh output name each time. Search the catalog with `owh guide` or `owh guide "remove CSV"`.

## Compare predictions

```sh
owh scores sample cases
owh scores cases/labels.csv cases/before.csv cases/after.csv --out review
```

Open **`review/report.html`** and filter for losses. A tie can remove a strict win even when the chosen label stays the same.

| What you have | Start here |
|---|---|
| [Class scores in CSV](docs/scores.md) | Match IDs and class names across files. Add `--fail-on-loss` to flag any lost strict win. |
| [Next-token logits](docs/tokens.md) | `owh tokens sample answers` creates inputs for checking a candidate against the full vocabulary. |
| [Predictions or paired interventions](docs/analysis.md) | Use `owh analyze --help` to choose a comparison. Check for effects that appear only when two edits combine. |
| [A fixed readout and a proposed direction](docs/readout.md) | `owh analyze readout` reads JSON on stdin and finds the scales satisfying all required cases. |

## Check unlearning

Start with the records you have permission to remove. If a preprocessing step learned from those rows, include it in the refit.

| Task | First command |
|---|---|
| [Confirm which IDs the operator authorized](docs/scope.md) | `owh scope sample greenhouse.json` |
| [Refit a fixed-feature classifier](docs/removal.md) with [your own arrays](docs/deletion.md) | `owh-unlearn tour deletion` |
| [Check a learned scaler as well as the classifier](docs/pipeline.md) | `owh pipeline sample fruit.csv` |
| [Remove messages from a text classifier](docs/text-lab.md) | `owh text tour messages` |
| [Inspect pixel weights and changed digits](docs/digits.md) | `owh digits source` |
| [Compare six withdrawal strategies](docs/withdrawal.md) | `owh withdrawal sample museum.json` |
| [Evaluate forgetting and retention](docs/unlearning.md) | `owh demo unlearn --root evaluation --html evaluation.html` |
| [Withdraw examples from a decoder output patch](docs/memory.md) | `owh memory sample routes.json` |

`owh removal` offers the same workflow as `owh-unlearn`. Compare exported weights with a fresh fit on retained examples, then check protected answers individually. Source files remain intact. A matching refit cannot establish privacy or erasure from a pretrained model.

## Connect an agent

| Task | First step |
|---|---|
| [Watch a fixed two-edit walkthrough](docs/host.md) | `owh tour walk --watch` |
| [Connect a Python agent](docs/agents.md) or [brief a coding agent](docs/editor-brief.md) | `owh host-sample task.json` |
| [Try a one- or two-cell solver](docs/solver.md) | `owh solve task.json solved` |
| [Use a local editor or JSON client](docs/editor.md) | `owh editor --help` · [Prompt and reply grammar](docs/operator-prompt.md) |
| [Connect through MCP](docs/mcp.md) | `owh mcp --help` lists the review, edit and scope profiles. |
| [Limit repeated choices](docs/choices.md) | Give the client a menu with a fixed budget and feedback from earlier choices. |

**Check the coordinates.** MCP edits use `[class, feature, value]`. The host and editor use `[feature, class, value]`. Both take zero-based indices and absolute values.

## Edit weights

Try a [reversible patch](docs/tensors.md) on a small array. The final `diff` should report `"identical": true`. Test predictions separately.

```sh
owh sample original.npz
owh stats original.npz readout.weight --spectrum 3
owh edit original.npz readout.weight --prune 0.25 --patch prune.npz
owh apply original.npz prune.npz child.npz
owh diff original.npz child.npz
owh revert child.npz prune.npz restored.npz
owh diff original.npz restored.npz
```

- [Inspect a large checkpoint](docs/slices.md) with `owh inventory FILE`, then read a small tensor window.
- [Locate a fault](docs/circuit.md) with `owh demo circuit --root signals --html signals.html`.
- [Combine changes or simulate compression](docs/tensors.md) with `owh demo merge` or `owh demo compress`. Measure file size and runtime separately.
- With `torch`, [trace activations](docs/torch-sites.md) or [edit a parameter](docs/torch-edit.md) in a loaded CPU model.

## Work with local models

Check the local inventory with `owh models --verify` or `owh checkpoints --verify`. To [verify a specific checkpoint](docs/checkpoints.md), replace `NAME` and `SNAPSHOT` with its name and directory in `owh checkpoints NAME --location SNAPSHOT --path`.

| Task | First command |
|---|---|
| [Compare shared and output-only token swaps](docs/swap-lab.md) | `owh swap-lab --help` |
| [Identify sensitive attention heads](docs/heads.md) | `owh heads sample pairs.json` |
| [Compare predicted and observed side effects](docs/forecast.md) | `owh forecast sample edits.json` |
| [Test a final-layer edit on new wording](docs/compile.md) | `owh compile sample prompts` |
| [Restore selected service tags](docs/tags.md) | `owh tags sample starfall.json` |
| [Check one request on two checkpoints](docs/dual.md) | `owh dual run --help` |

Decoder runs use `transformers` and trusted local weights. For Python examples, see [vocabulary edits](docs/vocabulary.md), [matched inputs](docs/twins.md), [attention ablation](docs/head-edit.md), [output patches](docs/residual-model.md) and [final-head scoring](docs/final-head.md). The [setup guide](../README.md) covers the `sdk`, `torch`, `transformers`, `mcp` and `all` extras.

## Watch and verify

Point the [live dashboard](docs/parallel.md) at one dedicated display folder. After the callback example, start the viewer with the first command. Press **Ctrl-C** to stop it before checking and exporting the run.

```sh
owh watch --root first-edit/display --port 0
owh verify --root first-edit/display
owh report --root first-edit/display review.html
```

Pin a run to follow it while others advance. For a simpler viewer, use `owh view --root first-edit/display --port 0`. Keep the original receipt separately and check the recorded decision, including any veto or failure. The viewer listens on loopback without authentication. Anyone with the exported HTML can read its embedded data.
