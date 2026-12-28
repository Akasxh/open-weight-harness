# Weightloom task guide

See which answers changed after a weight edit, trace a regression to an individual case, and check that the original weights can be restored.

[Setup](../README.md) · [Offline desk](DESK.md) · [Compare predictions](#compare-predictions) · [Unlearning](#check-unlearning) · [Agents](#connect-an-agent) · [Weights](#edit-weights) · [Local models](#work-with-local-models) · [Live view](#watch-and-verify)

## Start with one example

```sh
weightloom desk my-desk
```

Open **`my-desk/Start.html`** in a browser. All three [desk pages](DESK.md) work offline.

- **Have labels?** Use `Compare-edits.html` to find an edit that improves target accuracy without losing a previously correct protected answer.
- **Only have scores?** Use `Inspect-scores.html` to find cases that could have lost a correct answer. Supply an independent label to check one.

You can also watch a [Python callback](docs/watch-example.md) revise an edit in real time.

```sh
weightloom example first-edit --watch
```

Select **Trial 1 misses the gate**. One protected answer improves while another breaks. The script uses that loss to choose a smaller change. The host rolls back before the second try. After the decision, press **Ctrl-C** to close the viewer. Keep `first-edit/report.html` for offline review.

Both examples run on the Python 3.12 core. Choose a fresh output name each time. Search the catalog with `weightloom guide` or `weightloom guide "remove CSV"`.

## Compare predictions

```sh
weightloom scores sample cases
weightloom scores cases/labels.csv cases/before.csv cases/after.csv --out review
```

Open **`review/report.html`** and filter for losses. A tie can remove a strict win even when the chosen label stays the same.

| What you have | Start here |
|---|---|
| [Class scores in CSV](docs/scores.md) | Match IDs and class names across files. Add `--fail-on-loss` to flag any lost strict win. |
| [Next-token logits](docs/tokens.md) | `weightloom tokens sample answers` creates inputs for checking a candidate against the full vocabulary. |
| [Predictions or paired interventions](docs/analysis.md) | Use `weightloom analyze --help` to choose a comparison. Check for effects that appear only when two edits combine. |
| [A fixed readout and a proposed direction](docs/readout.md) | `weightloom analyze readout` reads JSON on stdin and finds the scales satisfying all required cases. |

## Check unlearning

Start with the records you have permission to remove. If a preprocessing step learned from those rows, include it in the refit.

| Task | First command |
|---|---|
| [Confirm which IDs the operator authorized](docs/scope.md) | `weightloom scope sample greenhouse.json` |
| [Refit a fixed-feature classifier](docs/removal.md) with [your own arrays](docs/deletion.md) | `weightloom-unlearn tour deletion` |
| [Check a learned scaler as well as the classifier](docs/pipeline.md) | `weightloom pipeline sample fruit.csv` |
| [Remove messages from a text classifier](docs/text-lab.md) | `weightloom text tour messages` |
| [Inspect pixel weights and changed digits](docs/digits.md) | `weightloom digits source` |
| [Compare six withdrawal strategies](docs/withdrawal.md) | `weightloom withdrawal sample museum.json` |
| [Evaluate forgetting and retention](docs/unlearning.md) | `weightloom demo unlearn --root evaluation --html evaluation.html` |
| [Withdraw examples from a decoder output patch](docs/memory.md) | `weightloom memory sample routes.json` |

`weightloom removal` offers the same workflow as `weightloom-unlearn`. Compare exported weights with a fresh fit on retained examples, then check protected answers individually. Source files remain intact. A matching refit cannot establish privacy or erasure from a pretrained model.

## Connect an agent

| Task | First step |
|---|---|
| [Watch a fixed two-edit walkthrough](docs/host.md) | `weightloom tour walk --watch` |
| [Connect a Python agent](docs/agents.md) or [brief a coding agent](docs/editor-brief.md) | `weightloom host-sample task.json` |
| [Try a one- or two-cell solver](docs/solver.md) | `weightloom solve task.json solved` |
| [Use a local editor or JSON client](docs/editor.md) | `weightloom editor --help` · [Prompt and reply grammar](docs/operator-prompt.md) |
| [Connect through MCP](docs/mcp.md) | `weightloom mcp --help` lists the review, edit and scope profiles. |
| [Limit repeated choices](docs/choices.md) | Give the client a menu with a fixed budget and feedback from earlier choices. |

**Check the coordinates.** MCP edits use `[class, feature, value]`. The host and editor use `[feature, class, value]`. Both take zero-based indices and absolute values.

## Edit weights

Try a [reversible patch](docs/tensors.md) on a small array. The final `diff` should report `"identical": true`. Test predictions separately.

```sh
weightloom sample original.npz
weightloom stats original.npz readout.weight --spectrum 3
weightloom edit original.npz readout.weight --prune 0.25 --patch prune.npz
weightloom apply original.npz prune.npz child.npz
weightloom diff original.npz child.npz
weightloom revert child.npz prune.npz restored.npz
weightloom diff original.npz restored.npz
```

- [Inspect a large checkpoint](docs/slices.md) with `weightloom inventory FILE`, then read a small tensor window.
- [Locate a fault](docs/circuit.md) with `weightloom demo circuit --root signals --html signals.html`.
- [Combine changes or simulate compression](docs/tensors.md) with `weightloom demo merge` or `weightloom demo compress`. Measure file size and runtime separately.
- With `torch`, [trace activations](docs/torch-sites.md) or [edit a parameter](docs/torch-edit.md) in a loaded CPU model.

## Work with local models

Check the local inventory with `weightloom models --verify` or `weightloom checkpoints --verify`. To [verify a specific checkpoint](docs/checkpoints.md), replace `NAME` and `SNAPSHOT` with its name and directory in `weightloom checkpoints NAME --location SNAPSHOT --path`.

| Task | First command |
|---|---|
| [Compare shared and output-only token swaps](docs/swap-lab.md) | `weightloom swap-lab --help` |
| [Identify sensitive attention heads](docs/heads.md) | `weightloom heads sample pairs.json` |
| [Compare predicted and observed side effects](docs/forecast.md) | `weightloom forecast sample edits.json` |
| [Test a final-layer edit on new wording](docs/compile.md) | `weightloom compile sample prompts` |
| [Restore selected service tags](docs/tags.md) | `weightloom tags sample starfall.json` |
| [Check one request on two checkpoints](docs/dual.md) | `weightloom dual run --help` |

Decoder runs use `transformers` and trusted local weights. For Python examples, see [vocabulary edits](docs/vocabulary.md), [matched inputs](docs/twins.md), [attention ablation](docs/head-edit.md), [output patches](docs/residual-model.md) and [final-head scoring](docs/final-head.md). The [setup guide](../README.md) covers the `sdk`, `torch`, `transformers`, `mcp` and `all` extras.

## Watch and verify

Point the [live dashboard](docs/parallel.md) at one dedicated display folder. After the callback example, start the viewer with the first command. Press **Ctrl-C** to stop it before checking and exporting the run.

```sh
weightloom watch --root first-edit/display --port 0
weightloom verify --root first-edit/display
weightloom report --root first-edit/display review.html
```

Pin a run to follow it while others advance. For a simpler viewer, use `weightloom view --root first-edit/display --port 0`. Keep the original receipt separately and check the recorded decision, including any veto or failure. The viewer listens on loopback without authentication. Anyone with the exported HTML can read its embedded data.
