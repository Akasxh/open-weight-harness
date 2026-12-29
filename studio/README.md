# Open Weight Harness task guide

[Setup](../README.md) · [Offline desk](DESK.md) · [Compare predictions](#compare-predictions) · [Unlearning](#check-unlearning) · [Agents](#connect-an-agent) · [Weights](#edit-weights) · [Local models](#work-with-local-models) · [Live view](#watch-and-verify)

## Start a study

[Run a controlled study](docs/studies.md) with `owh study run repair first-run --watch`. Use `owh study sample NAME` to supply your own inputs and `owh study check` to verify the result. The [methods guide](docs/methods.md) links each template to the primary research and reference code.

[Classifier repair](docs/study-repair.md) · [Activation patching](docs/study-patch.md) · [Matched head ablation](docs/matched-heads.md) · [Removal audit](docs/study-unlearn.md) · [Pythia-70m](docs/study-pythia.md)

## Command index

Use `owh guide "remove CSV"` to search by task. `owh guide --json` lists first commands and limits. `owh tasks` reports installed interfaces. For arguments, run `owh COMMAND --help`.

| Purpose | `owh` commands |
|---|---|
| Run, verify or compare agent decisions | `study` |
| Discover tasks and local checkpoints | `guide`, `tasks`, `models`, `checkpoints` |
| Inspect and edit weights | `inventory`, `slice`, `stats`, `sample`, `edit`, `apply`, `diff`, `revert` |
| Run an agent or a bounded solver | `editor`, `agent`, `host-sample`, `host`, `solve`, `host-check`, `mcp` |
| Compare predictions and interventions | `analyze`, `scores`, `tokens`, `desk` |
| Test decoder changes | `heads`, `swap-lab`, `forecast`, `compile`, `tags`, `dual` |
| Check unlearning and rollback | `scope`, `deletion-sample`, `unlearn`, `removal`, `text`, `pipeline`, `digits`, `withdrawal`, `memory` |
| Review runs and receipts | `watch`, `view`, `report`, `verify` |
| Run scripted examples | `example`, `tour`, `demo` |

[Score utilities](DESK.md) run as `owh-from-scores`, `owh-panel` and `owh-check-one`. `owh-unlearn` is an alias for `owh removal`. [`owh-pythia`](../docs/pythia.md) uses the optional SDK.

### Python and MCP

The `open_weight_harness` package exports `Study`, `Weights`, `Patch`, `rank1`, `stats`, `spectrum`, `EditorSession`, `Run`, `inspect_run` and `tally`. See [patch examples](docs/tensors.md) and [agent sessions](docs/agents.md).

The [MCP server](docs/mcp.md) exposes one profile per session.

| Profile | Tools |
|---|---|
| [Run a study](docs/study-mcp.md) | `owh_study_status`, `owh_study_start`, `owh_study_act` |
| Review a recorded run | `owh_catalog`, `owh_trace`, `owh_pairs`, `owh_history` |
| Edit a linear classifier | `owh_status`, `owh_inspect`, `owh_try_edit`, `owh_rollback`, `owh_retain`, `owh_finish` |
| Propose a removal | `owh_read_scope`, `owh_propose_scope` |

### Browser tools

Unzip the [score desk](https://github.com/Akasxh/open-weight-harness/releases/download/v1.2.0/open-weight-harness-desk-1.2.0.zip) or [recorded examples](https://github.com/Akasxh/open-weight-harness/releases/download/v1.2.0/open-weight-harness-replays-1.2.0.zip) and open `Start.html`. Both run offline. With an installed CLI, `owh desk my-desk` creates the [CSV tools](DESK.md) in a fresh directory.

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
| [Run two fixed trials](docs/host.md) | `owh tour walk --watch` |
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

Run the [scripted callback](docs/watch-example.md) in a fresh directory. The [live dashboard](docs/parallel.md) reads the resulting display files. Press Ctrl-C to close the viewer before checking and exporting the run.

```sh
owh example first-edit
owh watch --root first-edit/display --port 0
owh verify --root first-edit/display
owh report --root first-edit/display review.html
```

Pin a run to follow it while others advance. For a simpler viewer, use `owh view --root first-edit/display --port 0`. Keep the original receipt separately and check the recorded decision, including any veto or failure. The viewer listens on loopback without authentication. Anyone with the exported HTML can read its embedded data.
