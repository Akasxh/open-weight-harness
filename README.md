# Open Weight Harness

**Open Weight Harness** gives AI agents a local workspace for weight-space programming. Inspect a model, try a reversible change, and watch which answers improve or break before keeping the weights.

[Download the score desk](https://github.com/Akasxh/open-weight-harness/releases/download/v1.1.0/open-weight-harness-desk-1.1.0.zip) · [Try the replays](https://github.com/Akasxh/open-weight-harness/releases/download/v1.1.0/open-weight-harness-replays-1.1.0.zip) · [Install](#install) · [Task guide](studio/README.md) · [Connect an agent](studio/docs/editor-brief.md) · [Python API](#try-a-reversible-patch)

[![Open Weight Harness score desk. The combined edit fixes two targets but drops the protected answer from a two-point lead to a tie.](docs/assets/desk.png)](studio/DESK.md)

## Try it without Python

Unzip either download and open **Start.html** in a browser. Both work offline. Enable JavaScript for the interactive reports.

| Download | Try this first |
| --- | --- |
| [Score desk](https://github.com/Akasxh/open-weight-harness/releases/download/v1.1.0/open-weight-harness-desk-1.1.0.zip) | Switch between **Left**, **Right** and **Both**. Then choose **Compare edits** and lower the example’s minimum gain from 2 to 1. Two edits now qualify. You can also [load your own CSVs](studio/DESK.md). |
| [Interactive replays](https://github.com/Akasxh/open-weight-harness/releases/download/v1.1.0/open-weight-harness-replays-1.1.0.zip) | Choose **Replay trial 1**. Click the striped band to find the lost answer, then select `row-002` to follow it. Or jump to an example of merging, quantization, activation patching or unlearning. |

<details>
<summary>Why does the combined edit fail?</summary>

The combined edit gains two target hits, but the protected answer ties for first. A strict hit needs a unique lead. In this example only the two individual edits preserve the protected hit. Select the numbered point to switch between them.

[![The qualification plot shows one combined edit with a protected loss and two separate edits at a gain of one.](docs/assets/compare.png)](studio/DESK.md#compare-your-own-edits)

</details>

## Install

Use Python 3.12 on macOS or Linux. The core needs NumPy and safetensors. These examples use [uv](https://docs.astral.sh/uv/) and a fresh directory.

```sh
uv venv --python 3.12 .venv
. .venv/bin/activate
uv pip install https://github.com/Akasxh/open-weight-harness/releases/download/v1.1.0/open_weight_harness-1.1.0-py3-none-any.whl
owh --version
owh guide
```

If you have the [source](https://github.com/Akasxh/open-weight-harness/tree/v1.1.0), run `uv pip install .` in the checkout instead. The [release](https://github.com/Akasxh/open-weight-harness/releases/tag/v1.1.0) includes checksums. To use only the offline examples after installation, leave all optional dependencies out.

### Upgrading from Weightloom

Open Weight Harness is the new name for Weightloom. Use a **fresh environment** for `open-weight-harness`. The two distributions share files and cannot be safely installed together. Existing `weightloom` commands and imports remain available in this release. Use `owh` for new scripts, or run `python -m open_weight_harness`.

For byte-exact checks of earlier reports, use the release that produced them. The new viewer changes HTML bytes. Keep [v1.0.1](https://github.com/Akasxh/open-weight-harness/releases/tag/v1.0.1) for reports created with that release. The original [v1.0.0 wheel](https://github.com/Akasxh/open-weight-harness/releases/download/v1.0.0/weightloom-1.0.0-py3-none-any.whl) and [checksums](https://github.com/Akasxh/open-weight-harness/releases/download/v1.0.0/SHA256SUMS) are preserved.

## Watch an edit, then verify it

```sh
umask 077
owh example first-edit --watch
```

Open the printed loopback address. In **Follow the editing decisions**, select **Trial 1 misses the gate**. The protected score stays at **2/3**. The striped band shows what the total hides. The edit loses `row-002` and fixes `row-003`. Click the **Lost** count in the protected row to isolate the regression.

[![Open Weight Harness replay showing the failed first proposal, with two fixes and one lost protected answer](docs/assets/replay.png)](studio/docs/watch-example.md)

The host restores the original weights. A scripted callback uses the lost row’s margin to revise the edit from 2 to 1.25. Select **Trial 2 qualifies** to see the target fixed and both original protected hits preserved.

Wait for `Decision saved`, then press Ctrl-C to close the viewer. Keep `host_id` and `host_head` from the final JSON separately. For a fully offline run omit `--watch` and open `first-edit/report.html`. Use a fresh output directory for every run.

```sh
owh host-check first-edit/task.json --out first-edit/operator --root first-edit/display
```

Expect `status` to be `verified`, `decision` to be `saved` and `replay_rows` to be 16. Compare `id` and `head` with your original `host_id` and `host_head`. A valid replay can also describe a rejected proposal. This tutorial uses four synthetic rows and zero language-model calls. It demonstrates the interface and its checks. It cannot establish an improvement in agent performance.

## Inspect a weight change

Choose **Quantization** in the [offline replays](https://github.com/Akasxh/open-weight-harness/releases/download/v1.1.0/open-weight-harness-replays-1.1.0.zip). In **Four bits**, select **Maps** and **Expand**. Darker cells show larger changes. A striped edge marks a negative value. **Peak** jumps to the first cell with the largest absolute change. Press ↓ to see an equally large change in the opposite direction.

[![Signed weight changes after four-bit quantization. Two cells in column 1 move by equal amounts in opposite directions. The readout gives the selected value.](docs/assets/weight-map.png)](studio/docs/parallel.md#read-the-charts)

To generate the four example runs locally, use a fresh display folder. The report includes every run in that folder.

```sh
owh demo all --root demo-runs --html examples.html
```

## Choose a workflow

| Goal | Start here |
| --- | --- |
| Connect a coding agent | [Editor protocol](studio/docs/editor.md) · [Python sessions](studio/docs/agents.md) · [MCP profiles](studio/docs/mcp.md) |
| Follow concurrent edits and costs | [Live dashboard](studio/docs/parallel.md) · [Review past decisions](studio/docs/analysis.md) |
| Repair a small classifier | [Bounded editing host](studio/docs/host.md) · [Deterministic sparse solver](studio/docs/solver.md) |
| Inspect or edit open weights | [Safetensors windows](studio/docs/slices.md) · [Patches, SVD, merging and pruning](studio/docs/tensors.md) |
| Investigate mechanisms | [Activation patching](studio/docs/torch-sites.md) · [Head ablation](studio/docs/heads.md) · [Circuit example](studio/docs/circuit.md) |
| Test language model changes | [Token swaps](studio/docs/swap-lab.md) · [Rank-one forecasts](studio/docs/forecast.md) · [Final-layer edits](studio/docs/compile.md) |
| Check for regressions | [Class scores](studio/docs/scores.md) · [Top tokens and ties](studio/docs/tokens.md) · [Two local models](studio/docs/dual.md) |
| Audit machine unlearning | [Request scope](studio/docs/scope.md) · [Classifier refits](studio/docs/removal.md) · [Preprocessing](studio/docs/pipeline.md) · [Text classifiers](studio/docs/text-lab.md) |
| Withdraw an added behavior | [Supervised output patch](studio/docs/memory.md) · [Selective rollback](studio/docs/tags.md) |

Run `owh guide "remove CSV"` to filter by intent, `owh guide --json` for a client, or `owh tasks` for the command manifest. See the [complete catalog](studio/README.md) for examples and limitations.

## Try a reversible patch

```python
import numpy as np
from open_weight_harness import Weights, rank1

w = Weights({"head": np.eye(2, dtype=np.float32)})
change = rank1(w["head"], [1, 0], [0, 1], scale=1.25)
patch = w.propose({"head": change})

with w.branch(patch):
    print(w["head"])                 # Evaluate your candidate here.
    assert w.digest == patch.result

assert w.digest == patch.parent       # Also restored after an exception.
```

A patch binds to the complete selected state. Use `patch.save("edit.npz")` to store it, `w.apply(patch)` to keep it in memory and `w.revert(patch)` to undo it. The NumPy editor handles small selections up to 64 MiB in total. Use [windows](studio/docs/slices.md) for large files or the [PyTorch adapter](studio/docs/torch-edit.md) for supported loaded models.

## Bring a model or an agent

Install only the extras you need, for example `uv pip install '.[mcp]'` from a source checkout. To use a downloaded wheel, replace the dot with the wheel path, as in `uv pip install './open_weight_harness-1.1.0-py3-none-any.whl[mcp]'`.

| Extra | What it enables |
| --- | --- |
| `mcp` | Local stdio profiles for read-only review, constrained editing or removal scope |
| `sdk` | [Pythia-70m CPU adapter](docs/pythia.md) with a 128-token limit |
| `torch` | Eager CPU activation traces, interventions and parameter edits |
| `transformers` | Local GPT-NeoX and Qwen2 workflows. See [model support](studio/docs/checkpoints.md). |
| `all` | Core plus all four optional dependency groups |

The actor proposes a change. The operator controls the input, budget and output paths. The host decides whether to save. The Python and JSON editors use `[feature, class, value]`. The MCP edit interface uses `[class, feature, value]`. Both are zero-based. Model files, external clients and native llama.cpp binaries are supplied separately.

## What the checks cover

- A verified run applies to the cases, model and rules you supplied. Keep independent test cases separate. Checkpoint fingerprints need a trusted original for comparison.
- The unlearning tools can check a specified refit, a removal list or an added patch. They cannot certify that a pretrained model has forgotten a fact.
- Run trusted code and weights locally. The read-only viewer listens on loopback without authentication. Give it a dedicated display folder. Keep operator files, inputs, prompts, reports and exports private. An agent with full filesystem access can read what its user can read.
- Model inference and remote providers are optional. The operator is responsible for external token limits, costs and access controls.

[Release notes](CHANGELOG.md) · [Contribute and reproduce the checks](CONTRIBUTING.md) · [MIT license](LICENSE) · [Data and dependencies](NOTICE.md)
