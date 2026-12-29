# Open Weight Harness

Open Weight Harness (OWH) is a local Python toolkit for **weight-space programming**. AI agents and developers can inspect model weights, test reversible edits and compare predictions by case ID.

Use the Python API, the `owh` CLI or the optional [Model Context Protocol (MCP) server](studio/docs/mcp.md).

[Install](#install) · [Command index](studio/README.md#command-index) · [Connect an agent](studio/docs/editor-brief.md) · [Python API](#try-a-reversible-patch) · [Score desk](https://github.com/Akasxh/open-weight-harness/releases/download/v1.1.1/open-weight-harness-desk-1.1.1.zip) · [Offline replays](https://github.com/Akasxh/open-weight-harness/releases/download/v1.1.1/open-weight-harness-replays-1.1.1.zip)

[![Score desk comparing the original and edited class margins on three synthetic cases.](docs/assets/desk.png)](studio/DESK.md)

## Install

Use Python 3.12 and [uv](https://docs.astral.sh/uv/) in a fresh directory.

```sh
uv venv --python 3.12 .venv
. .venv/bin/activate
uv pip install https://github.com/Akasxh/open-weight-harness/releases/download/v1.1.1/open_weight_harness-1.1.1-py3-none-any.whl
owh --version
owh guide
```

The core uses NumPy and safetensors. To install from [source](https://github.com/Akasxh/open-weight-harness/tree/v1.1.1), run `uv pip install .` in the checkout. [Release checksums](https://github.com/Akasxh/open-weight-harness/releases/download/v1.1.1/SHA256SUMS)

## Agent tools

| Task | Tools | Result |
| --- | --- | --- |
| Inspect safetensors | [`inventory` and `slice`](studio/docs/slices.md), [`stats`](studio/docs/tensors.md) | Read a tensor window from one shard without running the model. Compute statistics and singular values on selected arrays. |
| Model editing | [`edit`, `apply`, `diff`, `revert`](studio/docs/tensors.md), [`EditorSession`](studio/docs/agents.md) | Try a patch against its original weights and roll it back. The classifier host can limit trials, turns and changed cells. |
| Mechanistic interpretability | [Activation patching](studio/docs/torch-sites.md), [`heads`](studio/docs/heads.md), [`analyze`](studio/docs/analysis.md) | Test temporary activation changes on CPU with PyTorch, measure attention head effects or check whether two edits interfere. |
| Verify behavior | [`scores`](studio/docs/scores.md), [`tokens`](studio/docs/tokens.md), [`host-check`](studio/docs/host.md), [`watch`](studio/docs/parallel.md) | Identify gains, losses and ties by case ID. Replay a saved classifier edit against its original input. |
| Machine unlearning checks | [`scope`](studio/docs/scope.md), [`removal`](studio/docs/removal.md), [`pipeline`](studio/docs/pipeline.md), [`text`](studio/docs/text-lab.md) | Check removal IDs and compare a classifier with a fresh fit on retained data. Compare cached and refitted scalers after row removal. This cannot certify erasure from a pretrained model. |

Run `owh guide "remove CSV"` to search by task. Agents can read `owh guide --json` for starting commands and limits, or `owh tasks` for installed interfaces.

[Test all five workflows](CONTRIBUTING.md#test-five-workflows) · [Agent reference (llms.txt)](llms.txt) · [Unlearning guide](studio/README.md#check-unlearning)

## Try it without Python

Unzip either download and open **Start.html** in a browser with JavaScript enabled. Both run offline.

- [Score desk](https://github.com/Akasxh/open-weight-harness/releases/download/v1.1.1/open-weight-harness-desk-1.1.1.zip) · Use **Compare edits** with labels and up to 16 edits. Use **Inspect scores** with two score files and an optional label. [CSV format](studio/DESK.md#compare-your-own-edits)
- [Offline replays](https://github.com/Akasxh/open-weight-harness/releases/download/v1.1.1/open-weight-harness-replays-1.1.1.zip) · Review recorded classifier edits, patch merging, quantization, activation patching and row removal. The samples are scripted and use synthetic data.

<details>
<summary>Score comparison</summary>

[![Three edits plotted by target gain and protected losses. The combined edit reaches the required gain but loses a protected hit.](docs/assets/compare.png)](studio/DESK.md#compare-your-own-edits)

</details>

## Verify a classifier edit

```sh
umask 077
owh example first-edit --watch
```

Open the printed local address and select **Trial 1 failed checks**. Protected accuracy stays at 2/3. The edit fixes `row-003` and breaks `row-002`. Select the striped band to inspect the loss.

[![Trial 1 fixes the target but loses a protected hit. Selecting a band shows the affected rows.](docs/assets/replay.png)](studio/docs/watch-example.md)

The [scripted callback](studio/docs/watch-example.md) changes the proposed weight from 2 to 1.25. The second trial fixes the target and keeps both original protected hits. This run uses four rows and no language model calls.

After `Decision saved`, press Ctrl-C. Keep `host_id` and `host_head` from the final JSON separately. Run the check from the same directory.

```sh
owh host-check first-edit/task.json --out first-edit/operator --root first-edit/display
```

Require `status` = `verified`, `decision` = `saved` and `replay_rows` = `16`. Compare `id` and `head` with the original receipt. A replay can also verify a rejected edit.

## Inspect a weight change

Open **Quantization** in the [replays](https://github.com/Akasxh/open-weight-harness/releases/download/v1.1.1/open-weight-harness-replays-1.1.1.zip), then select **Maps** and **Expand**. Darker cells indicate larger changes. A striped edge marks a negative change. Select **Peak** to jump to the largest absolute change. Use the arrow keys to read adjacent cells.

[![Four-bit quantization changes two weights by the same amount in opposite directions.](docs/assets/weight-map.png)](studio/docs/parallel.md#read-the-charts)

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

`patch.save("edit.npz")` writes the patch. `w.apply(patch)` keeps the change in memory and `w.revert(patch)` undoes it. The NumPy editor accepts selected arrays up to 64 MiB in total. Use [tensor windows](studio/docs/slices.md) for large files or the [PyTorch adapter](studio/docs/torch-edit.md) for supported models.

## Optional dependencies

From a source checkout, install an extra with `uv pip install '.[mcp]'`. With a downloaded wheel, use `uv pip install './open_weight_harness-1.1.1-py3-none-any.whl[mcp]'`.

| Extra | Support |
| --- | --- |
| `mcp` | Local stdio profiles for read-only review, constrained editing or removal scope |
| `sdk` | [Pythia-70m CPU adapter](docs/pythia.md) with a 128-token limit |
| `torch` | Eager CPU activation traces, interventions and parameter edits |
| `transformers` | Local GPT-NeoX and Qwen2 workflows. See [model support](studio/docs/checkpoints.md). |
| `all` | Core plus all four optional dependency groups |

Supply your own weights, external clients and native llama.cpp binaries. The [editor protocol](studio/docs/editor.md) takes zero-based `[feature, class, value]`. [MCP](studio/docs/mcp.md) takes `[class, feature, value]`.

## Verification limits

- A passing check covers the supplied model, cases and scoring rule. Keep held-out cases separate. The examples are scripted. They do not establish an advantage for an LLM.
- The read-only viewer listens on loopback without authentication. Use a dedicated display folder. Reports include all runs in that folder. Keep operator files private and control external provider access and costs.

### Upgrading from Weightloom

Install Open Weight Harness in a fresh environment. The packages share files. The earlier commands and imports still work. Use the original release when a check reconstructs a report or recorded events. Earlier releases include [v1.1.0](https://github.com/Akasxh/open-weight-harness/releases/tag/v1.1.0), [v1.0.1](https://github.com/Akasxh/open-weight-harness/releases/tag/v1.0.1) or [v1.0.0](https://github.com/Akasxh/open-weight-harness/releases/tag/v1.0.0).

[Release notes](CHANGELOG.md) · [Testing](CONTRIBUTING.md) · [MIT license](LICENSE) · [Data and dependencies](NOTICE.md)
