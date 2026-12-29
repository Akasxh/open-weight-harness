# Open Weight Harness

Open Weight Harness (OWH) runs **weight-space programming** experiments for AI agents and people. Give it a checkpoint or a small classifier, a task and cases that must keep working. The harness records each decision, tests the proposed change and replays the result from the original weights.

A classifier edit can leave protected accuracy at **2/3** while breaking a previously correct answer. [Follow that edit](#verify-a-classifier-edit) by case ID, or [try a repair](#install) and compare it with a cheaper one-shot proposal.

[Study guide](studio/docs/studies.md) · [Connect an agent](#connect-an-agent) · [Research methods](studio/docs/methods.md) · [All commands](studio/README.md#command-index) · [Offline downloads](#try-it-without-python)

[![Repair report with the selected edit, direct proposal and solver in the activity log.](docs/assets/study.png)](studio/docs/study-repair.md)

## Install

Use Python 3.12 and [uv](https://docs.astral.sh/uv/) in a fresh directory.

```sh
uv venv --python 3.12 .venv
. .venv/bin/activate
uv pip install https://github.com/Akasxh/open-weight-harness/releases/download/v1.2.0/open_weight_harness-1.2.0-py3-none-any.whl
umask 077
owh study run repair first-run --watch > first-run.json
owh study check first-run --receipt first-run.json
```

The first run uses a scripted editor and five synthetic cases. Open `first-run/report.html` to see the original scores, both attempts and the final check. The selected edit fixes the target and a variant. A one-shot proposal passes the same tests without trial feedback.

`verified: true` means the result replayed. Read `verdict` to see whether the edit passed. Keep `first-run.json` separately for future checks. Omit `--watch` on a headless machine.

The core uses NumPy and safetensors. For a [source install](https://github.com/Akasxh/open-weight-harness/tree/v1.2.0), run `uv pip install .` from the checkout. [Release checksums](https://github.com/Akasxh/open-weight-harness/releases/download/v1.2.0/SHA256SUMS)

## Study templates

Run `owh study list`. Use `owh study sample NAME > task.json` to edit a template, then `owh study run task.json NEW_DIRECTORY`. Each study specifies which evidence the agent can see and what it must decide before evaluation.

| Task | Decision | Check |
| --- | --- | --- |
| [Weight repair](studio/docs/study-repair.md) | Try up to two cell replacements and commit one or abstain. | Check variants, nearby inputs and unrelated controls against the original. Compare with direct and search baselines. |
| [Activation patching](studio/docs/study-patch.md) | Choose a feature group from paired clean and corrupt examples. | Test restoration, damage and unrelated groups of the same width on different pairs. [PyTorch example](studio/docs/activation-pairs.md) |
| [Attention heads](studio/docs/matched-heads.md) | Predict how ablation changes sensitivity to a source token. | Replace a source or control at fixed length and position. Check the prediction and restore the head. |
| [Machine unlearning audit](studio/docs/study-unlearn.md) | Choose which preprocessing statistics to reuse after removing rows. | Compare a ridge classifier with a fresh fit on retained data. Check the scaler, scores and utility probes. |
| [Pythia-70m edit](studio/docs/study-pythia.md) | Choose one output row after scoring the request and calibration prompts. | Reload the checkpoint, check a new phrasing and four controls, then restore the original. Requires local weights. |

In the [Pythia example](studio/docs/study-pythia.md#worked-result), the new row made “blue” win for one prompt. The model still predicted “to” for the same request phrased differently. The harness withheld the edit.

## Connect an agent

Use a [Python callback](studio/docs/studies.md#connect-a-python-actor), a [JSON client](studio/docs/studies.md#connect-a-line-oriented-client) or an [MCP client](studio/docs/study-mcp.md). The operator fixes the task, work limits and actor label. [Review the data each client receives](studio/docs/study-mcp.md#connect-a-client) before connecting a provider. The client receives an observation and returns one action at a time. You can watch the decisions in your browser and check the result independently.

```sh
owh study plan repair agent-run --actor local-editor --transport mcp
```

Install the [MCP extra](#optional-dependencies) and give your client the command `owh mcp study agent-run --expected-plan PLAN_SHA --watch`. Replace `PLAN_SHA` with the printed `plan_sha256`. Use absolute paths when the client runs in another directory. Keep the plan and evaluation files outside the agent's filesystem access for blind work.

[Compare feedback formats](studio/docs/feedback-comparison.md) · [Agent reference](llms.txt) · [Contribute a case](CONTRIBUTING.md#useful-contributions)

## Work with your own model

- [Inspect safetensors](studio/docs/slices.md) and [measure weight changes](studio/docs/tensors.md) without loading a full model.
- [Branch and roll back edits](#try-a-reversible-patch) or [test an activation intervention in PyTorch](studio/docs/torch-sites.md).
- [Compare class scores](studio/docs/scores.md) or [check token winners and ties](studio/docs/tokens.md) from your own evaluator. Use `owh scores --provenance` to bind all three CSV inputs.
- [Audit text classifier removal](studio/docs/text-lab.md) and check for probe overlap after feature extraction. [Other removal workflows](studio/README.md#check-unlearning)

Use `owh guide "remove CSV"` to search by task. Agents can use `owh guide --json` and `owh tasks`.

## Try it without Python

Unzip either download and open **Start.html** in a browser with JavaScript enabled. Both run offline.

- [Score desk](https://github.com/Akasxh/open-weight-harness/releases/download/v1.2.0/open-weight-harness-desk-1.2.0.zip) · Use **Compare edits** with labels and up to 16 edits. Use **Inspect scores** with two score files and an optional label. [CSV format](studio/DESK.md#compare-your-own-edits)
- [Offline replays](https://github.com/Akasxh/open-weight-harness/releases/download/v1.2.0/open-weight-harness-replays-1.2.0.zip) · Review recorded classifier edits, patch merging, quantization, activation patching and row removal. The samples are scripted and use synthetic data.

<details>
<summary>Compare class scores</summary>

[![Individual margins in the offline score desk.](docs/assets/desk.png)](studio/DESK.md)

[![Three edits plotted by target gain and protected losses. The combined edit reaches the required gain but loses a protected hit.](docs/assets/compare.png)](studio/DESK.md#compare-your-own-edits)

</details>

## Verify a classifier edit

```sh
umask 077
owh example first-edit --watch
```

Open the printed local address and select **Trial 1 failed checks**. Protected accuracy stays at 2/3. The edit fixes `row-003` and breaks `row-002`. Select the striped band to inspect the loss.

[![Trial 1 fixes the target but loses a protected hit. Selecting a band shows the affected rows.](docs/assets/replay.png)](studio/docs/watch-example.md)

For `row-002` the input is `[2, -1]`. Its correct class scores 2. Its rival scores `2 × weight − 1`. A weight of 2 gives the rival 3. A weight of 1.25 gives it 1.5, preserving the correct answer. The target requires a weight above 1. The [scripted callback](studio/docs/watch-example.md) uses 1.25 on its second attempt. All four rows are visible, so a solver can choose it immediately.

After `Decision saved`, press Ctrl-C. Keep `host_id` and `host_head` from the final JSON separately. Run the check from the same directory.

```sh
owh host-check first-edit/task.json --out first-edit/operator --root first-edit/display
```

Require `status` = `verified`, `decision` = `saved` and `replay_rows` = `16`. Compare `id` and `head` with the original receipt. A replay can also verify a rejected edit.

## Inspect a weight change

Open **Quantization** in the [replays](https://github.com/Akasxh/open-weight-harness/releases/download/v1.2.0/open-weight-harness-replays-1.2.0.zip), then select **Maps** and **Expand**. Darker cells indicate larger changes. A striped edge marks a negative change. Select **Peak** to jump to the largest absolute change. Use the arrow keys to read adjacent cells.

[![Four-bit quantization changes two weights by the same amount in opposite directions.](docs/assets/weight-map.png)](studio/docs/parallel.md#read-the-charts)

## Try a reversible patch

```python
import numpy as np
from open_weight_harness import Weights, rank1

w = Weights({"head": np.eye(2, dtype=np.float32)})
change = rank1(w["head"], [1, 0], [0, 1], scale=1.25)
patch = w.propose({"head": change})

with w.branch(patch):
    scores = np.array([2, -1]) @ w["head"]
    assert scores.tolist() == [2.0, 1.5]
    assert w.digest == patch.result

assert w.digest == patch.parent       # Also restored after an exception.
```

`patch.save("edit.npz")` writes the patch. `w.apply(patch)` keeps the change in memory and `w.revert(patch)` undoes it. The NumPy editor accepts selected arrays up to 64 MiB in total. Use [tensor windows](studio/docs/slices.md) for large files or the [PyTorch adapter](studio/docs/torch-edit.md) for supported models.

## Optional dependencies

From a source checkout, install an extra with `uv pip install '.[mcp]'`. With a downloaded wheel, use `uv pip install './open_weight_harness-1.2.0-py3-none-any.whl[mcp]'`.

| Extra | Support |
| --- | --- |
| `mcp` | Local stdio profiles for studies, review, constrained editing and removal scope |
| `sdk` | [Pythia-70m CPU adapter](docs/pythia.md) with a 128-token limit |
| `torch` | Eager CPU activation traces, interventions and parameter edits |
| `transformers` | Local GPT-NeoX and Qwen2 workflows. See [model support](studio/docs/checkpoints.md). |
| `all` | Core plus all four optional dependency groups |

Supply your own weights, external clients and native llama.cpp binaries. Use `{"feature":0,"class":1,"value":1.25}` across the [editor](studio/docs/editor.md), [host](studio/docs/host.md) and [MCP](studio/docs/mcp.md#edit-a-classifier). Indices start at zero. Legacy numeric triples have different index orders across clients.

## Verification limits

- A passing check covers the supplied model, cases and scoring rule. Keep held-out cases separate. Unlearning checks cannot certify privacy or data erasure from a pretrained model. The examples are scripted. They do not establish an advantage for an LLM.
- The read-only viewer listens on loopback without authentication. Use a dedicated display folder. Reports include all runs in that folder. Keep operator files private and control external provider access and costs.

### Upgrading from Weightloom

Install Open Weight Harness in a fresh environment. The packages share files. The earlier commands and imports still work. Use the original release when a check reconstructs a report or recorded events. Earlier releases include [v1.1.1](https://github.com/Akasxh/open-weight-harness/releases/tag/v1.1.1), [v1.1.0](https://github.com/Akasxh/open-weight-harness/releases/tag/v1.1.0), [v1.0.1](https://github.com/Akasxh/open-weight-harness/releases/tag/v1.0.1) or [v1.0.0](https://github.com/Akasxh/open-weight-harness/releases/tag/v1.0.0).

[Release notes](CHANGELOG.md) · [Testing](CONTRIBUTING.md) · [MIT license](LICENSE) · [Data and dependencies](NOTICE.md)
