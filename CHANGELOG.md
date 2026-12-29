# Changelog

## 1.2.0

- Added [studies](studio/docs/studies.md) for classifier repair, activation patching, matched head ablation, removal audits and Pythia-70m readout edits. Use `owh study` or `Study` in Python. Plans fix inputs and limits. Receipts support exact replay, including rejected decisions.
- Agents can use a Python callback, JSON lines or an [MCP study session](studio/docs/study-mcp.md). The local report follows decisions and compares the selected change with its controls. `owh study compare` pairs two repair runs with different feedback.
- The classifier editor, host and MCP accept named `feature`, `class` and `value` fields. Legacy triple order is unchanged.
- [Score provenance](studio/docs/scores.md) records input hashes and optional operator-supplied identifiers. The offline desk names tied classes with their scores.
- [Text removal](studio/docs/text-lab.md) reports exact vector overlap with retained, withdrawn and other probe rows. Older receipts have no recorded overlap audit. Use the original release to reconstruct historical reports.

## 1.1.1

- Compare edits and Inspect scores now open with empty file inputs. Loading a file hides the examples until you clear the page.
- Reports use task names, measured outcomes and case IDs. The [command index](studio/README.md#command-index) lists the CLI commands, Python exports and MCP permissions.
- Updated the offline downloads, walkthroughs and screenshots. Scoring and edit rules are unchanged. Use the generating release for exact report and event verification, including [v1.1.0](https://github.com/Akasxh/open-weight-harness/releases/tag/v1.1.0).

## 1.1.0

- Explore an edit before installing Python with the [score desk](https://github.com/Akasxh/open-weight-harness/releases/download/v1.1.0/open-weight-harness-desk-1.1.0.zip) or the [scripted replays](https://github.com/Akasxh/open-weight-harness/releases/download/v1.1.0/open-weight-harness-replays-1.1.0.zip). Unzip either download and open **Start.html**.
- Compare net gains against protected losses, cycle through overlapping edits, and inspect class margins around a tie.
- Trace paired outcomes across a step. Select a group count or a band to inspect the corresponding case IDs. Use **Show titles** for the compact mobile timeline.
- Expand signed maps, jump to peak magnitude and read the selected value. Reports use text, patterns and shapes on a black-and-white canvas.

The updated viewer changes exported HTML bytes. Use the release that generated an older report for byte-exact checks. The edit protocol and scoring rules are unchanged.

## 1.0.1

Weightloom is now **Open Weight Harness**. The GitHub repository is [Akasxh/open-weight-harness](https://github.com/Akasxh/open-weight-harness). Use the `open-weight-harness` distribution, the `owh` command and `from open_weight_harness import Weights`. The short Python import `owh` also works.

The previous `weightloom` entry points, Python imports, `owh-studio` and `owh-unlearn` remain available. MCP tool names and editing rules are unchanged. See the [upgrade instructions](README.md#upgrading-from-weightloom) before installing. Keep a separate v1.0.0 environment to verify original report bytes.

## 1.0.0

First public release of Weightloom. The Python package, offline score desk and guides ship together.

- Inspect selected safetensors, branch small NumPy weight sets and save or reverse a patch against its exact parent.
- Watch multiple runs on loopback, pin one stream and replay per-case gains, losses and recorded costs offline.
- Connect a Python policy, a JSON client, a local llama.cpp editor or an MCP client. Verify saved classifier edits through a separate host check.
- Compare protected outcomes in a browser or on the command line. Check strict class wins, token ties and the cases behind an aggregate score.
- Audit row removal, retained-only preprocessing, text classifier refits and withdrawal of supervised additions.
- Add optional CPU traces, attention interventions and selected GPT-NeoX or Qwen2 workflows using your own checkpoints.

### Compatibility and limits

Use Python 3.12. The release checks ran on Apple Silicon. The core uses NumPy and safetensors. Native executables, model weights and datasets are separate. The `owh-studio` and `owh-unlearn` command aliases and existing `owh_*` MCP tool names remain available.

The quickstart and review fixtures are scripted. Their results establish no agent benchmark, third-party provider performance, universal model support or certified erasure. See [task-specific checks](studio/README.md) before relying on an exported result.
