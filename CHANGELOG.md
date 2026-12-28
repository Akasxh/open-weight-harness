# Changelog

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
