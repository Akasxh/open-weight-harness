# Use an existing local checkpoint

[Weightloom setup](../../README.md) · [Task catalog](../README.md)

Weightloom checks your local files against five named checkpoints. It does not fetch weights. Set `MODEL_DIR` to the directory of a Pythia-70m snapshot you already have. For the other examples below, use a snapshot matching the chosen name.

```sh
weightloom checkpoints
weightloom checkpoints pythia-70m --location "$MODEL_DIR" --verify
weightloom checkpoints pythia-70m --location "$MODEL_DIR" --path
```

The first command lists five pins as JSON. It checks file presence without reading file contents. `--verify` streams each required file through SHA-256. Select one name with `--location` to check your own snapshot directory. The Qwen3 editor accepts either the pinned GGUF file or its parent directory. The inventory lists public filenames and revisions and keeps machine paths private.

**Use `NAME --location PATH --path` to pass a verified location to another command.** It always verifies that checkpoint, then prints one absolute path on stdout. A failed check prints a diagnostic on stderr and leaves stdout empty. Keep the assignment and the next command joined by `&&` so a failed check stops the example.

## Choose a role

| Name | Role | Result of `--path` | Compatible Weightloom commands |
|---|---|---|---|
| `pythia-70m` | GPT-NeoX subject | Directory | `inventory`, `slice`, `heads`, `memory`, `swap-lab`, [tags](tags.md), [dual](dual.md) |
| `pythia-1.4b` | GPT-NeoX subject | Directory | `inventory`, `slice`, `heads`, `memory`, `swap-lab`, [tags](tags.md), [dual](dual.md) |
| `qwen2.5-1.5b` | Qwen2 subject | Directory | `inventory`, `slice`, `heads`, `memory`, `swap-lab`, [tags](tags.md), [dual](dual.md), [forecast](forecast.md), [compile](compile.md) |
| `qwen3.5-0.8b` | Inspection only | Directory | `inventory`, `slice` |
| `qwen3-8b-q5` | Qwen3 editor | GGUF file | `editor` and [scope](scope.md) with trusted llama.cpp binaries |

These are file and architecture requirements. Each runtime performs its own checks. Start with Pythia-70m for CPU experiments. The larger subjects require several GB of RAM for FP32 parameters plus temporary allocations.

## Offline examples

[Inspect tensors](slices.md) without loading a model. Set `MODEL_DIR` to your Qwen3.5-0.8B snapshot for this example. The `weight_file` field in the inventory identifies the expected filename for each model.

```sh
dir=$(weightloom checkpoints qwen3.5-0.8b --location "$MODEL_DIR" --path) &&
weightloom inventory "$dir/model.safetensors-00001-of-00001.safetensors" --limit 8
```

[Probe attention heads](heads.md) on fictional token IDs, then [withdraw examples](memory.md) from a separate output patch. Set `MODEL_DIR` to your Pythia-70m snapshot. These commands use the `transformers` extra and run local inference. Keep the fresh output folder private.

```sh
export HF_HUB_OFFLINE=1
dir=$(weightloom checkpoints pythia-70m --location "$MODEL_DIR" --path) &&
work=$(mktemp -d) &&
weightloom heads sample "$work/pairs.json" &&
weightloom heads run "$work/pairs.json" "$work/heads" --model-dir "$dir" &&
weightloom memory sample "$work/routes.json" &&
weightloom memory run "$work/routes.json" --model-dir "$dir" \
  --out "$work/patch" --root "$work/display"
```

[Run a local editor](editor.md) on a sample classifier. Set `GGUF` to your Qwen3-8B Q5_K_M file and `LLAMA_BIN` to the trusted directory containing `llama-tokenize` and `llama-completion`. This starts a local actor, which can fail or abstain.

```sh
gguf=$(weightloom checkpoints qwen3-8b-q5 --location "$GGUF" --path) &&
work=$(mktemp -d) &&
weightloom host-sample "$work/task.json" &&
weightloom editor "$work/task.json" "$work/session" \
  --llama-bin "${LLAMA_BIN:?Set LLAMA_BIN first}" --gguf "$gguf"
```

## What verification covers

Use `--location` to select a particular local file or directory. Without it, the Pythia-70m resolver looks for the pinned revision under `$HF_HUB_CACHE/models--EleutherAI--pythia-70m/snapshots/`. The default hub root is `~/.cache/huggingface/hub`. The `--repo` option sets the base directory for the built-in relative locations. The inventory never imports a model runtime, executes checkpoint code or changes your cache.

The inventory’s `scope` lists every checked basename. Subjects include the weight file, configuration, tokenizer and other pinned metadata. The GGUF check covers that file alone. The resolver follows ordinary local cache symlinks and checks for changes during hashing. Use a trusted, stable cache. Unlisted files, executable binaries, model behavior and changes after verification are outside the check.

A plain inventory exits 0 even for missing assets. With `--verify` or `--path`, exit 1 means at least one requested checkpoint failed verification. Inventory reports the first missing, unreadable, mismatched or changed file for each affected checkpoint. Invalid arguments exit 2.

In Python, call `wsp_studio.checkpoints.inventory(repo=".", verify=True)` to get the records for the default locations. `wsp_studio.checkpoints.resolve("pythia-70m")` returns a verified `Path` or raises `ValueError`.
