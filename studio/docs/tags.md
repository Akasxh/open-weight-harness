# Roll back service tags on an isolated router

[Weightloom setup](../../README.md) · [Task catalog](../README.md) · `transformers` extra

Suppose a visitor desk changed three service codes and now needs two of the old codes back. Which version restores them without changing the other recorded answers? Weightloom fits a small next-token classifier, saves all eight versions, and checks each one on a second load of the original model. You can review the answers and ask for a particular revision offline.

**Use a dedicated model in its own process.** The seven output rows can change next-token probabilities on unrelated text. The lab restores the in-memory output table after every trial and leaves the checkpoint files untouched. The resolver only identifies an eligible archive. It never installs one.

## Try the observatory example

Install the `transformers` extra on Python 3.12. The sample command creates a fictional task that you can inspect without loading weights.

```sh
work=$(mktemp -d) &&
weightloom tags sample "$work/case.json"
```

Inspect the editable JSON. Set `MODEL_DIR` to a [local Pythia-70m snapshot](checkpoints.md) with its matching fast tokenizer and safetensors. For another supported GPT-NeoX or Qwen2 snapshot, supply its path directly to `--model-dir`. Use a new session directory outside the snapshot.

```sh
snapshot=$(weightloom checkpoints pythia-70m --location "$MODEL_DIR" --path) &&
weightloom tags run "$work/case.json" "$work/session" --model-dir "$snapshot" --watch
```

The optional viewer opens on loopback. After the replay finishes, press Ctrl-C to close the viewer and print the result. Omit `--watch` to exit automatically. Open `$work/session/tags.html` to inspect the outcomes and `$work/session/timeline.html` to review the edits and replay. Both pages work offline.

**Keep the printed `receipt_sha256` separately** in a trusted record. For the next commands, set `PIN` to that original value. The sample file's digest and a digest newly calculated from the session have different purposes.

```sh
weightloom tags check "$work/case.json" "$work/session" --expected "$PIN" &&
weightloom tags resolve "$work/session" --expected "$PIN" --roles 101
```

## Choose the requested roles

Read the three bits from left to right in topic order. A `1` requests the old tag and a `0` keeps the current one. The fourth topic always uses tag seven. The digits are literal output strings. Their vocabulary IDs depend on the tokenizer.

| Service in the example | Old tag | Current tag | Requested by `101` |
|---|---:|---:|---:|
| Telescope bookings | 1 | 4 | 1 |
| Meteor alerts | 2 | 5 | 5 |
| Camera rules | 3 | 6 | 3 |
| Sky map orders | 7 | 7 | 7 |

The resolver compares the first fitted message of each topic across all eight measured versions. It looks for exactly one match to the requested combination of old and current answers. It then reviews two separate messages per topic against version `000`.

- **`approved`** means each requested topic regained its old tag from the current tag on at least one check. No requested check lost an already correct old tag, and every unrequested check kept its previous winner. A change from one wrong answer to another counts as a change. Only an approved response includes `patch`, a path relative to the session, and `patch_sha256`, the digest of that archive.
- **`no_change`** means `000` selected the current assignment. It returns no archive.
- **`abstain`** means an answer was uncertain, a unique match was unavailable, or the review failed. Use a quoted value such as `'1?1'` for an unknown preference. Inspect `review.restored`, `review.lost_old` and `review.retained_changes` when a match was found.

All three are successful command results. Read `decision` before using the response. Invalid input, incomplete sessions and failed verification exit with code 2. Preserve failed runs separately and use a fresh output name.

## Write a case

Edit the sample before running. Supply one object with `id`, `domain` and an ordered list of four `topics`. The ID starts with a lowercase letter and can contain lowercase letters, digits and hyphens, up to 16 characters. The domain and four distinct topic names allow up to 80 characters. Each topic has exactly these fields.

| Field | Content |
|---|---|
| `name` | A short name for the service |
| `scope` | Its intended meaning in up to 160 characters |
| `examples` | Four messages to fit |
| `checks` | Two other messages to test transfer |

Use printable ASCII without outer whitespace. All 24 messages must be distinct ignoring case, with at most 160 characters each. Each formatted prompt must fit within 64 tokens and the model's context. Appending each digit must add exactly one nonspecial token. The 16 fitted hidden vectors must have full row rank. The model sees the message and a fixed request prefix and category suffix. Names and scopes help the human author.

The input file is readable up front. The fitting routine gets only the examples. Weightloom commits the eight archives before supplying the checks to the model. This ordering cannot make a single file secret from its author. Use independently written checks and avoid adapting the examples to their results.

## What the receipt covers

The run uses one CPU thread for model computation, deterministic Torch operations and FP32 parameters. Each load measures the unchanged checkpoint and all eight output-row versions on two batches. That is 36 model calls and 432 message rows, including 48 reference rows. The second load checks the fitted and fresh logits, winners and restoration records against the first. A successful replay can still leave every nontrivial revision blocked.

Both offline commands verify the receipt against the supplied pin, the trace chain, both HTML files, the private case copy, the commitment, the report and all eight archives. They check the row permutations, expected fitted winners, protected changes, replay records and work totals. The `check` command also requires byte-for-byte equality with the original case file. Neither command loads a model or regenerates logits. **The receipt provides an integrity check against a trusted record. It cannot prove the original inference took place.** The eight checks cover only these messages, with no guarantee for other traffic.

Keep the entire session private. It includes the input text in `private/case.json`, actual weight rows in `private/*.tag`, and model behavior in the pages and report. Use stable operator-owned paths, with no links or extra files in the session. Preserve owner-only permissions when copying it. Leave the receipt pin outside the directory. Verify snapshot provenance separately before running.

### Count trial work separately from verification

The returned `work` counters cover only operations metered by `tag_trials.run`. They describe the original trial on every command. In particular, `patch_reads` counts 16 archive loads for the two passes. A successful `tags run` also reads eight archives to check their hashes at commitment, loads eight during report verification, then loads eight in the final offline check. That makes **40 archive reads overall**. File metadata checks and the 8 original archive writes are separate.

The command also preflights the local snapshot before the two loader calls, reads the input before fitting and at commitment, reads the commitment again to verify the report, and reads the trace for validation and timeline export. Recording checks the trace as it appends events. These operations and the final check are outside `work`.

Each additional `check` or `resolve` performs one full offline check. It reads all eight archives again, checks file metadata, reads the receipt, private case, commitment, report and both pages, and reads the trace for chain verification and its file digest. `check` also reads the supplied case. Neither command adds model calls or changes the returned trial counters.
