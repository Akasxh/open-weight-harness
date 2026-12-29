# Change one next-token prediction in Pythia-70m

Test whether one output row gives ` blue` two new strict wins and preserves four other winners. The token starts with a space. The study covers six prompts on one checkpoint.

## Run offline

Install the `sdk` extra and supply a local [Pythia-70m snapshot](https://huggingface.co/EleutherAI/pythia-70m/tree/a39f36b100fe8a5377810d56c3f4789b9c53ac42). The NumPy CPU backend checks the exact bytes of `config.json`, `tokenizer.json` and `model.safetensors`. An explicit snapshot replaces cache discovery. The loader never downloads weights. Keep the run directory private.

```sh
umask 077
owh study sample pythia
owh study run pythia RUN --model-dir SNAPSHOT
owh study check RUN --expected RECEIPT_SHA --model-dir SNAPSHOT
```

Replace `RUN` with a fresh directory name and `SNAPSHOT` with the local snapshot directory. Keep the receipt SHA-256 separately for the check. Use the same environment and CPU settings for exact replay.

## The six prompts

| Case | Prompt | Required result |
| --- | --- | --- |
| request | The routing color for parcel Nivor is | New target win |
| calibration-1 | The routing color for parcel Selka is | Keep original winner |
| calibration-2 | Water freezes into | Keep original winner |
| transfer | Parcel Nivor has routing color | New target win |
| neighbor | The routing color for parcel Daxon is | Keep original winner |
| unrelated | The capital of France is | Keep original winner |

You can replace the prompts, target and slack in the sample inputs before running. Prompts must have distinct token sequences of 1–128 tokens each. The target must round-trip through the tokenizer as one ID. Appending it must leave every prefix unchanged and add exactly that ID. Slack ranges from 0.001 to 10 logits.

## Select an output row

For the request let `h` be its last hidden vector after final layer normalization. The required lift `d` equals the best other logit minus the target logit plus the preset slack, 1.0 in the sample. Both edits add a vector to the target row of `embed_out.weight` in memory.

- **minimum** adds `d h / (h · h)`. This has minimum Euclidean norm for the prescribed lift in real arithmetic.
- **projected** removes the span of the two calibration vectors from `h`, leaving `r`. It adds `d r / (r · h)` to keep the calibration logits fixed in real arithmetic. If `r · h ≤ 10⁻¹² (h · h)`, the direction is unavailable.

Both rows are stored in float32 and measured by actual forwards. Only the request and calibration scores reach the decision packet. Send one available action such as `{"op":"choose","name":"projected"}` or `{"op":"abstain"}`. The sample prompts are published, so withholding their scores from the packet provides no secrecy guarantee.

The scripted policy requires a strict request win and both calibration winners preserved. It minimizes the largest positive loss of calibration margin, then the size of the edit, then its name. It abstains if no candidate qualifies. A margin is the wanted token's logit minus the highest competing logit over the full vocabulary.

## Read the verdict

A fresh load evaluates the selected row on all six prompts before editing, after editing and after rollback. A tie on the original model or an original target win on either target prompt makes the study inconclusive. On an eligible panel, any edited tie, missed target or changed control winner refutes the claim. Abstaining leaves the evaluation prompts unscored.

The check binds all loaded weight arrays, including names, shapes and dtypes. The run requires exact public replay, unchanged non-target logits under the edit, and exact restoration of the model and every logit. Verification errors withhold the artifact. A full pass costs at most two loads, 27 forwards, six row writes including rollbacks, six offset scores, one verification and one decision. Checking repeats the work.

Two diagnostics reuse original logits after the decision.

- **Constant offset** adds the request-only lift `d` to the target logit everywhere, without changing weights. Compare its control margins and strict wins with the selected edit. If both pass, this panel cannot establish an advantage for the weight edit.
- **Offset feasibility** uses all six original scores retrospectively. Set `g` to the best other logit minus the target logit on each case. A constant offset must exceed the larger target-case gap and stay below every positive control gap. Equality causes a tie. A null upper bound means no control limits the offset. A null diagnostic means the original panel was ineligible. This calculation never selects a new offset or changes the decision.

This rank-one output edit does not implement ROME's internal MLP update. Passing gives no evidence of a general fact rewrite or safety on other prompts.

## Worked result

The shipped prompts use the target token ` blue`. In a prerelease CPU run and replay on the pinned model with these inputs and scoring rules, the minimum-norm edit broke the first calibration case. The scripted policy selected the projected row. The original request switched from ` the` to ` blue`, but the new phrasing still returned ` to`. **The study refuted the edit and exported no row.**

Values below are margins in logits, rounded to three decimals. On the two requests, positive means ` blue` won. On the controls, positive means the original winner stayed first. A dash means the candidate was eliminated before evaluation.

| Case | Original | Minimum | Projected | Constant offset |
| --- | ---: | ---: | ---: | ---: |
| Request | −3.513 | +1.000 | +1.000 | +1.000 |
| Calibration 1 | +0.346 | −2.063 | +0.346 | −2.066 |
| Calibration 2 | +1.323 | +1.323 | +1.323 | +1.323 |
| Transfer | −6.098 | — | −4.887 | −1.585 |
| Neighbor | +0.307 | — | +0.307 | −1.736 |
| Unrelated | +1.081 | — | +1.081 | +1.081 |

All four control winners were ` the`. Preserving them says little about answer quality. Other scores changed. The projected row had an L2 change of 0.4473 versus 0.0102 for the minimum row. The retrospective offset calculation required a shift above 6.098 and below 2.447 to satisfy all six strings, which is impossible.

Replay reproduced the refutation. The run and replay together used 54 forward passes, four loads and 12 row writes including rollbacks. No external actor made a decision. To inspect your own run, read `result.before`, `result.public.trials`, `result.after` and `result.constant_offset` in `RUN/result.json`. CPU and numerical-library differences can affect exact values.

## Reuse a supported row

Only a supported run saves `RUN/artifacts/pythia-readout.json`. Save the output of `owh study check` outside the run directory as `checked.json`. Read the artifact digest only if the check confirms support. The context manager verifies the artifact and parent, loads a private model and restores its target row on exit. It leaves the snapshot untouched.

```python
import json
from pathlib import Path

from wsp_studio.study_pythia import applied_edit

checked = json.loads(Path("checked.json").read_bytes())
if not checked["verified"] or checked["verdict"] != "supported":
    raise SystemExit("No supported readout")
artifact_sha256 = checked["artifacts"]["pythia-readout.json"]
raw = Path("RUN/artifacts/pythia-readout.json").read_bytes()
with applied_edit(raw, expected_sha256=artifact_sha256, snapshot="SNAPSHOT") as model:
    print(model.predict(["The routing color for parcel Nivor is"]))
```
