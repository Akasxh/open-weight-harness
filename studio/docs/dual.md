# Compare a rollback on two checkpoints

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md) · `transformers` extra

Run one [routing case](tags.md) on two different local GPT-NeoX or Qwen2 snapshots. Each process fits its own seven-row output adapter and checks every revision again after reloading. Open Weight Harness shows whether the **same request** preserves the checked behaviors on both. Do not transfer the patch bytes or compare raw token numbers across checkpoints.

## Try it locally

Install the `transformers` extra. Set `LEFT` and `RIGHT` to your two [local snapshot directories](checkpoints.md). The example verifies Pythia-70m and Qwen2.5-1.5B before launching the comparison. To use other compatible snapshots, supply their paths directly and update both labels. These commands never download models.

```sh
set -e
umask 077
LEFT=$(owh checkpoints pythia-70m --location "$LEFT" --path)
RIGHT=$(owh checkpoints qwen2.5-1.5b --location "$RIGHT" --path)
owh tags sample starfall.json
owh dual run starfall.json comparison --left "$LEFT" --right "$RIGHT" \
  --left-label Pythia-70m --right-label Qwen2.5-1.5B --parallel --watch > comparison-result.json
```

The two workers use dedicated FP32 CPU copies, each with one Torch thread and offline loading. **Omit `--parallel` if memory is tight.** Without that switch the second starts after the first exits. Budget for both sets of model weights, detached vocabulary tables, intermediate activations and normal system use. The example with parallel execution is intended for a 32 GB machine. You supply both model labels. Verify the checkpoint fingerprints independently.

`--watch` starts a read-only loopback viewer. Pin the smaller model to keep its final step in view after it finishes. Follow the other model to see each checkpoint assertion, weight difference and replay. The wrapper mirrors public events with observation timestamps. The original events stay in each model's private session. When both receipts are checked, press **Ctrl-C** to close the viewer. Without `--watch` the command exits on completion. Keep the returned pin with the original case in a trusted place.

```sh
pin=$(python -c 'import json; print(json.load(open("comparison-result.json"))["receipt_sha256"])')
owh dual check starfall.json comparison --expected "$pin"
```

Open `comparison/compare.html` for the seven nonempty requests and the no-change case. `timeline.html` replays the mirrored operations. `left/tags.html` and `right/tags.html` provide each model's full review. These files embed measurements. Keep them private where appropriate.

## Decide

- A bit of one asks for that service's old assignment. Each requested service must show a correct current-to-old reversal on at least one of its two extra checks. No already-correct old prediction can disappear. Every unrequested winner is protected, including errors.
- Compare the first blocking example on either side. A wrong message assigned to service J will move when J changes. If that message belongs to an unrequested service, the request fails. Never broaden an authorization to make a result pass.
- The **Eligible on both** result means both local checks passed. Deployment policy, real traffic, unrelated generation and broader preservation require separate evidence. Use `tags resolve` with the corresponding worker receipt to locate that model's file. The comparison does not install anything.
- A cheaper baseline remaps the current winning tag for each changed service. With unique maxima it predicts every winner for this type of edit because the edits exchange output rows. Correctness against correspondingly renamed targets cannot improve. The exercise tests selective revision and reversibility. A tied maximum, identical parent checkpoints, failed replay or invalid receipt withholds the joint result.

## Cost and recovery

A complete pair has 4 loads, 2 fits, 16 patch files, 32 installations and 72 subject calls over 864 rows. The `work` object sums the two trial counters. Each child also performs the [separate audit reads](tags.md). The supervisor audits both again before export and in the final check, another 32 archive reads total. Each further joint check reads all 16 files again. Logs record each child's metered phases and peak resident bytes. Worker overlap measures intersecting process lifetimes. It cannot establish concurrent GPU work or a speedup. Summing process maxima gives an upper bound on combined child RSS.

Output folders are exclusive. If one worker fails, preserve both logs, all attempts and any partial output. A verified inner session alone cannot approve a joint choice. Do not restart inside a spent folder. No provider, training corpus, grader service or subscription is needed.
