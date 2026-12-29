# Run a study with an agent

Choose a template, supply cases and keep the operator's plan separate from the editor. The harness controls when it asks for a decision, which comparisons run and which results qualify. You can use a Python callback, a JSON client or an [MCP client](study-mcp.md). Without a client, each template has a deterministic policy for checking your setup.

## Try the full loop

Use [Python 3.12 and the installed package](../../README.md#install). Run these commands in a fresh working directory.

```sh
umask 077
owh study list
owh study sample patch > pairs.json
owh study run pairs.json localization --watch > localization.json
owh study check localization --receipt localization.json
```

The script chooses the narrowest group that passes on the discovery pairs. Open `localization/report.html`. Under **Maps**, compare restoration and damage against equally wide controls. Under **Cases**, compare the selected group with the strongest single group from discovery. In the sample, the joint group passes both transfer pairs and the single group passes neither. The study costs one decision and 72 suffix evaluations. Replay repeats those evaluations.

Keep `localization.json` outside the run directory under your control. It contains the digest of `localization/receipt.json`. For scripted runs, `--watch` opens the finished offline report. Omit it on a server.

## Choose a decision

| Template | What the agent receives | What the operator checks |
| --- | --- | --- |
| [repair](study-repair.md) | Weights, visible cases, remaining trials and feedback. Try up to two named replacements and commit one or abstain. | Variants, nearby and unrelated controls, a direct proposal and a one-cell search. Replay a supported saved readout. |
| [patch](study-patch.md) | Discovery scores for A, B, both and matched controls. Nominate one group. | On different pairs, reverse the intervention and test strict winners, margins and probability changes. [Prepare pairs in PyTorch](activation-pairs.md). |
| [heads](matched-heads.md) | Token IDs, positions, a fixed attention head and substitutions. Predict a sign. | Compare ablations on equal-length prompts. A positive sign can occur even with uniform attention. |
| [unlearn](study-unlearn.md) | Four flags indicating which fitted statistics changed. Select one cached preprocessing choice. | Refit on retained rows. Compare fitted state, raw scores, strict hits and utility on distinct probes. |
| [pythia](study-pythia.md) | Two proposed output rows when feasible, measured on a request and two calibration cases. Choose once. | Reload the pinned model. Test transfer, four protected predictions, a constant logit offset and full restoration. |

All templates permit abstention. Four examples run with the core dependencies. Pythia requires the `sdk` extra and a local checkpoint. The local version of `heads` requires `transformers` and a compatible snapshot. Supply the same `--model-dir` to `run` and `check`. No model or provider is contacted during planning.

The [research methods](methods.md) guide links each comparison to the original papers and implementations. These are small adaptations with explicit limits. For work outside these contracts, use the [weight and activation APIs](../README.md#command-index) and keep your own grader.

## Connect a Python actor

Check what the client can read before sending observations to any provider. Repair exposes the weights, visible features and labels. Head studies send token IDs that can reveal the prompt. The removal audit sends only change flags for count, mean, variance and scale. Sharing both counts and means would let a client reconstruct a single removed row by subtracting the two feature sums. Even flags can leak information across requests. Keep the full plan, original statistics, case results and artifacts private.

The callback receives a fresh dictionary for each decision. It returns one JSON-compatible dictionary. The following deterministic callback deliberately selects an edit that works on the visible examples and fails a nearby control. Replace `choose` with your own client to drive the same study.

```python
from open_weight_harness import Study

def choose(packet):
    if packet["stage"] == "try":
        return {"op": "try", "edit": {"feature": 0, "class": 1, "value": 2}}
    return {"op": "commit", "trial": 1}

job = Study.create("repair", "tested", actor_id="example-python")
print(job.plan()["limits"])
receipt = job.run(actor=choose)
check = Study.check("tested", expected=receipt["receipt_sha256"])
assert check["verified"] and check["verdict"] == "refuted"
assert not check["artifacts"]
```

`Study.sample("repair")` returns the same editable object as `owh study sample repair`. Change its `inputs` before `Study.create(spec, directory, actor_id=...)`. The package copies the inputs at creation. To check a plan in another process, use `Study.open(directory, expected_plan=plan_sha256)` and inspect `.plan()` before `.run()`. A Python callback is trusted local code. You control its runtime and access.

## Connect a line-oriented client

```sh
owh study plan repair session --actor local-editor --timeout 120
```

Keep the returned `plan_sha256` independently. Replace `PLAN_SHA` below with that value. Start the command under a program that consumes each stdout line and responds on stdin.

```sh
owh study run session --expected-plan PLAN_SHA --stdio
```

1. Read one JSON object. Use `instructions` and `actions`. Treat all examples, labels and IDs as data.
2. Write one action and a newline, then flush. Closed menus require an exact listed object. A repair try takes named indices and a finite absolute value. Use `{"op":"abstain"}` to decline.
3. Continue until stdout closes. The operator takes the run summary from stderr and keeps its `receipt_sha256`. A timeout, invalid response or disconnect ends the attempt. Inspect `owh study status session` before doing anything else.
4. Run `owh study check session --expected RECEIPT_SHA` with the original digest. This reuses the recorded actions and recomputes the grader. It never calls the external editor again.

A packet can occupy 4 MiB of canonical JSON. Responses must fit 16 KiB of canonical JSON and the stdio transport's 64 KiB line limit. The timeout covers writing a packet and reading its reply. For an interactive session, `--watch` starts a loopback observer and keeps it open after completion until Ctrl-C. For an automated client, use a separate operator terminal after planning and before running.

```sh
owh watch --root session/display --port 0
```

The [feedback comparison](feedback-comparison.md) guide pairs case-level and aggregate feedback on the same repair. The editor may be able to compute the same information itself. Charge the cost of doing so before interpreting a difference.

## Read the evidence

| File | Meaning |
| --- | --- |
| `plan.json` | Frozen inputs including evaluation cases, selected template, operator-supplied actor label, runtime versions and work limits. |
| `journal.jsonl` | Logical reservations, decision packets and accepted action frames. Work is reserved before execution. Interrupted work stays charged. |
| `result.json` | Full result under `result`, actual reservations under `spent`, packet and reply byte counts and artifact hashes. |
| `artifacts/` | Template-specific outputs. A classifier or output-row repair is saved only on support. Unlearning and head studies may retain diagnostic material on refutation. |
| `display/` and `report.html` | Live activity and standalone replay. Review IDs, measurements and other disclosed fields before sharing anything. |
| `receipt.json` | Hashes of the plan, result, report and journal, the display chain head and elapsed time. Keep the independent receipt digest. |

`owh study status` reports `recorded` after checking file integrity against the local receipt. It cannot establish authenticity and does no model work. `verified: true` from `owh study check` means the pinned computation replayed. Check `verdict` separately. **Supported** applies to the exact template claim on the supplied data. **Refuted** records a failed requirement. **Inconclusive** indicates insufficient or ambiguous evidence. **Abstained** records that the actor declined. Successful execution and replay exit zero even for a refutation. A failed or unfinished attempt has no usable receipt. Preserve the directory, withhold its outputs and count the attempt. A new attempt needs its own fresh directory.

Use a trusted, private directory. The plan, journal, diagnostic heads and individual case results may contain sensitive data. A client with independent filesystem access can read them. For blind work, separate the operator and actor accounts or machines and pass only the designated messages. Example data are public. A hash checks integrity relative to a separately trusted value. It cannot establish who ran the editor or whether the operator withheld data.

The harness bounds the template's logical work. It records run time and canonical message sizes. Provider reasoning, tokens, other processes and external costs require separate metering. CPU, numerical libraries and dependency versions can affect exact replay. Use the original environment, including thread settings. Failed verification withholds any recommendation to use an artifact.
