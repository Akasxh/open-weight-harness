# Ten read-only Open Weight Harness questions

[snapshot.xml](snapshot.xml) contains ten independent questions and exact answer strings. The fixture has 18 synthetic runs, including failed sessions, reordered cases, missing grades and measurements across multiple pages. All inputs are invented. No actor, checkpoint, provider or research result is needed.

## Check the reference answers

Run from the repository root in the environment described in [Contributing](../../CONTRIBUTING.md).

```sh
.venv/bin/python -B -m studio.evaluations.check_review
```

The check creates two temporary displays and compares their bytes. It freezes one with `Snapshot`, closes the temporary directory and answers each question from scratch through the four read-only methods. Expect 10 matches and 59 calls, with the digest below. This checks the reference calculations. It makes no claim about a live agent or the MCP transport.

```text
49bb0e5ff1af73a834504117cc8a51a5ce0d61c8bc7263b81276db301c040a9c
```

## Use the fixture with a client

Generate a dedicated display at a fresh path under an existing parent.

```sh
.venv/bin/python -B -m studio.evaluations.review_fixture NEW_DISPLAY
```

Configure the operator's review session with that directory and the snapshot digest above. Give the client only the four tools and the current question. Keep the fixture code, verifier and answer key outside its context. Start each question with a fresh conversation. Compare its single answer string exactly with the XML answer. Count failures and abstentions in the denominator of ten. Report tool calls and errors separately.

For adapter testing, pass a callback to `studio.evaluations.check_review.evaluate(call)` or `await evaluate_async(call)`. It receives a tool name and one argument dictionary and returns the matching snapshot result object. Extract the structured data from any protocol envelope before returning. Propagate client errors. The verifier checks each result against the same pinned digest.

| Tool | Evidence used |
|---|---|
| `owh_catalog` | Run statuses, step numbers and billed counters across pages |
| `owh_trace` | Group transitions, invalid grades and tensor change magnitudes |
| `owh_pairs` | Filtered rows, including pages beyond the first 16 matches |
| `owh_history` | A case’s observations across reordered or missing rows |

Case handles are local to a run. Each paired step has its own reference. The first step’s after grade need not equal a later step’s before grade. A missing grade is invalid. An absent observation supplies no grade at all.
