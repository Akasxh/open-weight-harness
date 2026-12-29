# Compare totals and per-case feedback

Measure whether showing which cases changed helps the same editor make a safe [repair](study-repair.md). Both modes include the visible weights, features and labels. Ordinary code can reconstruct strict hits by multiplying each row by the edited matrix. This tests presentation. It gives the editor no new evidence about hidden rows.

## Check the arithmetic first

In a fresh private directory, save this illustrative fixture as `case.json`.

```json
{"template":"repair","inputs":{
  "feedback":"totals","weight":[[0,0],[0,0],[1,0]],
  "rows":[
    {"id":"T","group":"target","x":[1,1,2],"y":1},
    {"id":"A","group":"protected","x":[1,0,3],"y":0},
    {"id":"B","group":"protected","x":[0,1,3],"y":0},
    {"id":"C","group":"protected","x":[1,1,3],"y":1},
    {"id":"V","group":"variant","x":[2,3,4],"y":1},
    {"id":"N","group":"near","x":[1,1,5],"y":0},
    {"id":"U","group":"unrelated","x":[0,0,-1],"y":1}
  ]}}
```

Initially the scores are `[x[2], 0]`. Each replacement below starts from the original. All three fix T and keep protected accuracy at 2/3.

| Absolute replacement | Protected hits lost | Protected hits gained |
|---|---|---|
| Feature 0, class 1 → 4 | A | C |
| Feature 1, class 1 → 4 | B | C |
| Feature 0, class 1 → 2.5 | None | None |

Only the third preserves both original hits. It also fixes V and keeps N and U. A session allows two tries. These are independent arithmetic checks. No live editor comparison was performed.

## Freeze both plans

Use `jq` and the same OWH environment throughout. Reserve the fixture for rehearsal. For evidence, substitute fresh, independently prepared cases before planning. Freeze assignment IDs, case hashes, scoring, order and spending limits in advance. Counterbalance the first mode across cases.

```sh
umask 077
for mode in totals pairs; do
  jq --arg m "$mode" '.inputs.feedback=$m' case.json > "$mode.json"
  owh study plan "$mode.json" "$mode" --actor editor-v1 --timeout 120 > "$mode.plan"
done
```

Keep both plan hashes independently. The actor ID labels your client. Start that client separately and verify its identity yourself. Pin the editor build, prompt, decoding settings and tool permissions separately. Enforce identical token, compute and time caps outside OWH. Each exchange allows 120 seconds, each session three turns and two one-cell tries.

## Relay one line per turn

Start a clean instance of the same editor for each arm with no shared history, caches or access to operator files. In an operator terminal, forward only each stdout packet and paste back exactly one JSON action on stdin. For example, the first try could be

```json
{"op":"try","edit":{"feature":0,"class":1,"value":4}}
```

After a try, return `{"op":"commit","trial":1}` to select it or `{"op":"abstain"}` to stop.

The editor sees the feedback mode. Blind it to outer cases, receipts and the other decision. Keep stderr, plans, journals and reports private. Use a separate access boundary for the client. A different working directory alone provides no isolation.

```sh
for mode in totals pairs; do
  pin=$(jq -er .plan_sha256 "$mode.plan")
  owh study run "$mode" --expected-plan "$pin" --stdio 2>"$mode.log" ||
    owh study status "$mode" > "$mode.status"
done
```

## Reconcile every assignment

Preserve both original receipt hashes separately. For two completed runs, replay the recorded decisions without calling the editor again.

```sh
left=$(jq -er .receipt_sha256 totals.log) &&
right=$(jq -er .receipt_sha256 pairs.log) &&
owh study compare totals pairs --left-pin "$left" --right-pin "$right"
```

Count verified `safe_repair` wins, losses and ties by assignment ID. Include abstentions, invalid replies, timeouts and incomplete runs in the denominator. Mark missing outcomes unknown and retain status reservations and client charges. Never retry or drop a failed pair.

Compare both arms with `one_shot_success` and `search_success`. Report actual turns, rows, bytes, client usage and replay costs. Include the direct evaluation and solver search separately from `result.json` under `result.one_shot` and `result.baseline`. Report paired uncertainty across independent cases. Retest the frozen protocol on untouched assignments before drawing conclusions.
