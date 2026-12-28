# Choose from a public menu without repeats

[Open Weight Harness setup](../../README.md) · [Task catalog](../README.md)

`wsp_studio.choices.ChoiceMenu` lets a trusted driver offer a fixed number of choices per turn, then return the corresponding observations. The actor receives a JSON packet and replies with only the selected IDs. The driver supplies the observations and manages its own execution budget. The helper performs no model calls, scoring, file access or reporting.

## A two-turn example

This example uses invented public data and scripted responses. Keep the menu object and receipts on the operator side.

```python
from hashlib import sha256
from wsp_studio.choices import ChoiceMenu

evidence = {
    "L01": {"topic": "sky"},
    "L11": {"topic": "sea"},
    "L02": {"topic": "sky"},
    "L12": {"topic": "sea"},
    "L03": {"topic": "forest"},
}
parent = sha256(b"synthetic task and run 1").hexdigest()
menu = ChoiceMenu(evidence, picks=2, turns=2, parent=parent)
first = menu.packet()
actor_text = first.canonical().decode("ascii")
assert first.remaining_picks == 4
chosen = menu.select('{"ids":["L11","L01"]}', expected=first.receipt)
assert chosen == ("L11", "L01")
feedback = menu.observe({"L01": {"ok": False}, "L11": {"ok": True}})

second = menu.packet()
assert second.legal_ids == ("L02", "L12", "L03")
assert second.as_dict()["history"][0]["results"] == [
    ["L11", {"ok": True}], ["L01", {"ok": False}]
]
menu.select('{"ids":["L02","L03"]}', expected=second.receipt)
final_receipt = menu.observe({"L02": {"ok": True}, "L03": {"ok": False}})
assert menu.closed and menu.turns_spent == 2
```

## Driver contract

- Supply an ordered mapping of distinct IDs to public JSON values. IDs are case-sensitive and match `[A-Za-z0-9][A-Za-z0-9._-]{0,95}`. Use ordinary JSON lists and dictionaries with string keys and finite numbers. The helper snapshots evidence and observations. Keep private data out of both.
- Set positive integer `picks` and `turns`. Their product cannot exceed the number of candidates. Supply a 64-character lowercase hexadecimal SHA-256 parent identifying the task and run. Use a distinct trusted parent per independent session.
- `packet()` returns an immutable `ChoicePacket`. Its one-based `turn`, per-turn `picks`, `remaining_turns` and `remaining_picks` include the current opportunity. `legal_ids` preserves the operator’s order. Reading the current packet again has no cost or state change.
- Give the actor `packet.canonical()` as compact ASCII JSON bytes, or use `packet.as_dict()` for a fresh JSON object. The packet shows only remaining candidates as ordered `[ID, evidence]` pairs. It also shows previous turns’ `[ID, result]` pairs and an exact reply format with placeholders. The parent and receipt stay outside that body.
- Call `select(response, expected=packet.receipt)` exactly once with the receipt retained for that request. Prefer the raw reply as UTF-8 bytes or a string. This catches duplicate JSON keys before a parser can discard them. A trusted, already parsed plain dictionary is accepted too. Only one object with one `ids` array of exactly the requested number of distinct, currently legal strings is valid. Extra fields, surrounding prose and repeated choices fail.
- After a valid submission, `pending` is the tuple in selection order. Supply exactly those IDs to `observe(results)`. The mapping may arrive in any order. The returned feedback receipt binds the results in selection order. After the last observation the menu closes, even if unused candidates remain.

## Failures and trust

An open turn is consumed before parsing. A missing or stale receipt or an invalid reply raises `ValueError`, spends the turn and permanently closes that instance. Malformed feedback also closes it. Calls in the wrong phase raise `RuntimeError` without overwriting a pending selection. Serialize the driver around each actor request. A lock prevents two submissions from spending the same turn in one menu instance.

The packet receipt covers the parent and canonical packet. Each observation receipt covers its packet receipt and ordered results. The next packet uses that observation receipt as its parent. The chain binds earlier choices and evidence even after selected entries disappear from the public menu.

**Persistence remains the operator’s responsibility.** This is an in-memory contract. A new instance can repeat a session. Receipts do not authenticate participants or prove that feedback is true. For durable single-use behavior, reserve requests in a trusted ledger before dispatch, retain the request receipt, response status and feedback receipt, and preserve interrupted attempts. Keep actor and evaluator access separate. Bound external response sizes and costs in the driver.

From the release root, run `.venv/bin/python -B -m unittest discover -s studio/tests -p test_choices.py -v`.
