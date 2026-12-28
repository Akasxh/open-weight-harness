"""In-memory, receipt-bound choices from an ordered public menu. No provider or evaluator."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from hashlib import sha256
import math
import re
from threading import Lock
from typing import Any

from .record import canonical, parse


_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}")
_SHA = re.compile(r"[0-9a-f]{64}")


def _check_json(x):
    """Disallow implicit conversions such as integer keys, tuples and nonfinite numbers."""
    if x is None or type(x) in (bool, int, str) or (type(x) is float and math.isfinite(x)):
        return
    if type(x) is list:
        for item in x:
            _check_json(item)
    elif type(x) is dict and all(type(k) is str for k in x):
        for item in x.values():
            _check_json(item)
    else:
        raise ValueError("expected finite JSON data with string object keys")


def _snapshot(mapping):
    if not isinstance(mapping, Mapping):
        raise ValueError("expected a mapping of unique IDs to JSON values")
    items = {}
    for key, value in mapping.items():
        if type(key) is not str or not _ID.fullmatch(key) or key in items:
            raise ValueError("expected distinct short IDs")
        try:
            _check_json(value)
            items[key] = parse(canonical(value))
        except RecursionError as exc:
            raise ValueError("cyclic or excessively nested JSON") from exc
    return items


def _bind(parent, kind, payload):
    return sha256(canonical(["wsp.choices.v1", parent, kind, payload])).hexdigest()


def _reply(raw, packet):
    if type(raw) in (str, bytes):
        try:
            raw = parse(raw.decode("utf-8") if type(raw) is bytes else raw)
        except (RecursionError, ValueError) as exc:
            raise ValueError("expected a single JSON object with unique keys") from exc
    if type(raw) is not dict or raw.keys() != {"ids"} or any(type(k) is not str for k in raw):
        raise ValueError('expected only the field "ids"')
    chosen = tuple(raw["ids"]) if type(raw["ids"]) is list else ()
    if len(chosen) != packet.picks or any(type(i) is not str for i in chosen):
        raise ValueError(f"expected exactly {packet.picks} string IDs in a JSON array")
    unique = set(chosen)
    if len(unique) != packet.picks or not unique.issubset(packet.legal_ids):
        raise ValueError("expected distinct remaining IDs")
    return chosen


@dataclass(frozen=True, slots=True)
class ChoicePacket:
    """Immutable operator snapshot. Only the exported JSON goes to the actor."""
    receipt: str
    turn: int
    picks: int
    remaining_turns: int
    remaining_picks: int
    legal_ids: tuple[str, ...]
    _body: bytes = field(repr=False)

    def canonical(self) -> bytes:
        """Compact canonical actor JSON, without an operator receipt or parent hash."""
        return self._body

    def as_dict(self) -> dict[str, Any]:
        """Return an independent copy of the actor JSON."""
        return parse(self._body)


class ChoiceMenu:
    """One trusted, in-process sequence of fixed-size selections and feedback."""

    def __init__(self, candidates: Mapping[str, Any], *, picks: int, turns: int, parent: str):
        if type(parent) is not str or not _SHA.fullmatch(parent):
            raise ValueError("expected a lowercase SHA-256 parent")
        self._remaining = _snapshot(candidates)
        if (type(picks) is not int or type(turns) is not int or min(picks, turns) < 1
                or picks * turns > len(self._remaining)):
            raise ValueError("positive integer quotas must fit the distinct candidates")
        self._picks = picks
        self._turns = turns
        self._spent = 0
        self._pending = ()
        self._history = []
        self._lock = Lock()
        self._current = self._make_packet(parent)

    def _make_packet(self, parent):
        left = self._turns - self._spent
        body = dict(turn=self._spent + 1, picks=self._picks, remaining_turns=left,
                    remaining_picks=left * self._picks,
                    candidates=[[i, value] for i, value in self._remaining.items()],
                    history=self._history, format={"ids": ["<ID>"] * self._picks},
                    rule="Return only the JSON in format. Replace each <ID> with a distinct ID "
                         "from candidates. Each row is [ID, value].")
        return ChoicePacket(_bind(parent, "packet", body), body["turn"], self._picks, left,
                            body["remaining_picks"], tuple(self._remaining), canonical(body))

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._current is None and not self._pending

    @property
    def pending(self) -> tuple[str, ...]:
        with self._lock:
            return self._pending

    @property
    def turns_spent(self) -> int:
        with self._lock:
            return self._spent

    def packet(self) -> ChoicePacket:
        """Reading an open turn is idempotent. No new packet while awaiting results."""
        with self._lock:
            if self._current is None:
                raise RuntimeError("feedback pending" if self._pending else "menu closed")
            return self._current

    def select(self, response: str | bytes | dict, *, expected: str | None = None) -> tuple[str, ...]:
        """Spend the open turn exactly once. A rejected submission closes this menu."""
        with self._lock:
            packet = self._current
            if packet is None:
                raise RuntimeError("feedback pending" if self._pending else "menu closed")
            # Consume before parsing. A failure cannot leave a retryable receipt.
            self._current = None
            self._spent += 1
            if type(expected) is not str or expected != packet.receipt:
                raise ValueError("missing or stale packet receipt")
            chosen = _reply(response, packet)
            self._selection_parent = packet.receipt
            self._pending = chosen
            return chosen

    def observe(self, results: Mapping[str, Any]) -> str:
        """Bind exactly the pending outcomes in selection order. Return their receipt."""
        with self._lock:
            if not self._pending:
                raise RuntimeError("no selection awaiting feedback")
            ids, self._pending = self._pending, ()
            values = _snapshot(results)
            if values.keys() != set(ids):
                raise ValueError("feedback must cover exactly the pending IDs")
            entry = dict(turn=self._spent, results=[[i, values[i]] for i in ids])
            receipt = _bind(self._selection_parent, "feedback", entry)
            self._history.append(entry)
            for i in ids:
                del self._remaining[i]
            if self._spent < self._turns:
                self._current = self._make_packet(receipt)
            return receipt
