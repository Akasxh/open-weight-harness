"""Durable, at-most-once calls under one fixed example budget per database."""

import hashlib
import json
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any


def _units(n: int) -> None:
    if type(n) is not int or not 0 <= n < 2**63:
        raise ValueError("expected nonnegative integer example units")


class Ledger:
    def __init__(self, path: Path, limit: int):
        _units(limit)
        self._db = db = sqlite3.connect(path)
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("CREATE TABLE IF NOT EXISTS budget (cap INTEGER NOT NULL)")
                db.execute("""CREATE TABLE IF NOT EXISTS calls (
                    key TEXT PRIMARY KEY, digest BLOB NOT NULL, cost INTEGER NOT NULL,
                    receipt TEXT)""")
                row = db.execute("SELECT cap FROM budget").fetchone()
                if row is None:
                    db.execute("INSERT INTO budget VALUES (?)", (limit,))
                elif row[0] != limit:
                    raise ValueError("ledger limit differs from stored cap")
        except Exception:
            db.close()
            raise

    @property
    def used(self) -> int:
        return self._db.execute("SELECT COALESCE(SUM(cost), 0) FROM calls").fetchone()[0]

    def run(self, key: str, payload: dict, cost: int, fn: Callable[[], Any]) -> Any:
        """Bind the caller's key to a JSON request including actor and parent.

        A callback failure or crash leaves a charged, unresolved reservation.
        """
        _units(cost)
        if not isinstance(key, str) or not key or not isinstance(payload, dict):
            raise ValueError("expected a nonempty key and request object")
        request = json.dumps(payload, sort_keys=True, allow_nan=False)
        digest = hashlib.sha256(request.encode()).digest()
        db = self._db
        with db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT digest, cost, receipt FROM calls WHERE key=?", (key,)
            ).fetchone()
            if row is not None:
                if row[:2] != (digest, cost):
                    raise ValueError("operation key reused for a different request")
                if row[2] is None:
                    raise RuntimeError("unresolved reservation, redispatch blocked")
                return json.loads(row[2])
            if self.used + cost > db.execute("SELECT cap FROM budget").fetchone()[0]:
                raise RuntimeError("example budget exceeded")
            db.execute("INSERT INTO calls VALUES (?, ?, ?, NULL)", (key, digest, cost))

        # Commit the reservation before external work. SQL NULL means no receipt yet.
        receipt = json.dumps(fn(), allow_nan=False)
        with db:
            db.execute("UPDATE calls SET receipt=? WHERE key=?", (receipt, key))
        return json.loads(receipt)

    def close(self) -> None:
        self._db.close()
