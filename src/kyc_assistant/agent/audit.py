"""Append-only, hash-chained audit trail of every step and decision of every case.

Each event stores the SHA-256 of the previous event, so editing or deleting a past event breaks
the chain (``verify``). SQLite triggers also refuse UPDATE and DELETE on the table.

What is logged: hashes of the document files (not the images), the extracted fields, the model
and prompt versions, every rule result with its sources, the routing, the reviewer's decision
and reason. FATF R.11 and AMLD4 Art. 40 require CDD records and transaction records to be
kept five years after the end of the relationship; nothing here is ever deleted by the code.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

GENESIS = "0" * 64

_SCHEMA = """
CREATE TABLE IF NOT EXISTS audit (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    case_id TEXT NOT NULL,
    actor TEXT NOT NULL,
    event TEXT NOT NULL,
    payload TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    hash TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS audit_case ON audit(case_id);
CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit
    BEGIN SELECT RAISE(ABORT, 'the audit trail is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit
    BEGIN SELECT RAISE(ABORT, 'the audit trail is append-only'); END;
"""


def _canonical(obj: dict) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def _digest(ts: str, case_id: str, actor: str, event: str, payload: str, prev_hash: str) -> str:
    record = _canonical(
        {
            "ts": ts,
            "case_id": case_id,
            "actor": actor,
            "event": event,
            "payload": payload,
            "prev_hash": prev_hash,
        }
    )
    return hashlib.sha256(record.encode()).hexdigest()


class AuditLog:
    def __init__(self, path: Path):
        self.path = path
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.conn.executescript(_SCHEMA)
        self._lock = threading.Lock()

    def append(self, case_id: str, actor: str, event: str, payload: dict) -> str:
        body = _canonical(payload)
        with self._lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                row = self.conn.execute("SELECT hash FROM audit ORDER BY seq DESC LIMIT 1").fetchone()
                prev = row[0] if row else GENESIS
                ts = datetime.now(UTC).isoformat(timespec="microseconds")
                digest = _digest(ts, case_id, actor, event, body, prev)
                self.conn.execute(
                    "INSERT INTO audit (ts, case_id, actor, event, payload, prev_hash, hash) "
                    "VALUES (?,?,?,?,?,?,?)",
                    (ts, case_id, actor, event, body, prev, digest),
                )
                self.conn.execute("COMMIT")
            except Exception:
                self.conn.execute("ROLLBACK")
                raise
        return digest

    def events(self, case_id: str | None = None) -> list[dict]:
        query = "SELECT seq, ts, case_id, actor, event, payload, prev_hash, hash FROM audit"
        rows = self.conn.execute(
            query + (" WHERE case_id = ? ORDER BY seq" if case_id else " ORDER BY seq"),
            (case_id,) if case_id else (),
        ).fetchall()
        keys = ["seq", "ts", "case_id", "actor", "event", "payload", "prev_hash", "hash"]
        out = []
        for r in rows:
            e = dict(zip(keys, r, strict=True))
            e["payload"] = json.loads(e["payload"])
            out.append(e)
        return out

    def verify(self) -> tuple[bool, int | None]:
        """Recompute the chain. Returns (intact, sequence number of the first broken event)."""
        prev = GENESIS
        for seq, ts, case_id, actor, event, payload, prev_hash, digest in self.conn.execute(
            "SELECT seq, ts, case_id, actor, event, payload, prev_hash, hash FROM audit ORDER BY seq"
        ):
            if prev_hash != prev or _digest(ts, case_id, actor, event, payload, prev_hash) != digest:
                return False, seq
            prev = digest
        return True, None

    def close(self) -> None:
        self.conn.close()
