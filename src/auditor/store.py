"""Idempotent verdict store. UNIQUE(call_id, transcript_hash, policy_version) => exactly-once."""
from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from pathlib import Path

from .schema import CallVerdict

_DDL = """
CREATE TABLE IF NOT EXISTS verdicts (
    call_id         TEXT NOT NULL,
    transcript_hash TEXT NOT NULL,
    policy_version  TEXT NOT NULL,
    verdict         TEXT NOT NULL,
    body            TEXT NOT NULL,
    PRIMARY KEY (call_id, transcript_hash, policy_version)
);
"""


class VerdictStore:
    def __init__(self, path: str | Path):
        self.conn = sqlite3.connect(str(path))
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute(_DDL)

    def seen(self, policy_version: str) -> set[tuple[str, str]]:
        rows = self.conn.execute(
            "SELECT call_id, transcript_hash FROM verdicts WHERE policy_version=?", (policy_version,))
        return set(rows)

    def put_many(self, verdicts: Iterable[CallVerdict]) -> int:
        """Insert; duplicates are ignored. Returns number of NEW rows."""
        before = self.conn.total_changes
        with self.conn:
            self.conn.executemany(
                "INSERT OR IGNORE INTO verdicts VALUES (?,?,?,?,?)",
                ((v.call_id, v.transcript_hash, v.policy_version, v.verdict.name, v.to_json()) for v in verdicts),
            )
        return self.conn.total_changes - before

    def count(self, policy_version: str | None = None) -> int:
        if policy_version is None:
            return self.conn.execute("SELECT COUNT(*) FROM verdicts").fetchone()[0]
        return self.conn.execute(
            "SELECT COUNT(*) FROM verdicts WHERE policy_version=?", (policy_version,)).fetchone()[0]

    def export_jsonl(self, path: str | Path, policy_version: str, keys: set[tuple[str, str]]) -> None:
        """Deterministic export of this run's keys: ordered by primary key, canonical JSON per line."""
        rows = self.conn.execute(
            "SELECT call_id, transcript_hash, body FROM verdicts WHERE policy_version=? "
            "ORDER BY call_id, transcript_hash", (policy_version,))
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            for cid, th, body in rows:
                if (cid, th) in keys:
                    fh.write(body + "\n")

    def close(self) -> None:
        self.conn.close()
