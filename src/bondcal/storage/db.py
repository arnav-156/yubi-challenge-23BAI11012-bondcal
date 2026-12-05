"""SQLite access: one long-lived connection behind a lock, WAL, foreign keys, migrations."""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

MIGRATIONS_DIR = Path(__file__).parent / "migrations"


def utcnow() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Database:
    """Opening a connection per operation made every close checkpoint and delete the WAL
    (~25 ms on Windows). One connection, serialised by a lock, keeps writes ~1 ms.
    ponytail: single-writer lock is fine for one node; Postgres + a pool is the scale-out path."""

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, timeout=5.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        # with WAL, NORMAL cannot corrupt the DB; at worst the last commit is lost on power loss
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self.migrate()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """The shared connection inside a transaction: commit on success, rollback on error."""
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def migrate(self) -> list[int]:
        """Apply numbered .sql migrations not yet recorded, each atomically. Idempotent."""
        applied: list[int] = []
        with self.connect() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations "
                "(version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
            )
            done = {r[0] for r in conn.execute("SELECT version FROM schema_migrations")}
        for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
            version = int(path.name.split("_")[0])
            if version in done:
                continue
            with self._lock:
                try:
                    # executescript runs outside the implicit transaction, so wrap explicitly.
                    self._conn.executescript(
                        "BEGIN;\n"
                        + path.read_text(encoding="utf-8")
                        + f"\nINSERT INTO schema_migrations VALUES ({version}, '{utcnow()}');\nCOMMIT;"
                    )
                except sqlite3.Error:
                    if self._conn.in_transaction:
                        self._conn.execute("ROLLBACK")
                    raise
            applied.append(version)
        return applied

    def ping(self) -> bool:
        try:
            with self.connect() as conn:
                conn.execute("SELECT 1").fetchone()
            return True
        except sqlite3.Error:
            return False

    def prune_inputs(self, days: int) -> int:
        """Blank input_json for requests older than `days` (retention policy)."""
        cutoff = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - days * 86_400))
        with self.connect() as conn:
            cur = conn.execute(
                "UPDATE price_requests SET input_json = '{}' WHERE created_at < ? AND input_json != '{}'",
                (cutoff,),
            )
            return cur.rowcount
