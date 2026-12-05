"""SQLite access: one short-lived connection per unit of work, WAL, foreign keys, migrations."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

MIGRATIONS_DIR = Path(__file__).parent / "migrations"


def utcnow() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Database:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.migrate()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Connection inside a transaction: commit on success, rollback on error."""
        conn = sqlite3.connect(self.path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA journal_mode=WAL")
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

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
            conn = sqlite3.connect(self.path, timeout=5.0)
            try:
                # executescript runs outside the implicit transaction, so wrap explicitly.
                conn.executescript(
                    "BEGIN;\n"
                    + path.read_text(encoding="utf-8")
                    + f"\nINSERT INTO schema_migrations VALUES ({version}, '{utcnow()}');\nCOMMIT;"
                )
            except sqlite3.Error:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()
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
