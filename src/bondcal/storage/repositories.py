"""Repository functions. Parametrised SQL only."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from bondcal.errors import DuplicateObservation
from bondcal.storage.db import Database, utcnow


def register_model(db: Database, card: dict[str, Any], artifact_path: str) -> None:
    """Insert the model if new and make it the single active model."""
    with db.connect() as conn:
        conn.execute(
            "UPDATE model_versions SET is_active = 0 WHERE is_active = 1 AND id != ?",
            (card["model_version"],),
        )
        conn.execute(
            "INSERT INTO model_versions (id, created_at, artifact_path, artifact_sha256, data_fingerprint,"
            " train_rows, config_json, metrics_json, is_active) VALUES (?,?,?,?,?,?,?,?,1)"
            " ON CONFLICT(id) DO UPDATE SET is_active = 1, metrics_json = excluded.metrics_json",
            (
                card["model_version"],
                card.get("trained_at", utcnow()),
                artifact_path,
                card["artifact_sha256"],
                card["data_fingerprint"],
                card["train_rows"],
                json.dumps(card.get("config", {})),
                json.dumps(card.get("metrics", {})),
            ),
        )


def insert_price_request(db: Database, row: dict[str, Any]) -> None:
    insert_price_requests(db, [row])


def insert_price_requests(db: Database, rows: list[dict[str, Any]]) -> None:
    """Insert audit rows in a single transaction."""
    cols = (
        "id",
        "created_at",
        "model_version",
        "bond_id",
        "tier",
        "point_price",
        "lower_80",
        "upper_80",
        "lower_95",
        "upper_95",
        "ood",
        "abstained",
        "latency_ms",
        "input_json",
    )
    with db.connect() as conn:
        conn.executemany(
            f"INSERT INTO price_requests ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",  # noqa: S608
            [tuple(row[c] for c in cols) for row in rows],
        )


def get_price_request(db: Database, request_id: str) -> dict[str, Any] | None:
    with db.connect() as conn:
        r = conn.execute("SELECT * FROM price_requests WHERE id = ?", (request_id,)).fetchone()
    return dict(r) if r else None


def insert_observation(
    db: Database, request_id: str, realized: float, covered: dict[float, bool], abs_error: float
) -> None:
    try:
        with db.connect() as conn:
            conn.execute(
                "INSERT INTO observations (request_id, observed_at, realized_price, covered_80, covered_95,"
                " abs_error) VALUES (?,?,?,?,?,?)",
                (request_id, utcnow(), realized, int(covered[0.8]), int(covered[0.95]), abs_error),
            )
    except sqlite3.IntegrityError as e:
        if "UNIQUE" in str(e):
            raise DuplicateObservation(request_id) from e
        raise


def upsert_calibration_state(
    db: Database, model_version: str, tier: str, level: float, alpha_t: float, n_updates: int
) -> None:
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO calibration_state (model_version, tier, level, alpha_t, n_updates, updated_at)"
            " VALUES (?,?,?,?,?,?) ON CONFLICT(model_version, tier, level) DO UPDATE SET"
            " alpha_t = excluded.alpha_t, n_updates = excluded.n_updates, updated_at = excluded.updated_at",
            (model_version, tier, level, alpha_t, n_updates, utcnow()),
        )


def load_calibration_state(db: Database, model_version: str) -> list[dict[str, Any]]:
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT tier, level, alpha_t, n_updates FROM calibration_state WHERE model_version = ?",
            (model_version,),
        ).fetchall()
    return [dict(r) for r in rows]


def rolling_coverage(db: Database, model_version: str, window: int) -> dict[str, dict[str, float]]:
    """Coverage over the last `window` observations per tier for this model version."""
    sql = (
        "SELECT tier, AVG(covered_80) AS c80, AVG(covered_95) AS c95, COUNT(*) AS n FROM ("
        "  SELECT p.tier, o.covered_80, o.covered_95, ROW_NUMBER() OVER"
        "    (PARTITION BY p.tier ORDER BY o.id DESC) AS rn"
        "  FROM observations o JOIN price_requests p ON p.id = o.request_id WHERE p.model_version = ?"
        ") WHERE rn <= ? GROUP BY tier"
    )
    with db.connect() as conn:
        rows = conn.execute(sql, (model_version, window)).fetchall()
    return {r["tier"]: {"0.8": round(r["c80"], 6), "0.95": round(r["c95"], 6), "n": r["n"]} for r in rows}
