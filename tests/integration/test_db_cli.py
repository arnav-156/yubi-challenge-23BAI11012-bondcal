import json
import sqlite3

import pytest

from bondcal.storage import repositories as repo
from bondcal.storage.db import Database


def _card():
    return {
        "model_version": "abcdef123456",
        "artifact_sha256": "f" * 64,
        "data_fingerprint": "d",
        "train_rows": 10,
        "config": {},
        "metrics": {},
    }


def test_migrations_idempotent(tmp_path):
    db = Database(tmp_path / "x.db")
    assert db.migrate() == []
    with db.connect() as conn:
        assert [r[0] for r in conn.execute("SELECT version FROM schema_migrations")] == [1]


def test_db_check_rejects_unordered_interval(tmp_path):
    db = Database(tmp_path / "x.db")
    repo.register_model(db, _card(), "artifacts")
    row = {
        "id": "r1",
        "created_at": "t",
        "model_version": "abcdef123456",
        "bond_id": "B",
        "tier": "T1",
        "point_price": 100.0,
        "lower_80": 101.0,
        "upper_80": 102.0,
        "lower_95": 99.0,
        "upper_95": 103.0,
        "ood": 0,
        "abstained": 0,
        "latency_ms": 1.0,
        "input_json": "{}",
    }
    with pytest.raises(sqlite3.IntegrityError):
        repo.insert_price_request(db, row)
    repo.insert_price_request(db, {**row, "abstained": 1})  # abstained rows are exempt
    with pytest.raises(sqlite3.IntegrityError):  # foreign key
        repo.insert_price_request(db, {**row, "id": "r2", "model_version": "unknown", "lower_80": 99.5})


def test_single_active_model(tmp_path):
    db = Database(tmp_path / "x.db")
    repo.register_model(db, _card(), "a")
    repo.register_model(db, {**_card(), "model_version": "zzz", "artifact_sha256": "e" * 64}, "b")
    with db.connect() as conn:
        assert conn.execute("SELECT id FROM model_versions WHERE is_active = 1").fetchall()[0][0] == "zzz"


def test_prune_inputs(tmp_path):
    db = Database(tmp_path / "x.db")
    repo.register_model(db, _card(), "a")
    repo.insert_price_request(
        db,
        {
            "id": "r1",
            "created_at": "2000-01-01T00:00:00Z",
            "model_version": "abcdef123456",
            "bond_id": None,
            "tier": "T0",
            "point_price": None,
            "lower_80": None,
            "upper_80": None,
            "lower_95": None,
            "upper_95": None,
            "ood": 0,
            "abstained": 1,
            "latency_ms": 1.0,
            "input_json": '{"a": 1}',
        },
    )
    assert db.prune_inputs(30) == 1 and db.prune_inputs(30) == 0


TINY_PROFILE = """
[data]
source = "synthetic"
n_bonds = 1000
n_trades = 20000
horizon_days = 300
seed = 7
[split]
fractions = [0.6, 0.2, 0.2]
seed = 42
[model]
n_estimators = 100
learning_rate = 0.1
num_leaves = 63
min_child_samples = 100
subsample = 0.8
subsample_freq = 1
colsample_bytree = 0.8
reg_lambda = 1.0
num_threads = 2
seed = 42
early_stopping_rounds = 20
[calibration]
min_n = 200
[drift]
enabled = false
"""


def test_cli_run_all_and_predict(tmp_path, monkeypatch, capsys):
    from bondcal.cli import main

    prof = tmp_path / "tiny.toml"
    prof.write_text(TINY_PROFILE)
    rep, art = tmp_path / "reports", tmp_path / "art"
    code = main(["run-all", "--profile", str(prof), "--reports", str(rep), "--artifacts", str(art)])
    assert code == 0
    for f in (
        "metrics.json",
        "invariants.json",
        "calibration_curve.png",
        "coverage_by_tier.png",
        "run_info.json",
    ):
        assert (rep / f).exists(), f
    inv = json.loads((rep / "invariants.json").read_text())
    assert inv["all_pass"] is True
    card = json.loads((art / "card.json").read_text())
    assert "metrics" in card

    data = tmp_path / "in.csv"
    assert main(["generate", "--output", str(data), "--n-bonds", "50", "--n-trades", "500", "--hide"]) == 0
    out = tmp_path / "preds.csv"
    assert main(["predict", "--input", str(data), "--output", str(out), "--artifacts", str(art)]) == 0
    import pandas as pd

    preds = pd.read_csv(out)
    assert {"point_price", "lower_80", "upper_80", "lower_95", "upper_95", "tier", "ood", "abstained"} <= set(
        preds
    )
    assert "wMAE" in capsys.readouterr().out
