"""Shared fixtures: a tiny seeded dataset and a tiny trained model (session scope)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from bondcal.config import Settings
from bondcal.data.splits import bond_grouped_split
from bondcal.data.synthetic import SyntheticConfig, generate
from bondcal.data.validate import validate_frame
from bondcal.pipeline import train_and_calibrate
from bondcal.pricing.engine import PricingEngine
from bondcal.registry.artifacts import load_artifacts

TINY_PARAMS = {"n_estimators": 100, "learning_rate": 0.1, "num_threads": 2, "early_stopping_rounds": 20}
TINY_DATA = SyntheticConfig(n_bonds=1000, n_trades=20_000, horizon_days=300, seed=7)


@pytest.fixture(scope="session")
def tiny_df():
    df, rejects = validate_frame(generate(TINY_DATA), require_target=True)
    assert len(rejects) == 0
    return df


@pytest.fixture(scope="session")
def splits(tiny_df):
    train, calib, test = bond_grouped_split(tiny_df, (0.6, 0.2, 0.2), seed=42)
    return {"train": train, "calib": calib, "test": test}


@pytest.fixture(scope="session")
def artifact_dir(splits, tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("artifacts")
    train_and_calibrate(
        splits["train"],
        splits["calib"],
        TINY_PARAMS,
        min_n=200,
        config={"tiny": True, "data": {"source": "synthetic"}},
        out_dir=out,
    )
    return out


@pytest.fixture(scope="session")
def engine(artifact_dir) -> PricingEngine:
    return PricingEngine(load_artifacts(artifact_dir))


@pytest.fixture
def make_client(artifact_dir, tmp_path):
    """Factory: TestClient on a private copy of the artifacts and a fresh DB."""
    clients = []

    def _make(api_key: str | None = None, adaptive: bool = True, art: Path | None = None) -> TestClient:
        from bondcal.api.app import create_app

        art_copy = tmp_path / f"art{len(clients)}"
        if art is None:
            shutil.copytree(artifact_dir, art_copy)
        else:
            art_copy = art
        reports = tmp_path / "reports"
        reports.mkdir(exist_ok=True)
        settings = Settings(
            artifact_dir=art_copy,
            db_path=tmp_path / f"db{len(clients)}.sqlite",
            reports_dir=reports,
            api_key=api_key,
            adaptive_conformal=adaptive,
            log_level="WARNING",
        )
        client = TestClient(create_app(settings))
        client.__enter__()
        clients.append(client)
        return client

    yield _make
    for c in clients:
        c.__exit__(None, None, None)


SAMPLE_REQUEST = {
    "bond": {"bond_id": "BOND-0412", "current_coupon": 6.75, "time_to_maturity": 7.4, "is_callable": False},
    "trade": {"trade_size": 250000, "trade_type": "customer_buy", "reporting_delay": 15.0},
    "reference": {"curve_based_price": 98.20},
    "history": [
        {
            "seconds_ago": 86400,
            "price": 98.55,
            "size": 100000,
            "trade_type": "customer_sell",
            "curve_based_price": 98.05,
        },
        {
            "seconds_ago": 432000,
            "price": 98.90,
            "size": 500000,
            "trade_type": "dealer",
            "curve_based_price": 98.40,
        },
    ],
    "levels": [0.8, 0.95],
}
