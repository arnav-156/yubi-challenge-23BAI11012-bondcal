"""Latency benchmark: model-only (engine) and end-to-end HTTP (TestClient, in-process).

Usage: uv run python scripts/bench_latency.py   (after `bondcal run-all`). Writes reports/latency.json.
Real-data model: BONDCAL_ARTIFACT_DIR=artifacts_kaggle BONDCAL_BENCH_KAGGLE=1 (writes
reports/kaggle/full/latency.json; requests come from the Kaggle test split).
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from bondcal.config import Settings
from bondcal.contracts.api import PriceRequest
from bondcal.data.kaggle_loader import load_kaggle
from bondcal.data.splits import bond_grouped_split
from bondcal.data.synthetic import generate
from bondcal.data.validate import validate_frame
from bondcal.pricing.engine import PricingEngine, row_to_request_dict
from bondcal.registry.artifacts import load_artifacts


def pct(xs: list[float]) -> dict[str, float]:
    a = np.asarray(xs)
    return {f"p{p}": round(float(np.percentile(a, p)), 3) for p in (50, 95, 99)}


def timed(fn, *args) -> float:
    t = time.perf_counter()
    fn(*args)
    return (time.perf_counter() - t) * 1000


def main() -> None:
    art = Path(os.environ.get("BONDCAL_ARTIFACT_DIR", "artifacts"))
    if not (art / "card.json").exists():
        sys.exit("run `bondcal run-all` first")
    t0 = time.perf_counter()
    engine = PricingEngine(load_artifacts(art))
    load_ms = (time.perf_counter() - t0) * 1000

    kaggle = bool(os.environ.get("BONDCAL_BENCH_KAGGLE"))
    raw = load_kaggle("data/kaggle/processed/train.csv") if kaggle else generate()
    df, _ = validate_frame(raw, require_target=True)
    test = bond_grouped_split(df, (0.6, 0.2, 0.2), 42)[2]
    bodies = []
    for _, row in test.head(1500).iterrows():
        body = row_to_request_dict(row)
        try:
            PriceRequest.model_validate(body)
            bodies.append(body)
        except ValueError:
            pass  # tied history timestamps: valid rows, not valid API requests
    reqs = [PriceRequest.model_validate(b) for b in bodies[:1000]]

    for r in reqs[:50]:
        engine.price_requests([r])  # warm-up
    single = [timed(engine.price_requests, [r]) for r in reqs]
    single_fast = [timed(engine.price_requests, [r], None, False) for r in reqs]
    batch = statistics.median(timed(engine.price_requests, reqs, None, False) for _ in range(10))
    batch_shap = statistics.median(timed(engine.price_requests, reqs, None, True) for _ in range(3))
    frame = statistics.median(timed(engine.price_frame, test.head(1000)) for _ in range(10))

    from fastapi.testclient import TestClient

    from bondcal.api.app import create_app

    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(artifact_dir=art, db_path=Path(tmp) / "bench.db", log_level="WARNING")
        with TestClient(create_app(settings)) as client:

            def call(b: dict) -> float:
                t = time.perf_counter()
                assert client.post("/v1/price", json=b).status_code == 200
                return (time.perf_counter() - t) * 1000

            for b in bodies[:50]:
                call(b)
            http_seq = [call(b) for b in bodies[:500]]
            t = time.perf_counter()
            with ThreadPoolExecutor(8) as pool:
                http_conc = list(pool.map(call, bodies[:800]))
            rps = 800 / (time.perf_counter() - t)
            http_batch = []
            for _ in range(5):
                t = time.perf_counter()
                r = client.post("/v1/price/batch", json={"items": bodies[:1000]})
                assert r.status_code == 200 and all(x["ok"] for x in r.json()["results"])
                http_batch.append((time.perf_counter() - t) * 1000)

    out = {
        "cpu_count": os.cpu_count(),
        "model_load_and_verify_ms": round(load_ms, 1),
        "trees_per_booster": [b.current_iteration() for b in engine.art.boosters],
        "engine_single_request_ms": pct(single),
        "engine_single_request_explain_false_ms": pct(single_fast),
        "engine_batch_1000_requests_ms": round(batch, 1),
        "engine_batch_1000_requests_with_shap_ms": round(batch_shap, 1),
        "engine_frame_1000_rows_no_shap_ms": round(frame, 1),
        "http_single_sequential_ms": pct(http_seq),
        "http_concurrency_8_ms": pct(http_conc),
        "http_concurrency_8_rps": round(rps, 1),
        "http_batch_1000_ms": round(statistics.median(http_batch), 1),
        "note": "in-process TestClient, no network; HTTP single includes validation, TreeSHAP, SQLite audit",
    }
    print(json.dumps(out, indent=2))
    dest = Path("reports/kaggle/full/latency.json" if kaggle else "reports/latency.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
