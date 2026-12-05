import copy
import json

import pytest

from tests.conftest import SAMPLE_REQUEST


def test_health_ready_and_request_id(make_client):
    c = make_client()
    assert c.get("/health").json() == {"status": "ok"}
    r = c.get("/ready")
    assert r.status_code == 200 and r.json()["status"] == "ready"
    assert len(r.headers["x-request-id"]) == 36


def test_price_contract(make_client):
    c = make_client()
    r = c.post("/v1/price", json=SAMPLE_REQUEST)
    assert r.status_code == 200
    b = r.json()
    assert b["request_id"] == r.headers["x-request-id"]
    assert [i["level"] for i in b["intervals"]] == [0.8, 0.95]
    assert b["liquidity_tier"] in {"T1", "T2", "T3"}
    assert b["calibration"]["method"] == "mondrian_cqr" and b["calibration"]["adaptive"] is True
    assert set(b["flags"]) == {
        "ood",
        "ood_features",
        "abstained",
        "abstain_reason",
        "crossing_fixed",
        "tier_merged",
    }
    assert len(b["explanation"]["top_features"]) == 3
    assert (
        abs(b["explanation"]["reference_price"] + b["explanation"]["predicted_residual"] - b["point_price"])
        < 1e-5
    )


def test_levels_subset_and_unsupported(make_client):
    c = make_client()
    r = c.post("/v1/price", json={**SAMPLE_REQUEST, "levels": [0.95]})
    assert [i["level"] for i in r.json()["intervals"]] == [0.95]
    assert c.post("/v1/price", json={**SAMPLE_REQUEST, "levels": [0.9]}).status_code == 422


def test_validation_problem_json(make_client):
    c = make_client()
    req = copy.deepcopy(SAMPLE_REQUEST)
    req["bond"]["time_to_maturity"] = 0
    req["history"] = req["history"] * 6  # 12 items > 10
    req["extra"] = 1
    r = c.post("/v1/price", json=req)
    assert r.status_code == 422
    assert r.headers["content-type"].startswith("application/problem+json")
    body = r.json()
    assert body["type"] == "https://bondcal/errors/validation" and body["request_id"]
    locs = [tuple(e["loc"]) for e in body["errors"]]
    assert ("bond", "time_to_maturity") in locs and ("extra",) in locs and ("history",) in locs


def test_tied_history_timestamps_are_accepted(make_client):
    tied = copy.deepcopy(SAMPLE_REQUEST)
    tied["history"][1]["seconds_ago"] = tied["history"][0]["seconds_ago"]
    r = make_client().post("/v1/price", json=tied)
    assert r.status_code == 200 and r.json()["point_price"] is not None


def test_history_is_sorted_server_side(make_client):
    c = make_client(adaptive=False)
    rev = copy.deepcopy(SAMPLE_REQUEST)
    rev["history"] = rev["history"][::-1]
    a, b = c.post("/v1/price", json=SAMPLE_REQUEST).json(), c.post("/v1/price", json=rev).json()
    assert a["point_price"] == b["point_price"]


def test_batch_per_item_errors_and_order(make_client):
    c = make_client(adaptive=False)
    bad = copy.deepcopy(SAMPLE_REQUEST)
    bad["trade"]["trade_size"] = -1
    r = c.post("/v1/price/batch", json={"items": [SAMPLE_REQUEST, bad, SAMPLE_REQUEST]})
    assert r.status_code == 200
    res = r.json()["results"]
    assert [x["ok"] for x in res] == [True, False, True]
    assert res[1]["error"]["status"] == 422
    single = c.post("/v1/price", json=SAMPLE_REQUEST).json()
    assert res[0]["result"]["point_price"] == single["point_price"]
    assert res[0]["result"]["request_id"] != res[2]["result"]["request_id"]


def test_batch_too_large_is_413(make_client):
    c = make_client()
    assert c.post("/v1/price/batch", json={"items": [{}] * 1001}).status_code == 413


def test_body_limit_413(make_client):
    c = make_client()
    r = c.post(
        "/v1/price", content=b"x" * (2 * 1024 * 1024 + 1), headers={"content-type": "application/json"}
    )
    assert r.status_code == 413 and "x-request-id" in r.headers


def test_observation_flow_updates_coverage_and_aci(make_client):
    c = make_client()
    q = c.post("/v1/price", json=SAMPLE_REQUEST).json()
    lo95 = q["intervals"][1]["lower"]
    r = c.post("/v1/observations", json={"request_id": q["request_id"], "realized_price": lo95 - 5})
    assert r.status_code == 201
    body = r.json()
    assert body["covered"] == {"0.8": False, "0.95": False}
    tier = q["liquidity_tier"]
    assert body["rolling_coverage"][tier]["n"] == 1
    mon = c.get("/v1/monitoring/coverage").json()
    assert mon["tiers"][tier]["alpha_t"]["0.95"] < 0.05  # a miss shrinks alpha_t (wider intervals)
    assert mon["tiers"][tier]["n_updates"]["0.95"] == 1
    dup = c.post("/v1/observations", json={"request_id": q["request_id"], "realized_price": 99.0})
    assert dup.status_code == 409
    unknown = c.post("/v1/observations", json={"request_id": "nope", "realized_price": 99.0})
    assert unknown.status_code == 404


def test_aci_state_persists_across_restart(make_client, tmp_path):
    c = make_client()
    q = c.post("/v1/price", json=SAMPLE_REQUEST).json()
    c.post("/v1/observations", json={"request_id": q["request_id"], "realized_price": 1.0})
    alpha = c.get("/v1/monitoring/coverage").json()["tiers"][q["liquidity_tier"]]["alpha_t"]["0.95"]
    from fastapi.testclient import TestClient

    from bondcal.api.app import create_app

    settings = c.app.state.services.settings
    with TestClient(create_app(settings)) as c2:
        again = c2.get("/v1/monitoring/coverage").json()["tiers"][q["liquidity_tier"]]["alpha_t"]["0.95"]
    assert again == alpha


def test_models_current_and_reports(make_client):
    c = make_client()
    card = c.get("/v1/models/current").json()
    assert len(card["model_version"]) == 12 and len(card["tier_cuts"]) == 2
    assert card["data_source"] == "synthetic"  # the UI labels synthetic vs real-data models
    assert c.get("/v1/models/current/reports/missing.png").status_code == 404
    assert c.get("/v1/models/current/reports/..%2Fsecret").status_code == 404


def test_report_plots_only_for_the_loaded_model(make_client, tmp_path):
    c = make_client()
    version = c.get("/v1/models/current").json()["model_version"]
    reports = tmp_path / "reports"
    (reports / "drift.png").write_bytes(b"png")
    (reports / "metrics.json").write_text('{"model_version": "someothermod"}', encoding="utf-8")
    assert c.get("/v1/models/current/reports/drift.png").status_code == 404  # stale plots hidden
    (reports / "metrics.json").write_text(f'{{"model_version": "{version}"}}', encoding="utf-8")
    assert c.get("/v1/models/current/reports/drift.png").status_code == 200


def test_api_key(make_client):
    c = make_client(api_key="s3cret")
    assert c.post("/v1/price", json=SAMPLE_REQUEST).status_code == 401
    assert c.post("/v1/price", json=SAMPLE_REQUEST, headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.post("/v1/price", json=SAMPLE_REQUEST, headers={"X-API-Key": "s3cret"}).status_code == 200
    assert c.get("/health").status_code == 200 and c.get("/ready").status_code == 200


def test_ui_and_docs_served(make_client):
    c = make_client()
    assert c.get("/").status_code == 200
    assert c.get("/docs").status_code == 200
    assert "/v1/price" in json.dumps(c.get("/openapi.json").json())


def test_batch_non_object_items_fail_alone(make_client):
    r = make_client().post("/v1/price/batch", json={"items": [SAMPLE_REQUEST, None, 5]})
    assert r.status_code == 200
    assert [x["ok"] for x in r.json()["results"]] == [True, False, False]


def test_calibration_abstention_still_feeds_aci(make_client):
    """alpha_t below 1/(n+1) -> infinite interval -> abstain. The realised trade must still reach
    ACI (an infinite interval covers), or the tier would abstain forever."""
    c = make_client()
    aci = c.app.state.services.aci
    t0 = {**SAMPLE_REQUEST, "history": []}
    aci.set("T0", 0.95, 1e-4, 0)
    q = c.post("/v1/price", json=t0).json()
    assert q["liquidity_tier"] == "T0" and q["flags"]["abstain_reason"] == "insufficient_calibration"
    assert set(q["calibration"]["alpha_t"]) == {"0.8", "0.95"}
    r = c.post("/v1/observations", json={"request_id": q["request_id"], "realized_price": 99.0})
    assert r.status_code == 201 and r.json()["covered"]["0.95"] is True
    assert aci.get("T0", 0.95) > 1e-4


def test_price_explain_can_be_skipped(make_client):
    c = make_client(adaptive=False)
    full, fast = (
        c.post("/v1/price", json=SAMPLE_REQUEST).json(),
        c.post("/v1/price?explain=false", json=SAMPLE_REQUEST).json(),
    )
    assert len(full["explanation"]["top_features"]) == 3 and fast["explanation"]["top_features"] == []
    assert fast["point_price"] == full["point_price"]


def test_price_reports_evidence_and_fixed_income_view(make_client):
    body = make_client(adaptive=False).post("/v1/price", json=SAMPLE_REQUEST).json()
    conf, ex = body["confidence"], body["explanation"]
    assert conf["evidence"] in {"strong", "moderate", "weak"}
    assert 0.0 <= conf["width_percentile"] <= 100.0
    assert conf["history_trades"] == len(SAMPLE_REQUEST["history"])
    assert conf["seconds_since_last_trade"] == pytest.approx(
        min(h["seconds_ago"] for h in SAMPLE_REQUEST["history"]), rel=1e-4
    )
    # price above the curve <=> yield below the curve's yield (negative spread), and DV01 > 0
    rich = body["point_price"] > ex["reference_price"]
    assert (ex["spread_vs_curve_bp"] < 0) == rich and ex["dv01"] > 0
    assert ex["fair_yield_pct"] == pytest.approx(
        ex["reference_yield_pct"] + ex["spread_vs_curve_bp"] / 100, abs=1e-3
    )
