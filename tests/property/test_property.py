"""Hypothesis: random valid requests keep the output invariants; random invalid -> 422, never 500."""

from __future__ import annotations

import json

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from bondcal.contracts.api import PriceRequest

TT = st.sampled_from(["customer_buy", "customer_sell", "dealer"])
price = st.floats(min_value=20, max_value=200, allow_nan=False)


@st.composite
def valid_request(draw):
    n = draw(st.integers(0, 10))
    ages = sorted(draw(st.lists(st.floats(1, 1e8, allow_nan=False), min_size=n, max_size=n, unique=True)))
    ref = draw(price)
    return {
        "bond": {
            "current_coupon": draw(st.floats(0, 30)),
            "time_to_maturity": draw(st.floats(0.01, 100)),
            "is_callable": draw(st.booleans()),
        },
        "trade": {
            "trade_size": draw(st.floats(1, 1e9)),
            "trade_type": draw(TT),
            "reporting_delay": draw(st.floats(0, 1e5)),
        },
        "reference": {"curve_based_price": ref},
        "history": [
            {
                "seconds_ago": a,
                "price": draw(price),
                "size": draw(st.floats(1, 1e9)),
                "trade_type": draw(TT),
                "curve_based_price": draw(price),
            }
            for a in ages
        ],
    }


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(body=valid_request())
def test_valid_requests_hold_invariants(engine, body):
    out = engine.price_requests([PriceRequest.model_validate(body)])[0]
    f = out["flags"]
    if f["abstained"]:
        assert f["abstain_reason"] in {
            "nonfinite_output",
            "insufficient_calibration",
            "invalid_after_postprocess",
        }
        assert out["point_price"] is None and out["intervals"] is None
        return
    i80, i95 = out["intervals"]
    p = out["point_price"]
    assert 0 < i95["lower"] <= i80["lower"] <= p <= i80["upper"] <= i95["upper"]


junk = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats() | st.text(max_size=5),
    lambda c: st.lists(c, max_size=3) | st.dictionaries(st.text(max_size=8), c, max_size=4),
    max_leaves=10,
)


@pytest.fixture(scope="module")
def client(artifact_dir, tmp_path_factory):
    from fastapi.testclient import TestClient

    from bondcal.api.app import create_app
    from bondcal.config import Settings

    tmp = tmp_path_factory.mktemp("prop")
    with TestClient(
        create_app(Settings(artifact_dir=artifact_dir, db_path=tmp / "db.sqlite", log_level="ERROR"))
    ) as c:
        yield c


@settings(max_examples=150, deadline=None)
@given(body=junk)
def test_garbage_is_never_500(client, body):
    r = client.post(
        "/v1/price", content=json.dumps(body, allow_nan=True), headers={"content-type": "application/json"}
    )
    assert r.status_code == 422
    assert r.headers["content-type"].startswith("application/problem+json")


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    body=valid_request(),
    field=st.sampled_from(["current_coupon", "time_to_maturity"]),
    bad=st.sampled_from([float("nan"), float("inf"), -1e9, 1e12]),
)
def test_corrupted_valid_request_is_422(client, body, field, bad):
    body["bond"][field] = bad
    r = client.post(
        "/v1/price", content=json.dumps(body, allow_nan=True), headers={"content-type": "application/json"}
    )
    assert r.status_code == 422
    assert any(e["loc"][:2] == ["bond", field] for e in r.json()["errors"])
