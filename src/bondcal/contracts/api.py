"""HTTP request/response contracts (BLUEPRINT section 6). One source of truth."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from bondcal.contracts.rows import N_HIST

SUPPORTED_LEVELS = (0.8, 0.95)
TradeType = Literal["customer_buy", "customer_sell", "dealer"]
Price = Field(gt=0, le=300)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Bond(_Strict):
    bond_id: str | None = Field(default=None, max_length=64)
    current_coupon: float = Field(ge=0, le=30)
    time_to_maturity: float = Field(gt=0, le=100)
    is_callable: bool = False


class Trade(_Strict):
    trade_size: float = Field(gt=0, le=1e10)
    trade_type: TradeType
    reporting_delay: float = Field(default=0.0, ge=0, le=1e7)


class Reference(_Strict):
    curve_based_price: float = Price


class HistoryItem(_Strict):
    seconds_ago: float = Field(ge=0, le=1e10)
    price: float = Price
    size: float = Field(gt=0, le=1e10)
    trade_type: TradeType
    curve_based_price: float = Price


class PriceRequest(_Strict):
    bond: Bond
    trade: Trade
    reference: Reference
    history: list[HistoryItem] = Field(default_factory=list, max_length=N_HIST)
    levels: list[float] = Field(default_factory=lambda: list(SUPPORTED_LEVELS), min_length=1)

    @field_validator("levels")
    @classmethod
    def _levels_supported(cls, v: list[float]) -> list[float]:
        bad = [x for x in v if x not in SUPPORTED_LEVELS]
        if bad:
            raise ValueError(f"levels must be a subset of {list(SUPPORTED_LEVELS)}")
        return sorted(set(v))

    @field_validator("history")
    @classmethod
    def _history_sorted_unique(cls, v: list[HistoryItem]) -> list[HistoryItem]:
        """Server sorts by seconds_ago; duplicates are rejected (order must be strict)."""
        hist = sorted(v, key=lambda h: h.seconds_ago)
        ages = [h.seconds_ago for h in hist]
        if len(set(ages)) != len(ages):
            raise ValueError("history must be strictly increasing in seconds_ago (duplicates found)")
        return hist


class Interval(BaseModel):
    level: float
    lower: float
    upper: float


class Calibration(BaseModel):
    method: str = "mondrian_cqr"
    adaptive: bool
    alpha_t: dict[str, float]


class Flags(BaseModel):
    ood: bool
    ood_features: list[str]
    abstained: bool
    abstain_reason: str | None
    crossing_fixed: bool
    tier_merged: bool


class Contribution(BaseModel):
    name: str
    contribution: float
    value: float | None = None  # feature value; None = missing (missingness can carry attribution)


class Explanation(BaseModel):
    reference_price: float
    predicted_residual: float | None
    top_features: list[Contribution]


class PriceResponse(BaseModel):
    request_id: str
    model_version: str
    point_price: float | None
    intervals: list[Interval] | None
    liquidity_tier: Literal["T0", "T1", "T2", "T3"]
    calibration: Calibration
    flags: Flags
    explanation: Explanation
    latency_ms: float


class BatchRequest(BaseModel):
    """Items are validated one by one so that one bad item never fails the batch."""

    model_config = ConfigDict(extra="forbid")
    items: list[dict[str, Any]]


class BatchItem(BaseModel):
    index: int
    ok: bool
    result: PriceResponse | None = None
    error: dict[str, Any] | None = None


class BatchResponse(BaseModel):
    results: list[BatchItem]


class ObservationRequest(_Strict):
    request_id: str = Field(min_length=1, max_length=64)
    realized_price: float = Price


class ObservationResponse(BaseModel):
    covered: dict[str, bool]
    abs_error: float
    rolling_coverage: dict[str, dict[str, float | int]]
