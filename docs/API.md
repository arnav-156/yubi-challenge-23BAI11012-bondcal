# API (`/v1`)

Interactive OpenAPI is served at `/docs`, and the schema at `/openapi.json`. Contracts live in
`src/bondcal/contracts/api.py`.

## Conventions

- The API accepts and returns JSON. Errors use RFC 9457 `application/problem+json`:
  `{type, title, status, detail, request_id, errors?: [{loc, msg}]}`.
- Every response carries an `X-Request-ID` header (uuid4). For `/v1/price`, the returned
  `request_id` equals this header.
- When `BONDCAL_API_KEY` is set, every `/v1/*` call needs an `X-API-Key` header (compared in
  constant time; 401 otherwise). `/health`, `/ready`, `/` and `/docs` stay open.
- Limits: request body ≤ 2 MB (413) and batch ≤ 1,000 items (413).

| Method | Path | Success | Errors |
|---|---|---|---|
| GET | `/health` | 200 `{status: "ok"}` | — |
| GET | `/ready` | 200 `{status: "ready", model_version}` | 503 (model missing or tampered, DB down) |
| POST | `/v1/price[?explain=false]` | 200 PriceResponse | 401, 413, 422, 503 |
| POST | `/v1/price/batch[?explain=true]` | 200 `{results: [{index, ok, result \| error}]}` | 401, 413, 422 |
| POST | `/v1/observations` | 201 | 404 unknown request_id, 409 duplicate or unpriced (nonfinite/invalid) request, 422 |
| GET | `/v1/monitoring/coverage` | 200 | 503 |
| GET | `/v1/models/current` | 200 model card, including `data_source` (`kaggle` or `synthetic`) | 503 |
| GET | `/v1/models/current/reports/{name}` | 200 image/png | 404 (unknown, missing, or made for another model version) |

## `POST /v1/price`

```json
{
  "bond": {"bond_id": "BOND-0412", "current_coupon": 6.75, "time_to_maturity": 7.4, "is_callable": false},
  "trade": {"trade_size": 250000, "trade_type": "customer_buy", "reporting_delay": 15.0},
  "reference": {"curve_based_price": 98.20},
  "history": [
    {"seconds_ago": 86400, "price": 98.55, "size": 100000, "trade_type": "customer_sell", "curve_based_price": 98.05},
    {"seconds_ago": 432000, "price": 98.90, "size": 500000, "trade_type": "dealer", "curve_based_price": 98.40}
  ],
  "levels": [0.8, 0.95]
}
```

Validation (strict types; extra fields are rejected; NaN and inf are rejected):

| Field | Rule |
|---|---|
| `current_coupon` | in [0, 30] |
| `time_to_maturity` | in (0, 100] |
| prices | in (0, 300] (% of par) |
| `trade_size`, history `size` | > 0 |
| `reporting_delay` | ≥ 0 |
| `trade_type` | one of `customer_buy`, `customer_sell`, `dealer` |
| `history` | ≤ 10 items, `seconds_ago` ≥ 0. The server sorts the items; ties are allowed and keep the client's order |
| `levels` | a subset of {0.8, 0.95} (default: both) |

Response 200:

```json
{
  "request_id": "0e39bf7a-…",
  "model_version": "f717e5772e7b",
  "point_price": 98.776499,
  "intervals": [{"level": 0.8, "lower": 98.250623, "upper": 99.170684}, {"level": 0.95, "lower": 97.786362, "upper": 99.659534}],
  "liquidity_tier": "T1",
  "calibration": {"method": "mondrian_cqr", "adaptive": true, "alpha_t": {"0.8": 0.2, "0.95": 0.05}},
  "flags": {"ood": false, "ood_features": [], "abstained": false, "abstain_reason": null, "crossing_fixed": false, "tier_merged": false},
  "confidence": {"evidence": "strong", "width_percentile": 26.5, "seconds_since_last_trade": 86400.0, "history_trades": 2, "same_type_history": false},
  "explanation": {"reference_price": 98.2, "reference_yield_pct": 7.0665, "fair_yield_pct": 6.9644, "spread_vs_curve_bp": -10.22, "modified_duration": 5.7264, "dv01": 0.056563, "predicted_residual": 0.576499, "top_features": [{"name": "res_1", "contribution": 0.795603, "value": 0.5}, {"name": "res_decay", "contribution": 0.303034, "value": 0.5}, {"name": "last_vs_ref", "contribution": 0.177928, "value": 0.35}]},
  "latency_ms": 11.0
}
```

- **`calibration.alpha_t`** lists every calibrated level, not only the requested ones. If any
  level's quantile is infinite (α_t < 1/(n+1)), the whole quote abstains with
  `insufficient_calibration`.
- **Abstained quotes** still return HTTP 200, with `point_price: null`, `intervals: null`,
  `flags.abstained: true` and an `abstain_reason`. The reason is one of `nonfinite_output`,
  `insufficient_calibration` or `invalid_after_postprocess`.
- **`flags.tier_merged`** is true when the quote's calibration cell (tier × width decile, D42)
  had fewer than 200 calibration rows and borrows rows from neighbouring cells.
- **`?explain=false`** skips TreeSHAP (`top_features: []`). TreeSHAP costs about 16 µs per tree:
  about 4 ms on the 250-tree sample model, and about 59 ms on the real-data model.
- **`top_features[].value`** is the feature's value; `null` means missing. A missing value can
  carry attribution, for example `res_1` on a bond with no history.
- **`confidence`** gives liquidity-aware diagnostics (D39):
  - `evidence` is `strong`, `moderate` or `weak`. It comes from the quote's calibrated 80% width
    ranked against the calibration set: up to the 50th percentile is strong, up to the 90th
    moderate, and beyond that weak. Any OOD feature caps it at weak. It is a descriptive label, not
    a probability; held-out error and coverage per grade are in MODEL_EVALUATION.md.
  - `width_percentile` is that rank (0–100). The other fields are the inputs that drive it:
    `seconds_since_last_trade`, `history_trades`, and `same_type_history` (whether a previous
    trade of the same type exists).
  - Abstained quotes have `evidence: null`.
- **Fixed-income view in `explanation`** (semiannual bullet-bond approximation; accrued interest
  and call options are ignored; `null` when no yield solves):
  - `reference_yield_pct`: the yield of the curve price.
  - `fair_yield_pct`: the yield of the point price.
  - `spread_vs_curve_bp`: their difference. Positive means the bond is cheap to the curve.
  - `modified_duration`, and `dv01`: the price change per 100 par for a 1 bp yield move.

## `POST /v1/price/batch`

- The body is `{"items": [PriceRequest, …]}`. Each item is validated on its own, so one bad item
  never fails the batch.
- The whole batch is priced in one vectorised pass.
- Attributions are off by default (TreeSHAP costs about 4 ms per item). Pass `?explain=true` to
  include them.
- Each item gets its own `request_id`, which can be used with `/v1/observations`.

## `POST /v1/observations`

- Request: `{"request_id": "…", "realized_price": 99.10}`.
- Response 201:
  `{"covered": {"0.8": true, "0.95": true}, "abs_error": 0.31, "rolling_coverage": {"T1": {"0.8": 0.81, "0.95": 0.952, "n": 412}}}`.
- The coverage check uses the full-precision point and bounds stored in the audit log.
- A quote that abstained with `insufficient_calibration` still accepts its observation. The audit
  log keeps its point and its infinite bounds, an infinite interval counts as covered, and ACI
  α_t climbs back. Without this a tier could stay abstained forever. A quote abstained for
  `nonfinite_output` or `invalid_after_postprocess` returns 409.
- When the request's model is still active, it updates ACI α_t for the request's tier, for both
  levels, and persists it.
- Coverage outside the binomial 3σ band over a full window (`BONDCAL_COVERAGE_WINDOW`, default
  500) logs a WARNING.

## `GET /v1/monitoring/coverage`

Returns, per tier: `n`, rolling `coverage` per level, the acceptance `band`, `alert` flags, and
the current `alpha_t` and `n_updates`. It also returns `model_version`, `window`, `adaptive` and
`gamma`.

## CLI (evaluator path)

- `bondcal run-all [--profile sample|full|file.toml] [--data csv] [--reports dir] [--artifacts dir]`
  - Writes `reports/metrics.json`, `invariants.json`, `run_info.json` and the PNGs.
  - Exits ≠ 0 if a runtime invariant fails.
- `bondcal predict --input in.csv --output preds.csv`
  - Adds `point_price, lower_80, upper_80, lower_95, upper_95, tier, ood, abstained`.
  - Prints wMAE and coverage when `trade_price` is present.
- `bondcal generate --output file.csv [--hide]` writes synthetic data in the canonical schema.
- `bondcal serve [--host --port]` starts the API.
- `bondcal db-prune [--days N]` applies the `input_json` retention policy.
