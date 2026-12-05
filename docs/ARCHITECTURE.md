# Architecture

bondcal is a modular monolith: one Python package with two entry points that share
`pricing.engine`:

- the `bondcal` CLI runs the offline pipeline;
- `uvicorn bondcal.api.app:app` (also started by `bondcal serve`) runs the online service.

## Components

```mermaid
flowchart TB
  contracts["contracts: Pydantic API models + canonical row schema"]
  data["data: synthetic, kaggle_loader, validate, splits"]
  features["features: builder (pure), tiers, names"]
  models["models: baselines, quantile_gbm"]
  conformal["conformal: cqr, mondrian, aci"]
  pricing["pricing: engine, postprocess, ood, explain"]
  evaluation["evaluation: metrics, plots, report"]
  registry["registry: artifacts (sha256, no pickle)"]
  storage["storage: db, repositories, migrations"]
  api["api: app, routes_*, problem, middleware, security, deps"]
  pipeline["pipeline.py: train + calibrate"]
  cli["cli.py"]
  data --> features --> models --> conformal --> registry
  pipeline --> features & models & conformal & registry
  pricing --> features & models & registry
  evaluation --> pricing
  api --> pricing & storage & conformal
  cli --> data & pipeline & evaluation & registry
  contracts -.-> api & data & pricing
```

Boundaries:
- `api` never imports `lightgbm`. Only `models`, `pricing` and `registry` do.
- Feature names live only in `features/names.py`.
- `features.builder.build_features(df, tau)` is the single feature function. Both the training
  path and the API path call it. The API first maps a request to a canonical row with
  `pricing.engine.request_to_row`.

| Module | In → out | Notes |
|---|---|---|
| `data.synthetic` | config → DataFrame | Seeded DGP. Hidden `ts` and `fair_price` columns |
| `data.validate` | df → (valid, rejects) | Ranges, trade types, contiguous ordered history |
| `data.splits` | df → train/calib/test | Bond-grouped. Deterministic for a seed |
| `features.builder` | df, τ → float32 X | Pure. NaN for missing, never inf |
| `features.tiers` | X → T0..T3 | Cut points fitted on train |
| `models.quantile_gbm` | X, y → 5 boosters | Early stopping on a bond-grouped internal split |
| `conformal.mondrian` | quantile pairs, y, cells → sorted normalized scores per (level, group) | Cells: tier × raw-width decile + OOD; merges small cells |
| `conformal.aci` | covered → α_t | Thread-safe state |
| `pricing.engine` | frame / requests → outputs | Vectorised. One predict call per booster |
| `registry.artifacts` | boosters, calibrator, card ↔ files | Verifies sha256 at load |
| `storage` | SQL | Parametrised. One connection behind a lock. WAL |
| `evaluation.report` | engine, test → metrics, plots, invariants | Also runs the drift study |

## Data flow for one quote

```mermaid
flowchart TD
  A["JSON request"] --> B["Pydantic strict validation (extra=forbid, finite, ranges, history sorted + unique)"]
  B -- invalid --> X["422 problem+json with field locations"]
  B --> C["request_to_row: canonical row, history padded to 10"]
  C --> D["build_features (same function as training)"]
  D --> E["tier T0..T3, OOD check vs train ranges"]
  E --> F["5 quantile boosters on the residual"]
  F --> G["sort quantiles (crossing_fixed); point = reference + q50"]
  G --> H["cell = tier x raw-width decile, or OOD; widen by Q_g(alpha) x raw width (static or ACI alpha_t)"]
  H --> I["contain point, nest 80 in 95 (widen-only)"]
  I --> J{"guards: finite, > 0, ordered?"}
  J -- no --> Y["abstained=true + reason, HTTP 200"]
  J -- yes --> K["evidence grade, yield / spread / duration / DV01, TreeSHAP top-3 (median booster)"]
  K --> L["audit row to SQLite (best effort)"] --> M["PriceResponse"]
```

## Price, then feed back the realised trade

```mermaid
sequenceDiagram
  participant C as Client/UI
  participant A as FastAPI
  participant P as PricingEngine
  participant D as SQLite
  participant M as ACIState
  C->>A: POST /v1/price
  A->>P: price_requests([req], alpha_fn=M.get)
  P-->>A: point, intervals, tier, flags, explanation
  A->>D: INSERT price_requests (CHECK enforces ordering)
  A-->>C: 200 (request_id = X-Request-ID)
  C->>A: POST /v1/observations {request_id, realized_price}
  A->>D: lookup request, INSERT observation (covered_80, covered_95)
  A->>M: alpha_t += gamma * (alpha - err)
  A->>D: UPSERT calibration_state
  A-->>C: 201 {covered, abs_error, rolling_coverage}
```

## Maths

- **Target:** y = trade_price − curve_based_price. The point price is reference + q̂₀.₅.
- **Normalized conformity score** (D38) on calibration bonds:
  s_i = max(q̂_lo(x_i) − y_i, y_i − q̂_hi(x_i)) / w_i, with w_i = max(q̂_hi(x_i) − q̂_lo(x_i), 0.02).
  80% uses (q.10, q.90) and 95% uses (q.025, q.975). The floor is a fixed constant, so s is a
  fixed function of (x, y) and split-conformal validity is unchanged.
- **Cells** (D41, D42): liquidity tier × decile of the raw 80% width w (decile edges fitted on the
  calibration rows), plus one cell for rows with any feature outside its training range (OOD).
  Every cell is decided from x alone, so the guarantee holds within each cell.
- **Per-cell quantile:** Q_g = s_(k) with k = ⌈(n_g + 1)(1 − α)⌉ (with a 1e-9 float guard).
  When k > n_g, Q_g = +∞ and the engine abstains with `insufficient_calibration`.
- **Interval:** [ref + q̂_lo − Q_g·w, ref + q̂_hi + Q_g·w], then widened to contain the point,
  then nested. Every post-processing step only widens, so the conformal guarantee
  P(y ∈ C) ≥ 1 − α (exchangeability of bonds within a cell) is kept.
- **Small cells:** merge order T1 – T2 – T3 – T0 (width bins in order within each tier), then
  OOD. A group with fewer than max(200, ⌈1/α⌉) rows merges with its smaller neighbour.
  Artifacts from before D41/D42 load with their tier (or tier + OOD) cells.
- **Evidence grade** (D39): percentile of the calibrated 80% width among the calibration rows;
  ≤ 50 strong, ≤ 90 moderate, else weak; OOD caps it at weak. Descriptive, not a probability.
- **Yield view:** semiannual bullet yield-to-maturity from (price % of par, coupon, maturity) by
  vectorised Newton steps (yield bounded to [0.01%, 100%], else null). The annuity formula uses
  n = 2 × maturity periods, possibly fractional: no stub period, no accrued interest, no call
  option. Modified duration D is taken at the curve price; DV01 = D × fair price / 10,000 per
  100 par; spread vs curve = fair yield − curve yield, in bp.
- **ACI:** α_{t+1} = clip(α_t + γ(α − err_t), 1e-4, 0.999), per (tier, level), applied to the
  row's cell. Q_g(α_t) is an O(1) index into the stored sorted scores.

## Storage

The schema is in `src/bondcal/storage/migrations/0001_init.sql` (BLUEPRINT §5). It has four
tables: `model_versions` (a unique partial index allows one active model), `price_requests`
(a `CHECK` enforces the interval ordering), `observations`, and `calibration_state`. Migrations
are numbered `.sql` files. Each runs atomically and is recorded in `schema_migrations`.

## Failure handling

| Failure | Behaviour |
|---|---|
| Missing or tampered artifacts | `/ready` 503, `/v1/*` 503 problem+json, `/health` 200 |
| Invalid input | 422 problem+json with field locations. A bad batch item fails alone |
| Batch over 1,000 items / body over 2 MB | 413 |
| Calibration too small, or non-finite or invalid output | 200 with `abstained=true` and a reason |
| Audit DB write fails | Logged warning. The quote is still returned (quote beats audit) |
| Unhandled exception | 500 problem+json, with request id |

## Scaling path

- Inference is stateless apart from ACI, at O(1) per row. Scale horizontally behind a load
  balancer.
- At that point, move the audit log and ACI state to Postgres. The repository layer is the only
  change, and the SQL is portable.
- Training on 10× data still fits on one machine with LightGBM histograms.
