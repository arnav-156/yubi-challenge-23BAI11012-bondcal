# BLUEPRINT — Problem 2: Illiquid Bond Valuation & Uncertainty Calibration

**Project codename:** `bondcal` · **Repo:** `yubi-challenge-arnav/` · **Hard cutoff:** Sun 06-Dec-2026, 17:00 IST (internal freeze 16:15)
**Status:** implementation-ready plan. No code yet. Versions below were installed together and smoke-tested on 05-Dec-2026.

> **How to use this file:** put it at `docs/BLUEPRINT.md`. Give your coding agent one milestone (§10) at a time, plus the contracts (§6) and module boundaries (§7). The agent must not add dependencies or change the contracts without updating the Decision Log (§13.D).

---

## 1. Scope

### 1.1 Problem
Most fixed-income instruments trade rarely. In India, almost all corporate bond issuance is private placement and the secondary market is thin. A desk or platform (for example Aspero) still has to quote a fair price for bonds that haven't traded recently, and it has to say how confident it is in that price. Point estimates alone are dangerous: a quote can look precise and be badly wrong.

### 1.2 Users and use cases
| User | Use case |
|---|---|
| Fixed-income desk / platform pricing engine | Price a bond on demand. Get a fair value plus an interval with a guaranteed hit rate. |
| Risk / valuation team | Batch-value a book. See which positions have wide intervals (illiquidity risk). |
| ML / platform engineer | Monitor live coverage. Detect drift and recalibrate. |
| Evaluator | `make run` → full pipeline on sample data → metrics and invariant report in under 3 minutes. |

### 1.3 Solution in one line
A residual gradient-boosting price model on top of a reference price, wrapped in **Mondrian (per-liquidity-tier) Conformalized Quantile Regression** with **adaptive online calibration**. It is served by a typed API that returns a point price, nested 80%/95% intervals, a liquidity tier, out-of-distribution (OOD) and abstain flags, and per-prediction feature attributions.

### 1.4 What makes it different
| Obvious approach | Ours |
|---|---|
| XGBoost point price ± residual std or bootstrap | Distribution-free, finite-sample coverage guarantee, held **separately for each liquidity tier** |
| Predict raw price | Predict the **residual over a reference price**. The model learns what the reference misses, so it generalises across bonds. |
| Static calibration | **Adaptive Conformal Inference (ACI)** keeps coverage on target under drift; live coverage monitor fed by realised trades |
| Always answers | **Abstains or flags** when inputs are OOD or a tier has too little calibration data |
| Black box | Per-prediction TreeSHAP attributions (LightGBM `pred_contrib`) |

### 1.5 Inputs and outputs
- **Input (per bond):** static data (coupon, time to maturity, callable); trade context (size, side/type, reporting delay); reference price (`curve_based_price`); up to 10 previous trades (time since, price, size, type, reference price at the time). Optional term sheet for the yield output.
- **Output:** `point_price`, `intervals[{level, lower, upper}]`, `liquidity_tier`, `flags{ood, ood_features, abstained, crossing_fixed}`, `explanation{reference_price, predicted_residual, top_features}`, `model_version`, `request_id`. Optional `yield_interval`.

### 1.6 Constraints and assumptions
- **C1** One-command run (build + run) on sample data in ≤ 3 minutes. **C2** Every dependency pinned (`uv.lock`). **C3** CPU only, no paid APIs, no network at runtime. **C4** About 23 working hours including sleep. One developer plus an AI coding agent.
- **A1** Kaggle *Benchmark Bond Trade Price Challenge* data is used locally for the **real** benchmark. Its licence probably forbids redistribution (verify on the rules page), so **the repo ships a seeded synthetic generator in the same schema** for the Docker run.
- **A2** Yubi's out-of-sample data will be tabular trade records. We publish the canonical schema and an adapter. Unknown columns are ignored; missing history is allowed (tier T0).
- **A3** The Kaggle data has no absolute timestamps. Real-data evaluation is therefore **grouped by bond** (bonds never seen in training). Time drift and ACI are shown on synthetic data, which has a time axis.

### 1.7 Requirements (MoSCoW)
**Must have**
1. Synthetic data generator (seeded, Kaggle schema, liquidity heterogeneity, regime shift) and a Kaggle loader.
2. Schema validation of every input row or request.
3. Feature builder (residual features, liquidity features) with a no-look-ahead guarantee.
4. Three baselines: last trade, reference price, reference + last residual.
5. LightGBM quantile models (q = 0.025, 0.10, 0.50, 0.90, 0.975).
6. Mondrian CQR calibration (tiers T0–T3), nested 80/95 intervals, quantile-crossing fix.
7. Evaluation report: wMAE / MAE by tier vs baselines; coverage, width and interval score by tier; calibration curve PNG; `metrics.json`.
8. CLI `bondcal run-all` and `bondcal predict --input csv`.
9. Invariant test suite (§11.2) and `make test`.
10. Dockerfile + `make run` within 3 minutes.
11. FastAPI: `/v1/price`, `/v1/price/batch`, `/v1/models/current`, `/health`, `/ready`.
12. README, SUBMISSION.md (≤ 800 words), AI audit log.

**Should have**
- ACI drift demo (static vs adaptive coverage plot).
- SQLite audit log, `/v1/observations`, `/v1/monitoring/coverage`.
- OOD flagging and TreeSHAP top features.
- Single-page UI.
- GitHub Actions CI.
- Latency benchmark script.

**Could have**
- Term-sheet yield interval (Actual/Actual cash-flow engine, QuantLib parity tests).
- Monotone constraints.
- Bond-level block-bootstrap confidence intervals on coverage.
- Hosted demo.

**Won't have (explicitly out of scope)**
Deep sequence models, LLMs, news/sentiment, Gaussian processes, auth beyond an optional API key, Postgres, Kafka/Redis, Kubernetes, streaming market data, model retraining via the API.

### 1.8 Non-functional requirements
| NFR | Target (to be **measured**, not claimed) |
|---|---|
| Coverage validity | Per tier and level: empirical coverage ≥ (1−α) − 3·√(α(1−α)/n_tier) on held-out bonds |
| Not over-conservative | Empirical coverage ≤ (1−α) + 0.03 |
| Point accuracy | Beats the best baseline on held-out bonds (report the actual numbers, including if it doesn't) |
| Latency (model, single) | p95 < 10 ms on 4 cores |
| Batch | 1,000 bonds < 250 ms |
| Reproducibility | Same seed → bitwise-identical metrics; lockfile; deterministic LightGBM (`deterministic=True`, fixed threads) |
| Run time | `make run` ≤ 3 min from clean clone (build + run) |

---

## 2. System architecture

### 2.1 Choice: modular monolith (one Python package, two entry points)
- **Why:** one developer and 24 hours. The workload is CPU-bound inference under 10 ms, with no independent scaling needs between components. A single process avoids network hops and serialisation. Module boundaries (§7) keep it splittable later: training can become a batch job and serving a stateless pod.
- **Rejected:**
  - Microservices: deployment and debugging overhead with zero benefit at this scale.
  - Event-driven / Kafka: no streaming input in scope.
  - Separate React frontend: needs a Node toolchain, slows the Docker build, adds no ML value.
- **Entry points:** `bondcal` CLI (offline pipeline: generate → train → calibrate → evaluate → report) and `uvicorn bondcal.api.app:app` (online serving). Both share the same `pricing.engine`.

### 2.2 High-level diagram
```mermaid
flowchart LR
  subgraph Offline["Offline pipeline (CLI: bondcal run-all)"]
    G["Synthetic generator / Kaggle loader"] --> V["Schema validation"]
    V --> F["Feature builder + liquidity tiers"]
    F --> T["Quantile LightGBM training"]
    T --> C["Mondrian CQR calibration"]
    C --> E["Evaluation + plots"]
    C --> R[("Artifact registry: model.txt, calib.npz, card.json")]
  end
  subgraph Online["Online service (FastAPI, single process)"]
    UI["Static UI (HTML + vanilla JS)"] --> API["REST API /v1"]
    API --> PE["Pricing engine"]
    PE --> R
    API --> DB[("SQLite: audit log, observations, ACI state")]
    API --> MON["Coverage monitor + ACI"]
    MON --> DB
  end
  Client["Desk system / evaluator / curl"] --> API
```

### 2.3 Component diagram
```mermaid
flowchart TB
  contracts["contracts: Pydantic models (API + data rows)"]
  data["data: synthetic.py, kaggle_loader.py, validate.py, splits.py"]
  features["features: builder.py, tiers.py"]
  models["models: baselines.py, quantile_gbm.py"]
  conformal["conformal: cqr.py, mondrian.py, aci.py"]
  pricing["pricing: engine.py, ood.py, explain.py, postprocess.py"]
  fi["fixed_income (could): daycount.py, cashflows.py, yields.py"]
  evaluation["evaluation: metrics.py, report.py, plots.py"]
  registry["registry: artifacts.py (save/load + sha256)"]
  storage["storage: db.py, migrations/, repositories.py"]
  api["api: app.py, routes_*.py, errors.py, security.py"]
  cli["cli.py"]
  data --> features --> models --> conformal --> registry
  pricing --> features
  pricing --> registry
  pricing --> fi
  evaluation --> pricing
  api --> pricing
  api --> storage
  api --> conformal
  cli --> data
  cli --> evaluation
  cli --> registry
  contracts -.-> api
  contracts -.-> data
```

### 2.4 Module contracts
| Module | Responsibility | In → Out | Depends on |
|---|---|---|---|
| `contracts` | One source of truth for request/response and row schemas | — | pydantic |
| `data.synthetic` | Seeded DGP: bonds, rate regimes, Poisson trades, heteroscedastic noise; writes Kaggle-schema parquet/CSV + hidden `fair_price` and `ts` | config → DataFrame | numpy, pandas |
| `data.kaggle_loader` | Read Kaggle `train.csv`, rename to canonical, type-cast | path → DataFrame | pandas |
| `data.validate` | Row-level checks (ranges, history ordering, NaN rules); returns valid df + rejects report | df → (df, rejects) | contracts |
| `data.splits` | Bond-grouped train/calib/test (60/20/20). Time split for synthetic drift. | df → 3 dfs | sklearn `GroupShuffleSplit` |
| `features.builder` | Residual and liquidity features from a row's **own** history only (pure function) | df/request → X (float32) | numpy |
| `features.tiers` | Fit tier cut-points on train; assign T0–T3 | X → tier ids | — |
| `models.baselines` | last_trade, reference, reference + decayed residual | X → ŷ | — |
| `models.quantile_gbm` | Train / predict 5 quantile boosters; save as LightGBM text | X, y → boosters | lightgbm |
| `conformal.cqr` | Conformity scores, finite-sample quantile | preds, y → q̂ | numpy |
| `conformal.mondrian` | Per-tier calibration, small-tier fallback | scores, tiers → table | cqr |
| `conformal.aci` | Online αₜ update per (tier, level) | errors → αₜ | — |
| `pricing.engine` | validate → features → tier → quantiles → sort → conformal widen → nest → OOD → explain | request → response | all above |
| `evaluation` | Metrics, calibration curve, drift plot, `metrics.json` | preds → report | matplotlib |
| `registry` | Write/read artifacts. Verifies sha256. **Never pickle.** | — | json, numpy |
| `storage` | SQLite access, parametrised SQL, migrations | — | sqlite3 (stdlib) |
| `api` | HTTP, auth, errors, request-ID middleware, static UI | HTTP → engine | fastapi |

### 2.5 Data flow
```mermaid
flowchart TD
  A["1. Input: JSON request or CSV rows"] --> B["2. Validate: Pydantic strict types + range rules"]
  B -- invalid --> X["422 problem+json / rejects.csv"]
  B --> C["3. Canonicalise: sort history by seconds_ago, pad to 10"]
  C --> D["4. Features: residual_k = price_k - ref_k, decayed residual, liquidity stats, market move"]
  D --> E["5. Tier assignment T0..T3 + OOD check vs train ranges"]
  E --> F["6. 5 quantile boosters on residual target"]
  F --> G["7. Postprocess: sort quantiles, add reference price back"]
  G --> H["8. Conformal widen per tier (static q-hat or ACI alpha_t)"]
  H --> I["9. Guards: finite? lower<=point<=upper? 80 inside 95? positive?"]
  I -- fails --> Y["abstained=true, reason"]
  I --> J["10. TreeSHAP top-3 features"]
  J --> K["11. Persist request + outputs to SQLite (async-safe, best effort)"]
  K --> L["12. JSON response / predictions.csv"]
  L --> M["13. UI renders interval bars + flags"]
```

### 2.6 Sequence (main workflow: price, then feed back the realised trade)
```mermaid
sequenceDiagram
  participant C as Client/UI
  participant A as FastAPI
  participant P as PricingEngine
  participant R as Registry (in-memory)
  participant D as SQLite
  participant M as CoverageMonitor/ACI
  C->>A: POST /v1/price (bond, history, levels)
  A->>A: auth (optional API key), validate, request_id
  A->>P: price(request)
  P->>R: boosters, tier cuts, calib scores
  P->>M: current alpha_t(tier, level)
  P-->>A: point, intervals, tier, flags, explanation
  A->>D: INSERT price_requests
  A-->>C: 200 PriceResponse
  Note over C,M: later, the bond actually trades
  C->>A: POST /v1/observations (request_id, realized_price)
  A->>D: lookup request, INSERT observation (covered_80, covered_95)
  A->>M: update alpha_t = alpha_t + gamma*(alpha - err)
  M->>D: UPSERT calibration_state
  A-->>C: 201 {covered, rolling_coverage}
```

---

## 3. AI/ML design

### 3.1 Why ML, and why this ML
- **Why ML at all.** The reference price (curve-based) misses bond-specific dealer pricing, the information in recent trades, and size and side effects. These are nonlinear interactions in tabular data. A hand-built rule ("reference + last residual") is our strongest baseline. ML must beat it, and we report whether it does.
- **Why gradient-boosted trees.** Tabular data, 60-odd features, about 760k rows, CPU only. Tree ensembles are the standard strong choice for tabular data (Grinsztajn et al., NeurIPS 2022). They are fast, have a native quantile objective, monotone constraints, built-in TreeSHAP, and a portable text model format.
- **Why conformal and not Bayesian or bootstrap.** Conformal gives a finite-sample, distribution-free marginal coverage guarantee: P(y ∈ C(x)) ≥ 1−α under exchangeability. It works on top of any model, costs O(n log n) once, and adds O(1) per prediction. CQR (Romano, Patterson & Candès, NeurIPS 2019) makes intervals adaptive per input because it starts from quantile predictions. Mondrian (per-group) calibration gives that guarantee **within each liquidity tier**, which matters most: illiquid bonds get honestly wide intervals instead of borrowing tightness from liquid ones.
- **Why ACI.** Exchangeability breaks under regime shifts. Gibbs & Candès (NeurIPS 2021) update αₜ ← αₜ + γ(α − errₜ). Long-run coverage converges to 1−α even under arbitrary drift.
- **Why no LLM.** There is no text signal in scope. It would add latency, cost and non-determinism with no gain in accuracy.

### 3.2 Model inventory
| Component | Exact choice | Why | Alternatives (why not) | HW / cost |
|---|---|---|---|---|
| Quantile models | `lightgbm==4.7.0` `LGBMRegressor(objective="quantile", alpha=q)` × 5 | Fastest CPU GBM; quantile loss; `monotone_constraints`; `pred_contrib=True` for SHAP; text serialisation | XGBoost `reg:quantileerror` (similar, slower to tune); CatBoost (great categoricals, heavier wheel); sklearn HistGB quantile (one model per q, fewer features); quantile-forest QRF (memory-heavy at 760k rows); NGBoost (parametric distribution assumption) | CPU, ~1.5 GB RAM on full Kaggle. Free. |
| Conformal | **In-house** `cqr.py` (~80 lines) | Fully explainable in interview ("genuinely ours"); avoids API churn; no extra dependency | MAPIE (good, but its v1 API reorganised; extra dependency) | negligible |
| Drift adaptation | In-house ACI | ~20 lines, transparent | Online quantile tracking, DtACI | negligible |
| Explanations | LightGBM native TreeSHAP | Exact for trees, no `shap` dependency | `shap` package (heavy) | ~1 ms/row |
| OOD | Per-feature train range [p0.5, p99.5] + tier T0 rule | Simple, explainable, cheap | Isolation Forest, Mahalanobis (more to defend) | negligible |
| Cash flows (could) | In-house Actual/Actual (SEBI) | Shows domain correctness | QuantLib as **test oracle only** (`QuantLib==1.44`, dev dependency) | — |

**Decision: training is needed** (residual target, 5 models). Inference is local and in-process.

### 3.3 Data
1. **Kaggle — Benchmark Bond Trade Price Challenge** (real US corporate bond trades, about 762k rows, 61 attributes, last-10-trade history, `curve_based_price`, `weight`).
   - Download: `kaggle competitions download -c benchmark-bond-trade-price-challenge` (requires a Kaggle account and accepting the rules). Store under `data/kaggle/` (gitignored).
   - **Start the download in M0** — there may be friction (rules acceptance, old competition).
   - If it's unavailable, the submission proceeds synthetic-only and says so.
2. **Synthetic (shipped in the repo, seeded).** About 600 bonds, 60k trades by default. The data-generating process:
   - Rate factor rₜ follows a random walk with a **volatility regime shift at 70% of the timeline** (×2.5).
   - Bond spread by rating bucket, plus an idiosyncratic OU process.
   - Fair price from discounted annual coupons.
   - Trade arrivals are Poisson with bond intensity λ_b ~ LogNormal (heavy tail, so many illiquid bonds).
   - Observed price = fair + side × half-spread(size) + noise with σ_b decreasing in λ_b (heteroscedastic, so Mondrian tiers matter).
   - `curve_based_price` = curve-only price with lag and bias that **does not see** the idiosyncratic OU, which leaves learnable residual persistence (the same structure the Kaggle data shows).
   - Hidden columns `ts` and `fair_price` are used for diagnostics only. **They never enter features** — test-enforced.
   - **Honesty note:** synthetic data proves pipeline correctness and the invariants. Real-world ML evidence comes from the Kaggle numbers.

### 3.4 Canonical row schema (Kaggle-compatible)
`bond_id, trade_price*, weight*, current_coupon, time_to_maturity, is_callable, reporting_delay, trade_size, trade_type, curve_based_price, received_time_diff_last{1..10}, trade_price_last{1..10}, trade_size_last{1..10}, trade_type_last{1..10}, curve_based_price_last{1..10}`
(\* optional at inference)
- `trade_type`: 2 = customer sell, 3 = customer buy, 4 = dealer-to-dealer. **Verify against the Kaggle data page in M1.**
- Missing history is NaN.

### 3.5 Features (all computed from the row only; pure function)
| Group | Features |
|---|---|
| Residual history | `res_k = trade_price_last_k − curve_based_price_last_k` (k = 1..10); `res_decay = Σ w_k res_k / Σ w_k` with `w_k = exp(−Δt_k/τ)` and τ fitted on train (median gap); `res_mean`, `res_std`, `res_last1` |
| Market move | `ref_move = curve_based_price − curve_based_price_last1`; `ref_move_rel` |
| Liquidity | `n_hist` (valid history count); `log_dt_last` (log1p seconds since last trade); `mean_log_gap`; `reporting_delay` |
| Trade context | `log_size`; one-hot `trade_type`; `side_sign` (+1 buy, −1 sell, 0 dealer); `size_x_side` |
| Static | `current_coupon`, `time_to_maturity`, `is_callable` |
| History sides | Fraction of buys/sells in history; `last_side` |

- **Target:** `y = trade_price − curve_based_price` (residual). Prediction = `curve_based_price + ŷ`. Conformal scores are computed in residual space, which is equivalent because the shift is constant per row.

### 3.6 Liquidity tiers
- **T0:** `n_hist == 0` (no history; reference-only regime).
- **T1/T2/T3:** tertiles of `log_dt_last` among rows with history (cut-points fitted on **train**, stored in the artifact).
- **Small-tier rule:** if a tier's calibration count n < `max(200, ⌈1/α⌉)`, merge it with the adjacent tier and set flag `tier_merged`. If the conformal quantile index exceeds n → infinite width → `abstained=true`.

### 3.7 Calibration algorithm (Mondrian CQR)
1. On **calib** bonds (disjoint from train): get q_lo and q_hi for each level (80% uses q = .10/.90; 95% uses q = .025/.975).
2. Score: `s_i = max(q_lo(x_i) − y_i, y_i − q_hi(x_i))`.
3. Per tier g: `Q_g = s_(k)` with k = ⌈(n_g + 1)(1 − α)⌉ (k-th smallest score).
4. Interval: `[q_lo − Q_g, q_hi + Q_g]` + reference price.
5. **Nesting:** enforce `C_95 ⊇ C_80` by taking `lower95 = min(lower95, lower80)` and `upper95 = max(upper95, upper80)`. Coverage can only increase, so the guarantee is kept.
6. **Crossing:** sort the 5 raw quantiles per row first; set `crossing_fixed` if sorting changed anything.
7. Store sorted per-tier scores in `calib.npz`. ACI then recomputes `Q_g(αₜ)` in O(1) by index lookup.

**Statistical caveat (say it before the judges do):** rows from the same bond are correlated. The guarantee holds over exchangeable units, and empirical coverage has extra variance. Mitigations: bond-grouped splits, plus (could-have) bond-level block-bootstrap confidence intervals on coverage.

### 3.8 Training settings (start here, tune lightly)
`n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, deterministic=True, num_threads=4, seed=42`
- Early stopping on a train-internal bond-grouped validation split, using pinball loss per quantile.
- Sample profile (Docker): `n_estimators=250`.
- Should-have: `monotone_constraints` with +1 on `res_decay` (economic prior: a richer recent quote implies a richer price).

### 3.9 Evaluation metrics
- **Point:** weighted MAE (Kaggle's metric, uses `weight`), MAE, RMSE. Overall and per tier. Lift vs each baseline.
- **Intervals:** empirical coverage per (tier, level); mean and median width; Winkler interval score; pinball loss.
- **Calibration curve:** nominal vs empirical for levels 0.5–0.99 (one extra pass, no retraining). Conditional coverage by trade-size decile and maturity bucket.
- **Drift (synthetic):** rolling coverage, static vs ACI, across the regime shift.
- **Systems:** model p50/p95/p99 single-row latency; batch throughput; API end-to-end p50/p95 (httpx, concurrency 8); cold start; image size; `make run` wall time.

### 3.10 Logging and monitoring
- JSON logs: `ts, level, request_id, route, model_version, tier, latency_ms, abstained, ood`.
- **Model monitoring:** rolling coverage per tier and level from `/v1/observations`. Alert condition (logged WARNING): coverage outside the binomial 3σ band over the last N = 500 observations.

---

## 4. Final technology stack (single decision)

All pinned versions below were installed together on Python 3.12 and smoke-tested (LightGBM quantile fit, QuantLib Actual/Actual), 05-Dec-2026.

| Layer | Choice | Why | Rejected |
|---|---|---|---|
| Language | Python 3.12 | ML ecosystem; slim image | 3.13 (some wheels lag; no benefit) |
| Env / lock | `uv` 0.13.x + `pyproject.toml` + `uv.lock` | Exact reproducible lock, very fast install (helps the 3-min build) | pip-tools (slower); Poetry (slower, heavier) |
| Data | numpy 2.5.5, pandas 3.1.2, pyarrow 26.0.1 | Standard; parquet I/O | Polars (faster but less familiar; agent errors) |
| ML | lightgbm 4.7.0, scikit-learn 1.9.1 (splits, metrics only) | See §3 | XGBoost, CatBoost |
| API | fastapi 0.165.1, uvicorn 0.55.0, pydantic 2.14.4, pydantic-settings 2.16.4 | Typed contracts, auto OpenAPI and Swagger UI, fast | Flask (no typing or OpenAPI); Django (heavy) |
| Frontend | Static HTML + vanilla JS + inline SVG, served by FastAPI | No build step, no Node, no CDN (works offline) | React/Next (toolchain); Streamlit (extra server, heavy) |
| DB | SQLite via stdlib `sqlite3`, WAL mode, hand-written SQL migrations | Embedded, zero ops, enough for single-node audit log | Postgres (ops overhead; no requirement); SQLAlchemy (abstraction not needed for 5 tables) |
| Storage | Local `artifacts/` directory: LightGBM `.txt`, `.npz`, `.json` + sha256 | Portable, no pickle (no RCE on load) | MLflow (overkill for 24h; mention as next step) |
| Plots | matplotlib 3.11.2 (Agg backend) | Static PNGs for report and SUBMISSION | Plotly (bigger, JS) |
| Auth | Optional `X-API-Key` (env `BONDCAL_API_KEY`), `secrets.compare_digest` | Shows awareness, zero friction for evaluator | OAuth/JWT (no users in scope) |
| Testing | pytest 9.2.0, hypothesis 6.170.28 (property tests), httpx 0.29.0 (TestClient) | Invariants as property tests | — |
| Quality | ruff 0.17.x (lint + format); mypy 2.4.x (should-have, on `src/`) | Fast, one tool | black + flake8 + isort |
| Container | `python:3.12-slim` multi-stage, `apt-get install libgomp1` (**required by LightGBM**), non-root user | Small and reproducible | Alpine (musl breaks wheels) |
| CI | GitHub Actions: `uv sync --frozen`, ruff, pytest, docker build | Free, standard | — |
| Dev-only | QuantLib 1.44 (test oracle), Jupyter (EDA), kaggle CLI | Not in runtime image | — |

**Compatibility notes:**
- pandas 3.x uses copy-on-write: chained assignment (`df[a][b] = x`) silently does nothing. Use `.loc`. Tell the agent.
- Set `MPLBACKEND=Agg` in Docker.
- LightGBM determinism needs a fixed `num_threads` and `deterministic=True`.

---

## 5. Database (SQLite)

**Why a DB at all:** an audit trail of every quote (governance), joining realised trades to past predictions (live coverage), and persisting ACI state across restarts. **Why only one:** a single-node, low-write workload. The migration path is to swap the repository layer to Postgres; the SQL is portable.

### 5.1 Schema (`migrations/0001_init.sql`)
```sql
CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);

CREATE TABLE model_versions (
  id TEXT PRIMARY KEY,                -- first 12 chars of artifact sha256
  created_at TEXT NOT NULL,
  artifact_path TEXT NOT NULL,
  artifact_sha256 TEXT NOT NULL UNIQUE,
  data_fingerprint TEXT NOT NULL,     -- sha256 of training data + config
  train_rows INTEGER NOT NULL CHECK (train_rows > 0),
  config_json TEXT NOT NULL,
  metrics_json TEXT NOT NULL,
  is_active INTEGER NOT NULL DEFAULT 0 CHECK (is_active IN (0,1))
);
CREATE UNIQUE INDEX one_active_model ON model_versions(is_active) WHERE is_active = 1;

CREATE TABLE price_requests (
  id TEXT PRIMARY KEY,                -- uuid4 = request_id
  created_at TEXT NOT NULL,
  model_version TEXT NOT NULL REFERENCES model_versions(id),
  bond_id TEXT,
  tier TEXT NOT NULL CHECK (tier IN ('T0','T1','T2','T3')),
  point_price REAL,
  lower_80 REAL, upper_80 REAL, lower_95 REAL, upper_95 REAL,
  ood INTEGER NOT NULL CHECK (ood IN (0,1)),
  abstained INTEGER NOT NULL CHECK (abstained IN (0,1)),
  latency_ms REAL NOT NULL,
  input_json TEXT NOT NULL,
  CHECK (abstained = 1 OR (lower_95 <= lower_80 AND lower_80 <= point_price
         AND point_price <= upper_80 AND upper_80 <= upper_95))
);
CREATE INDEX ix_req_bond_time ON price_requests(bond_id, created_at);
CREATE INDEX ix_req_model ON price_requests(model_version);

CREATE TABLE observations (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  request_id TEXT NOT NULL UNIQUE REFERENCES price_requests(id),
  observed_at TEXT NOT NULL,
  realized_price REAL NOT NULL CHECK (realized_price > 0),
  covered_80 INTEGER NOT NULL CHECK (covered_80 IN (0,1)),
  covered_95 INTEGER NOT NULL CHECK (covered_95 IN (0,1)),
  abs_error REAL NOT NULL
);

CREATE TABLE calibration_state (
  model_version TEXT NOT NULL REFERENCES model_versions(id),
  tier TEXT NOT NULL, level REAL NOT NULL,
  alpha_t REAL NOT NULL CHECK (alpha_t > 0 AND alpha_t < 1),
  n_updates INTEGER NOT NULL DEFAULT 0,
  updated_at TEXT NOT NULL,
  PRIMARY KEY (model_version, tier, level)
);
```
- The DB-level `CHECK` re-enforces the interval invariant: defence in depth.
- `PRAGMA foreign_keys=ON; PRAGMA journal_mode=WAL;`

### 5.2 ER diagram
```mermaid
erDiagram
  MODEL_VERSIONS ||--o{ PRICE_REQUESTS : serves
  MODEL_VERSIONS ||--o{ CALIBRATION_STATE : has
  PRICE_REQUESTS ||--o| OBSERVATIONS : "realised by"
  MODEL_VERSIONS {
    string id PK
    string artifact_sha256
    int is_active
  }
  PRICE_REQUESTS {
    string id PK
    string model_version FK
    string tier
    float point_price
    float lower_95
    float upper_95
  }
  OBSERVATIONS {
    int id PK
    string request_id FK
    float realized_price
    int covered_95
  }
  CALIBRATION_STATE {
    string model_version PK
    string tier PK
    float level PK
    float alpha_t
  }
```
- **Cardinality:** a model serves many requests. A request has 0 or 1 observation. A model has one state row per (tier, level).

### 5.3 Example records
- `price_requests`: `('7f3c…','2026-12-06T10:02:11Z','a1b2c3d4e5f6','BOND-0412','T3',98.71,97.95,99.40,97.30,100.05,0,0,3.8,'{…}')`
- `observations`: `(1,'7f3c…','2026-12-06T14:20:00Z',99.10,1,1,0.39)`

### 5.4 Migrations and retention
- **Migrations:** numbered `.sql` files applied at startup inside a transaction, recorded in `schema_migrations`. Idempotent.
- **Retention:** `input_json` purged after `BONDCAL_RETENTION_DAYS` (default 30) by a CLI command `bondcal db-prune`.
- **Backup:** `sqlite3 .backup` (documented, deferred).

---

## 6. API contracts (`/v1`, OpenAPI auto-generated at `/docs`)

**Conventions:**
- JSON only. Errors use RFC 9457 `application/problem+json`: `{type, title, status, detail, request_id, errors:[{loc,msg}]}`.
- Every response carries an `X-Request-ID` header.
- **Versioning:** URL prefix `/v1`; breaking changes go to `/v2`.
- Optional `X-API-Key` on all `/v1/*` when `BONDCAL_API_KEY` is set (401 if missing or wrong). `/health`, `/ready`, `/` and `/docs` are always open.
- **Rate limiting:** deferred (document `slowapi` as the path). Batch size is capped instead.

| Method | Path | Purpose | Success | Errors |
|---|---|---|---|---|
| GET | `/health` | Liveness | 200 `{status:"ok"}` | — |
| GET | `/ready` | Model loaded + hash verified + DB OK | 200 / 503 | 503 problem |
| POST | `/v1/price` | Price one bond | 200 PriceResponse | 401, 422, 500 |
| POST | `/v1/price/batch` | ≤ 1,000 bonds; per-item results | 200 `{results:[PriceResponse or ItemError]}` | 401, 413 (>1,000), 422 |
| POST | `/v1/observations` | Realised trade for a past request → coverage + ACI update | 201 | 404 unknown request_id, 409 duplicate, 422 |
| GET | `/v1/monitoring/coverage` | Rolling coverage per tier/level, αₜ, n | 200 | — |
| GET | `/v1/models/current` | Model card: version, trained_at, data fingerprint, metrics, tier cuts | 200 | 503 |
| GET | `/v1/models/current/reports/{name}` | `calibration_curve.png`, `drift.png`, `coverage_by_tier.png` | 200 image/png | 404 |
| GET | `/` | UI | 200 HTML | — |

### 6.1 `POST /v1/price` — request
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
**Validation:**
- `current_coupon` ∈ [0, 30]; `time_to_maturity` ∈ (0, 100]; prices ∈ (0, 300] (% of par).
- `trade_size` > 0; `reporting_delay` ≥ 0; `trade_type` ∈ {customer_buy, customer_sell, dealer}.
- `history` ≤ 10 items, `seconds_ago` ≥ 0 and strictly increasing (server sorts and rejects duplicates).
- `levels` ⊆ {0.8, 0.95} (the levels that have calibration); default both.
- Extra fields forbidden (`extra="forbid"`).

### 6.2 Response 200
```json
{
  "request_id": "7f3c2a9e-…",
  "model_version": "a1b2c3d4e5f6",
  "point_price": 98.71,
  "intervals": [{"level": 0.8, "lower": 97.95, "upper": 99.40},
                {"level": 0.95, "lower": 97.30, "upper": 100.05}],
  "liquidity_tier": "T3",
  "calibration": {"method": "mondrian_cqr", "adaptive": true, "alpha_t": {"0.8": 0.193, "0.95": 0.048}},
  "flags": {"ood": false, "ood_features": [], "abstained": false, "abstain_reason": null,
            "crossing_fixed": false, "tier_merged": false},
  "explanation": {"reference_price": 98.20, "predicted_residual": 0.51,
                  "top_features": [{"name": "res_decay", "contribution": 0.38},
                                   {"name": "side_sign", "contribution": 0.09},
                                   {"name": "log_dt_last", "contribution": -0.04}]},
  "latency_ms": 3.8
}
```
- **Abstained:** `point_price` and `intervals` are null, `abstained=true`, `abstain_reason` ∈ {`nonfinite_output`, `insufficient_calibration`, `invalid_after_postprocess`}. HTTP stays 200: abstaining is a valid business answer.

### 6.3 Error 422 (example)
```json
{"type": "https://bondcal/errors/validation", "title": "Invalid request", "status": 422,
 "detail": "2 validation errors", "request_id": "…",
 "errors": [{"loc": ["bond","time_to_maturity"], "msg": "must be > 0"},
            {"loc": ["history",1,"seconds_ago"], "msg": "history must be strictly increasing in seconds_ago"}]}
```

### 6.4 `/v1/price/batch`
- **Request:** `{"items":[PriceRequest…]}`.
- **Response:** `{"results":[{"index":0,"ok":true,"result":{…}}, {"index":1,"ok":false,"error":{…problem}}]}`. One bad item never fails the batch.
- Vectorised: one `predict` call per booster.

### 6.5 `/v1/observations`
- **Request:** `{"request_id":"7f3c…","realized_price":99.10}`.
- **Response 201:** `{"covered":{"0.8":true,"0.95":true},"abs_error":0.39,"rolling_coverage":{"T3":{"0.8":0.81,"0.95":0.952,"n":412}}}`.

### 6.6 CLI contract (evaluator path)
- `bondcal run-all [--profile sample|full] [--data PATH]` → `reports/metrics.json`, `reports/*.png`, `reports/invariants.json`. Exit code ≠ 0 if any invariant fails.
- `bondcal predict --input in.csv --output preds.csv` → adds `point_price, lower_80, upper_80, lower_95, upper_95, tier, ood, abstained`. If `trade_price` is present, also prints metrics.

---

## 7. Project structure and conventions

```text
yubi-challenge-arnav/
├── README.md                 # what/why, architecture diagram, one-command run, results table
├── SUBMISSION.md             # ≤800 words, Yubi template
├── Dockerfile  .dockerignore  Makefile  pyproject.toml  uv.lock  .env.example
├── .github/workflows/ci.yml
├── configs/
│   ├── sample.toml           # small synthetic profile (Docker run)
│   └── full.toml             # Kaggle profile
├── src/bondcal/
│   ├── __init__.py  config.py (pydantic-settings)  logging.py (JSON)  errors.py (domain exceptions)
│   ├── contracts/  api.py  rows.py
│   ├── data/       synthetic.py  kaggle_loader.py  validate.py  splits.py
│   ├── features/   builder.py  tiers.py  names.py (single feature list = source of truth)
│   ├── models/     baselines.py  quantile_gbm.py
│   ├── conformal/  cqr.py  mondrian.py  aci.py
│   ├── pricing/    engine.py  postprocess.py  ood.py  explain.py
│   ├── fixed_income/  daycount.py  cashflows.py  yields.py      # could-have
│   ├── evaluation/ metrics.py  plots.py  report.py
│   ├── registry/   artifacts.py
│   ├── storage/    db.py  repositories.py  migrations/0001_init.sql
│   ├── api/        app.py  deps.py  security.py  middleware.py  routes_price.py  routes_monitoring.py  routes_models.py  problem.py
│   ├── ui/static/  index.html  app.js  style.css
│   └── cli.py
├── tests/
│   ├── conftest.py           # tiny seeded dataset + trained tiny model fixture (session scope)
│   ├── unit/                 # features, cqr math, tiers, validate, aci, daycount
│   ├── invariants/           # §11.2 — the headline suite
│   ├── property/             # hypothesis: random valid requests → invariants hold
│   └── integration/          # API via TestClient, CLI end-to-end, DB
├── data/README.md            # schema + how to fetch Kaggle (data itself gitignored)
├── reports/                  # committed final benchmark outputs (Kaggle + synthetic)
├── scripts/bench_latency.py
└── docs/ BLUEPRINT.md  ARCHITECTURE.md  API.md  DECISIONS.md  AI_AUDIT_LOG.md
```

**Conventions:**
- **Boundaries:** `api` never imports `lightgbm`. Only `models` and `pricing` do. `features.builder` is a **pure function** shared by training and serving (prevents training/serving skew; test-enforced).
- **Naming:** snake_case modules and functions, PascalCase Pydantic models, `UPPER_SNAKE` constants. Feature names live only in `features/names.py`.
- **Config:** `pydantic-settings`, env prefix `BONDCAL_` (`DATA_DIR`, `ARTIFACT_DIR`, `DB_PATH`, `API_KEY`, `ADAPTIVE_CONFORMAL`, `ACI_GAMMA=0.005`, `RETENTION_DAYS`, `LOG_LEVEL`). Pipeline hyperparameters live in `configs/*.toml` (stdlib `tomllib`). `.env.example` is committed; `.env` is ignored.
- **Errors:** domain exceptions (`ValidationFailed`, `ModelNotReady`, `ArtifactTampered`, `UnknownRequest`) are mapped to problem+json in **one** handler. No bare `except`.
- **Logging:** stdlib `logging` with a JSON formatter. `request_id` via contextvar middleware. Never log full payloads at INFO.
- **Types:** type hints everywhere; mypy on `src/`. numpy arrays as float32 at model boundaries.
- **Dependencies:** adding one requires a Decision Log entry plus `uv lock`. Runtime vs dev groups live in `pyproject.toml`.

---

## 8. Tools and workflow

| Tool | Purpose | Status |
|---|---|---|
| Claude Code (or Cursor) as agentic IDE | Implement milestone by milestone against this blueprint | Essential |
| uv | Env + lock + run (`uv run pytest`) | Essential |
| Git + GitHub | Repo, CI, submission | Essential |
| Swagger UI (`/docs`, built into FastAPI) | API testing, no extra tool | Essential |
| ruff | Lint and format on save + CI | Essential |
| pytest + hypothesis | Tests and property tests | Essential |
| Docker Desktop / Engine | `make run` verification | Essential |
| Jupyter (dev group) | 30-min Kaggle EDA only | Optional |
| DB Browser for SQLite / `sqlite3` CLI | Inspect audit DB | Optional |
| kaggle CLI | Data download | Essential for the real benchmark |
| GitHub Mermaid rendering | Diagrams in README/docs | Free |

**Git workflow (solo, 24h):**
- Trunk-based on `main`. Short-lived `feat/<milestone>` branches only when an agent does a large refactor.
- Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`, `chore:`). Commit at every green test run.
- CI must be green before the freeze.
- **Release:** at freeze run `git tag submission-v1`, push, record `git rev-parse HEAD` into SUBMISSION.md **in the same final commit**. Then **no pushes** to that branch after 17:00.

**Using AI agents without a messy codebase:**
1. Give the agent this blueprint plus **one milestone** per session.
2. Write contracts (`contracts/`, `features/names.py`) and the invariant tests **first**. The agent implements until they pass.
3. Forbid new dependencies, new top-level folders and contract changes unless you approve them.
4. Review every diff. Run `ruff` + `pytest` before each commit.
5. Ask for small functions with docstrings that state invariants.
6. Log every agent mistake you catch in `docs/AI_AUDIT_LOG.md` as it happens. This is **mandatory** in SUBMISSION section 8. Likely candidates: wrong conformal quantile index (`ceil(n(1−α))` instead of `ceil((n+1)(1−α))`), calibrating on training bonds (leakage), pandas 3 chained assignment, quantile crossing ignored.

---

## 9. Security and reliability

| Concern | Measure | Assessment? |
|---|---|---|
| Input validation | Pydantic strict, ranges, `extra=forbid`, batch ≤ 1,000, body limit 2 MB | **Must** |
| Injection | Parametrised SQL only; no string-built SQL | **Must** |
| Artifact integrity | sha256 verified at load; refuse to start on mismatch; **no pickle** (LightGBM text + npz + json) | **Must** |
| Secrets | No keys required; optional API key via env; `.env` gitignored | **Must** |
| AuthN | Optional static API key, constant-time compare | Should |
| Model output validation | Finite, positive, ordered, nested. Else abstain. DB CHECK as a second guard. | **Must** |
| Failure handling | `/ready` 503 until the model loads; per-item batch errors; DB write failure is logged and does not fail the quote (quote > audit, documented trade-off) | **Must** |
| Timeouts | uvicorn `timeout_keep_alive`; no external calls, so no retries needed | Should |
| Container | Non-root user, slim base, no build tools in final stage | Should |
| Rate limiting, TLS, OAuth, backups | Documented as deployment-layer concerns (reverse proxy / gateway) | Deferred |

---

## 10. Roadmap (works back from the cutoff)

Now: Sat 17:15 IST. Freeze: **Sun 16:15**. Submit: **≤ 16:30**. Hard cutoff 17:00. Sleep is planned.

| # | Window (IST) | Objective | Deliverables / done when | Blockers |
|---|---|---|---|---|
| M0 | Sat 17:30–18:15 | Init | Repo skeleton (§7), `pyproject` + `uv.lock`, Makefile stubs, ruff, CI skeleton, `contracts/` + `features/names.py` written. **Start the Kaggle download.** | Kaggle rules acceptance |
| M1 | 18:15–20:00 | Data | `synthetic.py` (DGP §3.3), `kaggle_loader.py`, `validate.py`, `splits.py`. Unit tests green. Kaggle 30-min EDA confirms schema. | Kaggle column surprises |
| M2 | 20:00–22:00 | Features + models | `builder.py`, `tiers.py`, baselines, 5 quantile boosters train on synthetic. Pinball loss beats baselines. | — |
| M3 | 22:00–00:30 | Conformal + eval (**MVP checkpoint**) | `cqr`, `mondrian`, `aci`, `metrics`, `plots`, `report`. `bondcal run-all` produces metrics.json + PNGs end-to-end on synthetic. | Off-by-one in quantile index |
| M4 | 00:30–01:30 | Invariants | §11.2 suite green. `run-all` exits non-zero on violation. | — |
| — | 01:30–07:00 | **Sleep** | — | — |
| M5 | Sun 07:00–09:00 | Reproducibility + real benchmark | Dockerfile, `make run` timed from **clean clone** < 3 min. Kaggle full run → `reports/kaggle/` committed. | Build time; libgomp |
| M6 | 09:00–11:30 | API + storage | Routes §6, SQLite + migrations, observations/ACI, API integration tests. | — |
| M7 | 11:30–12:30 | UI | Single page: form with 4 preset bonds (one per tier), interval bars, flags, model card, plots. | — |
| M8 | 12:30–13:30 | Could-have (only if M0–M7 are green) | Yield interval via Actual/Actual + QuantLib parity tests, **or** monotone constraints + block bootstrap | Skip without regret |
| M9 | 13:30–15:00 | Docs + bench | README, SUBMISSION.md, ARCHITECTURE, API, DECISIONS, AI audit log; `bench_latency.py` numbers in README | Word limit |
| M10 | 15:00–16:15 | **Buffer** | Fresh clone → `make run` → `make test`. Fix. Final metrics regenerated. | — |
| F | 16:15–16:30 | Freeze + submit | Tag, SHA in SUBMISSION.md, push, send coordinator: name, roll no., "Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration", URL, SHA | — |

- **Critical path:** M0 → M1 → M2 → M3 → M5 → M9 → F.
- **Can run in parallel:**
  - Kaggle download (M0 onward).
  - UI (M7) by an agent once the §6 contracts are fixed.
  - README/SUBMISSION drafting throughout.
  - Writing the AI audit log continuously.
- **Priority tiers:**
  - Core MVP: M0–M5 + `/v1/price` + docs.
  - Important: batch, observations/monitoring, ACI plot, UI.
  - Polish: SHAP in UI, CI badge, latency table.
  - Optional: M8.
- **Cut order if late:** M8 → UI → live ACI endpoint (keep the offline drift plot) → SQLite (use in-memory monitor) → batch endpoint.
- **Never cut:** invariant tests, one-command Docker run, SUBMISSION.md, pinned lockfile.

---

## 11. Testing and validation

### 11.1 Layers
| Layer | What | Tools |
|---|---|---|
| Unit | Feature math (hand-computed rows), tier assignment, conformal quantile index on tiny arrays with known answers, ACI update, validation rules, daycount | pytest |
| Property | Random valid requests (hypothesis) → output invariants hold; random invalid → 422, never 500 | hypothesis |
| Invariant | §11.2 | pytest (marker `invariant`) |
| Integration | API routes via TestClient against a tiny trained model; DB migrations idempotent; observations update coverage | httpx TestClient |
| E2E | `bondcal run-all --profile sample` exits 0 and writes all reports; Docker smoke in CI | subprocess, docker |
| Performance | `scripts/bench_latency.py` (model-only and HTTP) | timeit, httpx |
| Frontend | Manual checklist (4 presets render; error shown on bad input) | manual |

### 11.2 Invariant suite (the headline)
1. **Coverage:** per tier and level on held-out bonds, empirical coverage ≥ (1−α) − 3√(α(1−α)/n) and ≤ (1−α) + 0.03.
2. **Order:** `lower95 ≤ lower80 ≤ point ≤ upper80 ≤ upper95` for 100% of non-abstained rows.
3. **Positivity and finiteness:** all outputs finite and > 0, or abstained with a reason.
4. **No look-ahead:** (a) the feature builder output for a row is unchanged when any other row in the frame is mutated (purity); (b) hidden `fair_price`/`ts` are absent from the model's feature list; (c) calib/test bond_ids ∩ train bond_ids = ∅.
5. **Training/serving parity:** features from the batch DataFrame path == features from the API request path, for the same rows (max abs diff < 1e-6).
6. **Determinism:** same seed + config → identical `metrics.json` hash; same request → identical response (excluding request_id and latency).
7. **Batch independence:** pricing a row alone == pricing it inside any batch permutation.
8. **Artifact integrity:** a tampered `model.txt` → `ArtifactTampered`, `/ready` = 503.
9. **Graceful degradation:** empty history → T0 with valid intervals; a tier with tiny calibration → merged + flagged; n < ⌈1/α⌉ → abstain.
10. **Robustness:** NaN/inf/negative/oversized inputs → 422 with field locations; never 500 (property-tested).
11. **ACI convergence (synthetic drift):** post-shift rolling coverage of ACI is within ±0.03 of target over the final window, while static conformal is measurably lower (report both).
12. *(Could)* Actual/Actual accrued interest and price↔yield match QuantLib within 1e-8; yield interval coverage == price interval coverage (monotone map).

### 11.3 Acceptance thresholds (report actual numbers either way)
- Invariants 1–10: **must pass**.
- Point accuracy: beat `reference + decayed residual` on held-out bonds in wMAE. If not, report it honestly and analyse per tier.
- NFR latency targets (§1.8).
- **Failure scenarios to demo in the defence:**
  - Regime shift → ACI recovers.
  - Unseen bond with no history → T0, wide but valid.
  - Absurd input → 422.
  - Tampered artifact → refuses to serve.

---

## 12. Demo and defence

### 12.1 Five-minute demo
1. `make run` (show it finishes within budget) → open `reports/metrics.json` summary.
2. Calibration curve: diagonal = honest. Coverage-by-tier table.
3. Drift plot: static coverage drops after the shift; ACI recovers.
4. UI: price a liquid bond (narrow interval) vs an illiquid one (wide) vs no history (T0). Show the SHAP top features.
5. `/docs`: send a bad request → structured 422; post an observation → rolling coverage updates.
6. `make test` → invariant suite green.

### 12.2 Technical highlights
Residual-over-reference design; Mondrian CQR with finite-sample per-tier guarantee; ACI under drift; training/serving parity by a shared pure feature function; no-pickle hashed artifacts; abstention as a first-class output; DB-level invariant CHECK.

### 12.3 Likely questions and answers
| Question | Answer |
|---|---|
| Why is conformal valid here? | Under exchangeability of calibration and test units, coverage ≥ 1−α in finite samples. I calibrate on bonds disjoint from training. Within-bond correlation adds variance, so I test with the 3σ binomial band and bond-grouped splits. |
| Time series breaks exchangeability. | Yes. That's why ACI is there; the drift plot shows it. On real data without timestamps, I evaluate on unseen bonds. |
| Why residual target? | The reference captures curve level. The model learns systematic deviations, which transfer across bonds and reduce variance. |
| Why not deep learning or an LLM? | Tabular, 10-step history, CPU, latency budget. Trees are state of the art here, and there's no text signal. |
| Did ML actually help? | Show the wMAE lift vs all three baselines, per tier, on held-out bonds (Kaggle). |
| Why are T3 intervals wide? | That is the honest answer for illiquid bonds. Mondrian prevents liquid bonds subsidising them. |
| 10× scale? | Inference is stateless, O(1) per row, so scale horizontally behind a load balancer. SQLite becomes the bottleneck → Postgres + async writes (queue). Training on 7.6M rows → LightGBM still fits on one machine; use histogram-only + subsampling. |
| What if Yubi's data has different columns? | Canonical schema + adapter. Missing history → T0. OOD flagged. Unknown columns ignored. |
| Limitations? | US 2012 data, not Indian; marginal (not fully conditional) coverage; ACI needs realised-trade feedback; no credit-event modelling. |

### 12.4 Documentation checklist
- **README:** problem, architecture diagram, `make run`, results table (Kaggle + synthetic), API quickstart (curl), env vars, repo map, limitations.
- **docs/ARCHITECTURE.md:** diagrams (§2), module contracts.
- **docs/API.md:** §6 + link to `/docs`.
- **.env.example:** all `BONDCAL_*` with defaults.
- **docs/DECISIONS.md:** §13.D.
- **AI_AUDIT_LOG.md:** tools used + at least one caught bug with diagnosis.
- **Demo video:** optional 2-minute screen capture, as a fallback if live run fails.
- **SUBMISSION.md section map:**
  1. Problem → §1.1.
  2. Approach / use case → §1.2–1.4.
  3. UI → §7 ui + screenshot.
  4. Architecture & maths → §2, §3.5–3.7.
  5. Invariants → §11.2.
  6. Benchmarks → reports tables + environment (CPU model, cores, RAM, OS, versions, seed).
  7. Trade-offs / 10× → §12.3.
  8. AI audit → log.

---

## 13. Consolidated blueprint

**A. Scope:** §1.7 Must-haves. **B. Architecture:** modular monolith, CLI + FastAPI sharing `pricing.engine` (§2). **C. Stack:** §4 table (pinned). **D. Decision log:**

| # | Decision | Justification | Alternative rejected |
|---|---|---|---|
| D1 | Problem 2 | Real labelled data; provable invariant; best ML depth/risk balance | P4 (no labelled data), P3 (risk) |
| D2 | Modular monolith | 1 dev, CPU-bound, <10 ms inference | Microservices |
| D3 | Residual target over reference | Generalises across bonds; strong baseline to beat | Raw price |
| D4 | LightGBM quantile ×5 | Speed, quantile loss, SHAP, text format | XGBoost / CatBoost / QRF |
| D5 | In-house Mondrian CQR | Per-tier finite-sample guarantee, fully explainable | MAPIE, bootstrap, Bayesian |
| D6 | ACI for drift | Long-run coverage under shift | Periodic recalibration only |
| D7 | Bond-grouped splits | Tests unseen instruments; prevents leakage | Random row split |
| D8 | Synthetic data shipped, Kaggle local | Licence + 3-min run; real evidence still reported | Commit Kaggle data |
| D9 | SQLite + raw SQL | Zero ops, enough for audit/ACI state | Postgres, SQLAlchemy |
| D10 | Static HTML UI | No build step, offline | React, Streamlit |
| D11 | No pickle; sha256 artifacts | Security + integrity invariant | joblib/pickle |
| D12 | Abstain as 200 with flag | Uncertainty is a business answer, not an error | 5xx / silent output |
| D13 | uv lockfile | Reproducible, fast build | pip-tools / Poetry |

**E. Risks and mitigations**

| Risk | Likelihood | Mitigation |
|---|---|---|
| Kaggle data inaccessible | Medium | Proceed synthetic-only; state clearly; DGP mirrors Kaggle structure |
| `make run` > 3 min | Medium | uv, slim image, sample profile (250 trees, 60k rows), pre-test from clean clone in M5 |
| Coverage fails on a tier | Low–Med | Tier merge rule; check scores are on calib bonds; quantile index test |
| ML doesn't beat strong baseline | Medium | Report honestly with per-tier analysis; the guarantee still stands |
| Agent introduces leakage or skew | Medium | Invariants 4–5 written first |
| Overrun | Medium | Cut order (§10); buffer M10 |
| Yubi OOS schema differs | Medium | Adapter + documented schema + T0 fallback |

**F. Final submission checklist**
- [ ] `make run` from a fresh clone < 3 min; exit 0
- [ ] `make test` green; invariants listed in README
- [ ] `uv.lock` committed; Dockerfile pins base image digest/tag
- [ ] `reports/` contains Kaggle + synthetic metrics and PNGs; environment stated
- [ ] README + SUBMISSION.md (≤ 800 words, all 8 sections, commit SHA)
- [ ] AI_AUDIT_LOG with ≥ 1 caught flaw + fix
- [ ] No data/secrets committed (`git ls-files | grep -E "csv|parquet|.env"` empty except samples allowed)
- [ ] Tag `submission-v1`; SHA sent to coordinator by 16:30; **no pushes after 17:00**
