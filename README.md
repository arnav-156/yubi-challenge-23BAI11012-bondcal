# bondcal: illiquid bond valuation with calibrated uncertainty

> **At a glance**
> - **Intervals that are checked, not assumed.** On 747 real bonds the model never saw, the 80% / 95%
>   intervals cover 0.796 / 0.948 of trades, inside the acceptance band in every liquidity tier.
>   The guarantee comes from conformal calibration, not from trusting the model.
> - **38% more accurate than the best rule-based quote** (weighted MAE 0.693 vs 1.120 for the
>   last trade), with significance tested by a paired bond bootstrap.
> - **Every quote says how far to trust it.** An evidence grade (strong / moderate / weak) with 6.5×
>   the error from strong to weak, fair yield, spread, duration, DV01 and the top drivers.
> - **It refuses to guess.** If calibration cannot back an interval, it abstains with a reason.
>   Inputs outside the training range are flagged and graded weak.
> - **One command:** `make run` builds and runs the full pipeline and its invariant checks in
>   44 s on a clean CI runner.

![bondcal UI pricing an illiquid (T3) bond with the real-data model](docs/img/ui_quote.png)

Most bonds trade rarely, but a desk still has to quote them. bondcal returns a **fair price plus
80% and 95% intervals with a finite-sample coverage guarantee held within each calibration cell**
(liquidity tier × interval-width decile, plus an out-of-distribution cell). It also returns OOD
and abstain flags, and per-prediction attributions.

- **Model:** five LightGBM quantile boosters predict the *residual over a reference (curve) price*.
- **Calibration:** in-house **normalized Mondrian conformalized quantile regression**. Cells are
  liquidity tier × raw-width decile, plus an out-of-distribution cell. Intervals are nested
  (C95 ⊇ C80) and quantile crossing is fixed.
- **Confidence and market view:** each quote gets an evidence grade (strong / moderate / weak)
  and its fair yield, spread to the curve, modified duration and DV01.
- **Drift:** **Adaptive Conformal Inference** (Gibbs & Candès 2021). It is updated live from
  realised trades posted to `/v1/observations`.
- **Serving:** a typed FastAPI service with an SQLite audit log, a single-page UI, and hashed,
  no-pickle artifacts.

```bash
make run      # build the Docker image, then train → calibrate → evaluate on sample data; exit ≠ 0 if an invariant fails
make test     # 77 tests: invariant suite (BLUEPRINT §11.2), hypothesis property tests, API/DB/CLI integration
make serve    # API + UI on http://127.0.0.1:8000  (Swagger at /docs)
```

## Results on real data (Kaggle Benchmark Bond Trade Price Challenge)

762,296 real **US corporate bond trades from 2012** on 3,735 bonds. This is **not an
Indian-market-calibrated model**: the method transfers, the fitted numbers do not. The **test set
is 747 bonds (134,828 trades) the model never saw**. Every modelling decision was made on a
separate validation split; the test set was used only to report results. Details: [MODEL_EVALUATION.md](MODEL_EVALUATION.md),
[EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), [DATA_ANALYSIS.md](DATA_ANALYSIS.md),
[DATASETS.md](DATASETS.md). Raw outputs: [reports/kaggle/full/](reports/kaggle/full/).

| Tier | Trades | **bondcal wMAE** | Best rule baseline | Lift | Coverage 80% | Coverage 95% | Median 95% width |
|---|---:|---:|---|---:|---|---|---:|
| all | 134,828 | **0.693** | 1.120 (last trade) | **+38.1%** | 0.796 [0.791, 0.800] | 0.948 [0.946, 0.951] | 1.78 |
| T1 (most liquid) | 43,570 | **0.241** | 0.372 (last trade) | +35.2% | 0.796 | 0.950 | 1.10 |
| T2 | 41,171 | **0.396** | 0.650 (curve + decayed residual) | +39.1% | 0.791 | 0.946 | 1.80 |
| T3 (least liquid) | 50,087 | **0.719** | 1.145 (curve price) | +37.2% | 0.800 | 0.948 | 2.60 |

- **Coverage CIs** are bond-level bootstraps. Raw LightGBM quantiles covered only 0.766 / 0.936.
- **Calibration:** normalized Mondrian CQR (D38, D41, D42) brings every tier inside its
  acceptance band. Against the first real-data model (E4), the paired test interval score is
  significantly lower overall and at 95% in every tier. OOD coverage moved from 0.768 / 0.932 to
  0.806 / 0.946, and 10–20y maturities from 0.778 / 0.937 to 0.797 / 0.951. In the narrowest raw-width
  decile, 80% coverage moved from 0.751 to 0.783.
- **Evidence grade per quote** (strong / moderate / weak, D39):
  - It separates well-supported prices from weakly supported ones: test MAE is
    0.14 / 0.46 / 0.93.
  - Coverage stays near nominal in every grade.
- **Fixed-income explanation:** each quote reports its fair yield, its spread to the curve in bp,
  its modified duration and its DV01, next to the TreeSHAP attributions.
- **Failure cases:**
  - Short maturities are slightly under-covered at 80% (0.784).
  - Dealer prints are slightly under-covered at 95% (0.942).
  - OOD quotes have 2.3× the error.

  All are documented in MODEL_EVALUATION.md.
- **Experiments on validation, paired bond-bootstrap test** (E0–E12 in EXPERIMENT_LOG.md):
  - Kept: side-specific history, a larger tree budget, and fixed-income features (wMAE
    0.7134 → 0.6959).
  - Rejected on evidence:
    - XGBoost and CatBoost (worse in T1/T2).
    - A spread-space target (worse in every tier).
    - A 3-model average: +0.3%, for two new dependencies and ~3× latency.
    - Weighted training, bigger trees and higher learning rates.
- **Latency on real data** (median booster: 3,392 trees):
  - A quote with TreeSHAP takes 68 ms (p50).
  - `POST /v1/price?explain=false` takes 4.4 ms.
  - A 1,000-quote batch takes 246 ms.
  - The server uses about 230 MB of memory.

Reproduce (needs your own Kaggle account with the competition rules accepted):
```bash
uvx --from kaggle --with six kaggle auth login
make kaggle-data        # download train.zip, unzip, clean -> data/kaggle/processed
make kaggle-run         # train/calibrate/evaluate on the real data -> reports/kaggle/full
# serve the real-data model (UI banner and /v1/models/current say "kaggle"):
BONDCAL_ARTIFACT_DIR=artifacts_kaggle BONDCAL_REPORTS_DIR=reports/kaggle/full uv run bondcal serve
```
The real data and models trained on it are not redistributed (competition rules). Without them,
`make run` / `make serve` use the synthetic demo model, which the UI labels as synthetic.

## Results on the shipped synthetic data (`make run`, 300 held-out bonds, 12,583 trades)

The Docker path runs on a **seeded synthetic dataset shipped as code**, so that anyone can verify
the pipeline and its invariants in 3 minutes without a Kaggle account. These numbers test
correctness; the real-data results are above.

| Tier | n | Model | Last trade | Reference | Ref + last residual | Ref + decayed residual | Lift vs best baseline |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 12,583 | **0.931** | 1.849 | 2.197 | 1.064 | 1.043 | **+10.7%** |
| T0 (no history) | 300 | **1.995** | 2.197 | 2.197 | 2.197 | 2.197 | +9.2% |
| T1 (most liquid) | 4,260 | 0.421 | **0.411** | 2.119 | 0.489 | 0.536 | −2.2% |
| T2 | 4,278 | **0.646** | 0.973 | 1.986 | 0.738 | 0.691 | +6.5% |
| T3 (least liquid) | 3,745 | **1.060** | 2.531 | 2.318 | 1.218 | 1.196 | +11.3% |

**Interval coverage on held-out bonds (target 0.80 / 0.95)**

| Tier | 80%: raw quantiles → **conformal** | median width | 95%: raw → **conformal** | median width |
|---|---|---:|---|---:|
| all | 0.759 → **0.811** | 1.79 | 0.920 → **0.951** | 3.16 |
| T0 | 0.753 → **0.807** | 5.24 | 0.947 → **0.947** | 9.53 |
| T1 | 0.762 → **0.808** | 1.12 | 0.933 → **0.947** | 2.04 |
| T2 | 0.766 → **0.810** | 1.74 | 0.917 → **0.950** | 2.94 |
| T3 | 0.747 → **0.815** | 2.80 | 0.906 → **0.956** | 4.86 |

Every tier and level falls inside its acceptance band (D17, D35). Plots:
[calibration curve](reports/calibration_curve.png), [coverage by tier](reports/coverage_by_tier.png),
[width by tier](reports/width_by_tier.png).

**Drift (volatility regime shift ×2.5 at 70% of the timeline; model trained on the first half)**

| 95% interval | before shift | after shift | last 5,000 trades |
|---|---:|---:|---:|
| static conformal | 0.947 | 0.880 | 0.875 |
| adaptive (ACI, γ = 0.005) | 0.950 | **0.948** | **0.946** |

ACI abstains on 4.4% of post-shift quotes (5.9% of the last 5,000), where the needed quantile
exceeds every calibration score of the quote's cell. Following Gibbs–Candès, these infinite
intervals count as covered. Over answered quotes alone, coverage in the last 5,000 is 0.943. The
width cells (D42) hold fewer calibration rows than whole tiers, so under this ×2.5 shock ACI
reaches that limit sooner than before (1.8% / 2.5%). Invariant 11 also requires that
ACI abstains on no more than 10% of the final window, so it cannot pass by abstaining.
Plot: [reports/drift.png](reports/drift.png).

**Systems, synthetic `make run` model (250-tree budget)** (i5-11400H, 6 cores / 12 threads, 23.7 GB RAM, Windows 11, Python 3.12.6; [reports/latency.json](reports/latency.json))

| Metric | Measured | Target |
|---|---:|---:|
| Engine, single request incl. TreeSHAP: p50 / p95 / p99 | 7.7 / 11.1 / 13.8 ms | p95 < 10 ms (**missed**: 10.1–11.1 over three runs) |
| Engine, single request with `explain=false`: p50 / p95 | 2.5 / 4.3 ms | — |
| Engine, 1,000-bond batch (no SHAP) | 84 ms | < 250 ms |
| HTTP `/v1/price` incl. validation and audit insert: p50 / p95 | 11.0 / 15.0 ms | — |
| HTTP `/v1/price/batch`, 1,000 items | 227 ms | — |
| `bondcal run-all` (native / in Docker) | 16 s / 29 s | — |
| `make run` from cold on a fresh GitHub runner (no layer cache; CI `docker` job) | 44 s | ≤ 3 min |
| Same, Docker Desktop on Windows over a slow home link (bound by the ~93 MB wheel download) | 3 min 27 s | — |
| Image size | 564 MB | — |

About 4 ms of every single quote is TreeSHAP; the 43 features and the yield solve add about 1 ms. The real-data model is much larger. Its latency, and the `?explain=false` option, are covered in [MODEL_EVALUATION.md](MODEL_EVALUATION.md).

## How it works

```mermaid
flowchart LR
  subgraph Offline["bondcal run-all"]
    G["Synthetic DGP / Kaggle loader"] --> V["Validate"] --> S["Bond-grouped split 60/20/20"]
    S --> F["Pure feature builder + tiers"] --> T["5 quantile boosters (residual target)"]
    T --> C["Mondrian CQR on calib bonds"] --> R[("artifacts: model_q*.txt, calib.npz, card.json + sha256")]
    C --> E["Evaluate held-out bonds, drift study, invariants, plots"]
  end
  subgraph Online["FastAPI"]
    UI["Static UI"] --> API["/v1"] --> PE["Pricing engine"] --> R
    API --> DB[("SQLite: audit, observations, ACI state")]
  end
```

1. **Features (43)** come only from the row itself: residuals of the last 10 trades over their
   reference prices, an exponentially decayed residual (τ = median trade gap), side-specific
   residuals, liquidity (history count, log time since the last trade), trade context, the
   reference move, static terms, and fixed-income transforms (curve yield, modified duration,
   residuals in spread bp). Definitions: [docs/MODEL.md](docs/MODEL.md). The same pure function serves training and the API, and a test enforces this.
2. **Tiers:** T0 means no history. T1/T2/T3 are tertiles of time since the last trade, fitted on
   training data.
3. **Model:** five quantiles q = .025/.10/.50/.90/.975 of `trade_price − curve_based_price`. The
   median is the point price.
4. **Calibration** works on calibration bonds that are disjoint from training. The normalized
   score is s = max(q_lo − y, y − q_hi) / max(q_hi − q_lo, 0.02). Q_g is the ⌈(n_g+1)(1−α)⌉-th
   smallest score in the row's cell, and the interval widens each raw quantile by Q_g × raw width.
   - **Cells:** liquidity tier × decile of the raw 80% width, plus one cell for rows with any
     feature outside its training range (OOD). All of these are known at quote time, so the
     guarantee holds within each cell.
   - **Small cells:** a cell with fewer than 200 rows merges with a neighbour and sets
     `tier_merged`.
   - **Too few rows:** if the index exceeds n, the engine returns `abstained=true` instead of a
     fake interval.
5. **Post-processing (widen-only, so coverage can only go up):** sort the quantiles
   (`crossing_fixed`), make each interval contain the point, then make C95 ⊇ C80. Guards check
   that values are finite, positive and ordered; otherwise the engine abstains. The DB `CHECK`
   repeats the ordering invariant.
6. **ACI:** after each observation, α_t ← α_t + γ(α − err_t) per (tier, level). The state is
   persisted, so it survives restarts.
7. **Evidence grade:** the quote's calibrated 80% width is ranked against calibration quotes
   (≤ 50th percentile strong, ≤ 90th moderate, else weak; OOD is always weak). It is a
   descriptive label, not a probability.

Full detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · decisions and deviations from the
blueprint: [docs/DECISIONS.md](docs/DECISIONS.md).

## Invariants (`make test`; `run-all` also checks 1–5, 7 and 11 and exits non-zero on failure)

1. Coverage per tier and level is inside the band on held-out bonds.
2. `lower95 ≤ lower80 ≤ point ≤ upper80 ≤ upper95` for every non-abstained row.
3. Every output is finite and positive, or abstained with a reason.
4. No look-ahead. The feature builder is pure. Hidden `ts`/`fair_price` never reach the features.
   Calibration and test bonds ∩ training bonds = ∅.
5. Training/serving parity: API-path features equal batch-path features (|Δ| < 1e-6).
6. Determinism. The same seed gives an identical artifact hash and identical `metrics.json`. The
   same request gives the same response. This holds on one platform. Linux (Docker) and Windows
   give identical boosters and metrics, but calibration scores differ at ~1e-14, so the model
   version hash differs.
7. Batch independence. A row priced alone is priced identically inside any permutation.
8. Artifact integrity. A tampered model file raises `ArtifactTampered`; `/ready` returns 503 and
   `/v1/*` returns 503.
9. Graceful degradation. No history → T0 with valid intervals. A tiny tier is merged and
   flagged. n < ⌈1/α⌉ → abstain.
10. Robustness. NaN, inf, negative, oversized or garbage inputs → 422 with field locations, never
    500 (hypothesis).
11. ACI convergence. After the shift, ACI is within ±0.03 of target while static conformal is
    measurably lower.

## API quickstart

```bash
curl -s localhost:8000/v1/price -H 'content-type: application/json' -d '{
  "bond": {"bond_id": "BOND-0412", "current_coupon": 6.75, "time_to_maturity": 7.4, "is_callable": false},
  "trade": {"trade_size": 250000, "trade_type": "customer_buy", "reporting_delay": 15},
  "reference": {"curve_based_price": 98.20},
  "history": [{"seconds_ago": 86400, "price": 98.55, "size": 100000, "trade_type": "customer_sell", "curve_based_price": 98.05}]
}'
# then feed back the realised trade:
curl -s localhost:8000/v1/observations -H 'content-type: application/json' -d '{"request_id": "<id>", "realized_price": 99.10}'
```

Endpoints: `/health`, `/ready`, `POST /v1/price`, `POST /v1/price/batch` (≤ 1,000; `?explain=true`
adds SHAP), `POST /v1/observations`, `GET /v1/monitoring/coverage`, `GET /v1/models/current`,
`GET /v1/models/current/reports/{png}`, `/` (UI), `/docs`. Contracts are in [docs/API.md](docs/API.md).

CLI: `bondcal run-all [--profile sample|full|path.toml] [--data csv]`, `bondcal predict --input in.csv --output out.csv`,
`bondcal generate`, `bondcal serve`, `bondcal db-prune`.

## Configuration

Environment variables use the prefix `BONDCAL_`. See [.env.example](.env.example): `ARTIFACT_DIR`,
`REPORTS_DIR`, `DB_PATH`, `API_KEY` (optional; sent as `X-API-Key` on `/v1/*`),
`ADAPTIVE_CONFORMAL`, `ACI_GAMMA=0.005`, `COVERAGE_WINDOW=500`, `RETENTION_DAYS`, `LOG_LEVEL`.
Pipeline hyperparameters are in [configs/sample.toml](configs/sample.toml) and
[configs/full.toml](configs/full.toml).

## Repository map

```text
src/bondcal/
  contracts/   API + row schemas (single source of truth)     features/  builder (pure), tiers, names
  data/        synthetic DGP, Kaggle loader, validate, splits models/    baselines, quantile_gbm
  conformal/   cqr, mondrian, aci                              pricing/   engine, postprocess, ood, explain
  evaluation/  metrics, plots, report (+ runtime invariants)   registry/  sha256-verified artifacts, no pickle
  storage/     SQLite + migrations + repositories              api/       FastAPI app, routes, problem+json
  ui/static/   single page (vanilla JS, inline SVG)            pipeline.py, cli.py
tests/         unit/ invariants/ property/ integration/
reports/       committed outputs of `make run` (metrics.json, invariants.json, PNGs, latency.json)
docs/          BLUEPRINT, ARCHITECTURE, MODEL, API, DECISIONS, AI_AUDIT_LOG
```

## Limitations

- **The real data is 2012 US corporate bonds.** The model is not calibrated to the Indian market
  or to any other period. The method transfers; the numbers do not. The Kaggle rows have no
  timestamps, so ACI is validated only on the synthetic regime shift.
- **Marginal coverage only.** Coverage is guaranteed within each calibration cell, not per bond,
  maturity or grade. On test, short maturities (0.784 at 80%) and dealer prints (0.942 at 95%)
  stay slightly under nominal. Trades from the same bond are correlated. Splits are therefore
  bond-grouped, and the bands include a bond-bootstrap term (D35).
- **Callable bonds are not modelled as options.** `is_callable` is a feature, but yields,
  spreads, duration and DV01 are to maturity on a semiannual bullet approximation. They have no
  accrued interest and are not option-adjusted.
- **Valuation time is report time** (the Kaggle framing). `reporting_delay` is an input; the API
  default of 0 is in range.
- **ACI needs feedback.** It only adapts when realised trades are posted. The α_t floor (1e-4)
  stops it from creating unbounded intervals. Under a very large shift it abstains, and the
  coverage alert asks for recalibration. The width cells hold fewer rows than whole tiers, so
  this happens sooner than with tier cells (4.4% vs 1.8% of quotes on the synthetic shock).
- **Abstention covers the whole quote.** If any calibrated level's quantile is infinite, the
  quote abstains, even when only the 80% interval was requested (D31). `alpha_t` reports every
  level, so the client can see why.
- **SHAP explains the raw median model.** When quantile crossing is fixed (5% of rows), the
  served median can come from a different booster than the one TreeSHAP explains.
- Monotone constraints were not possible: LightGBM refuses them with the quantile objective.
- There is no credit-event, rating-migration or news modelling.
