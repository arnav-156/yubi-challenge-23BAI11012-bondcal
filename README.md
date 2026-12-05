# bondcal: illiquid bond valuation with calibrated uncertainty

Most bonds trade rarely, but a desk still has to quote them. bondcal returns a **fair price plus
80% and 95% intervals with a finite-sample coverage guarantee held separately for each liquidity
tier**. It also returns OOD and abstain flags, and per-prediction attributions.

- **Model:** five LightGBM quantile boosters predict the *residual over a reference (curve) price*.
- **Calibration:** in-house **Mondrian conformalized quantile regression** (one calibration per
  liquidity tier T0–T3), with nesting (C95 ⊇ C80) and a quantile-crossing fix.
- **Drift:** **Adaptive Conformal Inference** (Gibbs & Candès 2021). It is updated live from
  realised trades posted to `/v1/observations`.
- **Serving:** a typed FastAPI service with an SQLite audit log, a single-page UI, and hashed,
  no-pickle artifacts.

```bash
make run      # build the Docker image, then train → calibrate → evaluate on sample data; exit ≠ 0 if an invariant fails
make test     # 72 tests: invariant suite (BLUEPRINT §11.2), hypothesis property tests, API/DB/CLI integration
make serve    # API + UI on http://127.0.0.1:8000  (Swagger at /docs)
```

## Results on real data (Kaggle Benchmark Bond Trade Price Challenge)

762,296 real US corporate bond trades on 3,735 bonds. The **test set is 747 bonds (134,828
trades) the model never saw**. Every modelling decision was made on a separate validation split,
and the test set was read once. Details: [MODEL_EVALUATION.md](MODEL_EVALUATION.md),
[EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), [DATA_ANALYSIS.md](DATA_ANALYSIS.md),
[DATASETS.md](DATASETS.md). Raw outputs: [reports/kaggle/full/](reports/kaggle/full/).

| Tier | Trades | **bondcal wMAE** | Best rule baseline | Lift | Coverage 80% | Coverage 95% | Median 95% width |
|---|---:|---:|---|---:|---|---|---:|
| all | 134,828 | **0.699** | 1.120 (last trade) | **+37.6%** | 0.794 [0.788, 0.799] | 0.947 [0.944, 0.950] | 1.81 |
| T1 (most liquid) | 43,570 | **0.241** | 0.372 (last trade) | +35.3% | 0.795 | 0.948 | 1.11 |
| T2 | 41,171 | **0.401** | 0.650 (curve + decayed residual) | +38.3% | 0.790 | 0.946 | 1.82 |
| T3 (least liquid) | 50,087 | **0.724** | 1.145 (curve price) | +36.8% | 0.795 | 0.947 | 2.57 |

- **Coverage CIs** are bond-level bootstraps. Raw LightGBM quantiles covered only 0.767 / 0.936.
- **Calibration:** Mondrian CQR brings every tier inside its acceptance band.
- **Failure cases:** the 80% level is 0.6 points under target, long maturities are under-covered
  (10–20y: 0.778 / 0.937), and OOD-flagged quotes have 2.4× the error. All are documented in
  MODEL_EVALUATION.md.
- **Experiments on validation, paired bond-bootstrap test:**
  - Side-specific history features plus a larger tree budget beat the original pipeline
    significantly in every tier (wMAE 0.7134 → 0.6997).
  - Weighted training, bigger trees, stronger regularisation and higher learning rates did not.
- **Latency on real data:** the accurate model has 3,394 trees in its median booster.
  - A quote with TreeSHAP takes 64 ms (p50).
  - `POST /v1/price?explain=false` takes 9.4 ms.
  - A 1,000-quote batch takes 108 ms.

Reproduce (needs your own Kaggle account with the competition rules accepted):
```bash
uvx --from kaggle --with six kaggle auth login
make kaggle-data        # download train.zip, unzip, clean -> data/kaggle/processed
make kaggle-run         # train/calibrate/evaluate on the real data -> reports/kaggle/full
```

## Results on the shipped synthetic data (`make run`, 300 held-out bonds, 12,583 trades)

The Docker path runs on a **seeded synthetic dataset shipped as code**, so that anyone can verify
the pipeline and its invariants in 3 minutes without a Kaggle account. These numbers test
correctness; the real-data results are above.

| Tier | n | Model | Last trade | Reference | Ref + last residual | Ref + decayed residual | Lift vs best baseline |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 12,583 | **0.930** | 1.849 | 2.197 | 1.064 | 1.043 | **+10.8%** |
| T0 (no history) | 300 | **2.004** | 2.197 | 2.197 | 2.197 | 2.197 | +8.8% |
| T1 (most liquid) | 4,260 | 0.421 | **0.411** | 2.119 | 0.489 | 0.536 | −2.2% |
| T2 | 4,278 | **0.648** | 0.973 | 1.986 | 0.738 | 0.691 | +6.1% |
| T3 (least liquid) | 3,745 | **1.057** | 2.531 | 2.318 | 1.218 | 1.196 | +11.6% |

**Interval coverage on held-out bonds (target 0.80 / 0.95)**

| Tier | 80%: raw quantiles → **conformal** | median width | 95%: raw → **conformal** | median width |
|---|---|---:|---|---:|
| all | 0.760 → **0.794** | 1.80 | 0.922 → **0.947** | 3.19 |
| T0 | 0.793 → **0.790** | 5.03 | 0.950 → **0.947** | 9.25 |
| T1 | 0.753 → **0.782** | 1.06 | 0.939 → **0.944** | 2.07 |
| T2 | 0.770 → **0.805** | 1.79 | 0.922 → **0.946** | 3.00 |
| T3 | 0.754 → **0.795** | 2.96 | 0.902 → **0.951** | 5.04 |

Every tier and level falls inside its acceptance band (D17, D35). Plots:
[calibration curve](reports/calibration_curve.png), [coverage by tier](reports/coverage_by_tier.png),
[width by tier](reports/width_by_tier.png).

**Drift (volatility regime shift ×2.5 at 70% of the timeline; model trained on the first half)**

| 95% interval | before shift | after shift | last 5,000 trades |
|---|---:|---:|---:|
| static conformal | 0.945 | 0.866 | 0.852 |
| adaptive (ACI, γ = 0.005) | 0.949 | **0.946** | **0.943** |

ACI abstains on 1.6% of post-shift quotes (1.8% of the last 5,000), where the needed quantile
exceeds every calibration score. Following Gibbs–Candès, these infinite intervals count as covered.
Over answered quotes alone, coverage in the last 5,000 is 0.942. Invariant 11 also requires that
ACI abstains on no more than 10% of the final window, so it cannot pass by abstaining.
Plot: [reports/drift.png](reports/drift.png).

**Systems, synthetic `make run` model (250-tree budget)** (i5-11400H, 6 cores / 12 threads, 23.7 GB RAM, Windows 11, Python 3.12.6; [reports/latency.json](reports/latency.json))

| Metric | Measured | Target |
|---|---:|---:|
| Engine, single request incl. TreeSHAP: p50 / p95 / p99 | 6.6 / 8.6 / 10.8 ms | p95 < 10 ms |
| Engine, 1,000-bond batch (no SHAP) | 72 ms | < 250 ms |
| HTTP `/v1/price` incl. validation and audit insert: p50 / p95 | 10.5 / 12.7 ms | — |
| HTTP `/v1/price/batch`, 1,000 items | 230 ms | — |
| `bondcal run-all` (native / in Docker) | 16 s / 29 s | — |
| `make run` from cold, no layer cache (Docker Desktop on Windows) | ≈ 2 min 40 s | ≤ 3 min |
| Image size | 564 MB | — |

About 4 ms of every single quote is TreeSHAP. The real-data model is much larger. Its latency, and the `?explain=false` option, are covered in [MODEL_EVALUATION.md](MODEL_EVALUATION.md).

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

1. **Features** come only from the row itself: residuals of the last 10 trades over their
   reference prices, an exponentially decayed residual (τ = median trade gap), liquidity
   (history count, log time since the last trade), trade context, the reference move, and
   static terms. The same pure function serves training and the API, and a test enforces this.
2. **Tiers:** T0 means no history. T1/T2/T3 are tertiles of time since the last trade, fitted on
   training data.
3. **Model:** five quantiles q = .025/.10/.50/.90/.975 of `trade_price − curve_based_price`. The
   median is the point price.
4. **Calibration:** on calibration bonds that are disjoint from training,
   s = max(q_lo − y, y − q_hi), and Q_g = the ⌈(n_g+1)(1−α)⌉-th smallest score per tier. A tier
   with fewer than 200 calibration rows merges with its liquidity neighbour and sets
   `tier_merged` (T0 sits next to T3). If the index exceeds n, the engine returns
   `abstained=true` instead of a fake interval.
5. **Post-processing (widen-only, so coverage can only go up):** sort the quantiles
   (`crossing_fixed`), make each interval contain the point, then make C95 ⊇ C80. Guards check
   that values are finite, positive and ordered; otherwise the engine abstains. The DB `CHECK`
   repeats the ordering invariant.
6. **ACI:** after each observation, α_t ← α_t + γ(α − err_t) per (tier, level). The state is
   persisted, so it survives restarts.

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
   same request gives the same response.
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
docs/          BLUEPRINT, ARCHITECTURE, API, DECISIONS, AI_AUDIT_LOG
```

## Limitations

- **The real data is 2012 US corporate bonds,** not Indian private placements. The method
  transfers; the numbers do not. The Kaggle rows have no timestamps, so ACI is validated only on
  the synthetic regime shift.
- **Marginal coverage only.** Coverage is guaranteed per tier, not per bond. Trades from the same
  bond are correlated, which adds variance to empirical coverage. This is why splits are
  bond-grouped and the bands are binomial.
- **ACI needs feedback.** It only adapts when realised trades are posted. The α_t floor (1e-4)
  stops it from creating unbounded intervals. Under a very large shift it abstains, and the
  coverage alert asks for recalibration.
- **Abstention covers the whole quote.** If any calibrated level's quantile is infinite, the
  quote abstains, even when only the 80% interval was requested (D31). `alpha_t` reports every
  level, so the client can see why.
- **SHAP explains the raw median model.** When quantile crossing is fixed (5% of rows), the
  served median can come from a different booster than the one TreeSHAP explains.
- Monotone constraints were not possible: LightGBM refuses them with the quantile objective.
- There is no credit-event, rating-migration or news modelling.
