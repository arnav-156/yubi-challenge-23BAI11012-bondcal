# Submission: Problem 2, Illiquid Asset Valuation & Uncertainty Calibration

**Candidate:** Arnav (23BAI11012) · **Repo:** https://github.com/arnav-156/yubi-challenge-23BAI11012-bondcal
**Commit:** `d5ee34afcf8d` (code and results; CI green) · **Run:** `make run` (exit ≠ 0 if an invariant fails) · `make test`

## 1. Problem
Most Indian corporate bonds rarely trade, yet platforms must quote them and say how far to
trust the quote.

## 2. Approach and use case
bondcal returns, per bond:
- a fair price;
- 80% and 95% intervals whose coverage guarantee holds **within each calibration cell** (liquidity tier × width decile, or OOD);
- an evidence grade (strong/moderate/weak), OOD and abstain flags;
- TreeSHAP attributions, fair yield, spread to curve and DV01.

Desks call `/v1/price` or `/batch`; risk teams run `bondcal predict` on a book; ML engineers
watch `/v1/monitoring/coverage`, fed by realised trades posted to `/v1/observations`.

The model learns the residual over the curve price. Mondrian conformal calibration stops liquid
bonds from lending false tightness to illiquid ones. ACI keeps coverage on target under drift.
When the guarantee cannot be met, the service abstains instead of guessing.

## 3. UI
A no-build page at `/`: held-out presets per tier, nested interval bars, flag chips, SHAP
bars, a "record realised trade" control updating coverage and α_t, the model card and plots.

## 4. Architecture and maths
A modular monolith: the CLI pipeline and FastAPI share one `pricing.engine`. Artifacts are
sha256-verified LightGBM text, npz and JSON, never pickled. SQLite (WAL) holds the audit log,
observations and ACI state.

- **Target:** y = price − curve price. Five LightGBM quantile models (q = .025 to .975) use 43
  row-local features, including yield, duration and spread-space residuals.
- **Calibration:** on bonds disjoint from training, s = max(q_lo − y, y − q_hi) / (q_hi − q_lo)
  (normalized), and Q_g = s_(⌈(n_g+1)(1−α)⌉) per cell: tier × raw-width decile, plus OOD. Small cells merge (flagged). k > n abstains.
- **Post-processing only widens:** sort the quantiles, contain the point, nest 80 in 95.
- **ACI:** α_t ← α_t + γ(α − err_t), per tier and level.

See `docs/ARCHITECTURE.md` and `docs/DECISIONS.md` (deviations).

## 5. Invariants
`tests/invariants` holds all eleven; `run-all` re-checks 1–5, 7 and 11.
1. Per-tier coverage is inside its acceptance band.
2. `l95 ≤ l80 ≤ point ≤ u80 ≤ u95` holds for every row.
3. Outputs are finite and positive, or abstained with a reason.
4. No look-ahead: features are pure, hidden columns are unused, bond splits are disjoint.
5. Training and serving features match.
6. The same seed gives the same artifact hash and metrics.
7. Batch order cannot change a price.
8. A tampered artifact is refused.
9. Degradation is graceful.
10. Garbage input gives a 422, never a 500 (hypothesis).
11. ACI recovers after a regime shift.

All 77 tests pass.

## 6. Benchmarks
**Real data:** Kaggle bond-trade challenge, 762k **US corporate bond trades from 2012**: not
Indian-market calibrated. Test = 747 unseen bonds (134,828 trades), used only for reporting.
- **wMAE:** 0.693 vs 1.120 for the best rule (last trade), **+38.1%**; every tier +35% or more.
- **Coverage:** 0.796 / 0.948 (raw 0.766 / 0.936), every tier in band. OOD quotes: 0.806 / 0.946.
  Short maturities remain slightly under (0.784 at 80%).
  Evidence grades: MAE 0.14 / 0.46 / 0.93 (strong/moderate/weak), each near nominal coverage.
- **Validation experiments** (paired bond bootstrap): fixed-income features and normalized CQR
  win. XGBoost, CatBoost, ensembles and spread-space targets lose.

**Synthetic** (`make run`): wMAE +10.7%, coverage 0.811 / 0.951. Drift at 95%: static 0.875 vs
ACI 0.946.

**Speed:** sample model, quote p95 11.1 ms (target 10: missed). Real model 68 ms with SHAP,
4.4 ms with `?explain=false`.

Environment: i5-11400H, 23.7 GB RAM, Windows 11, Python 3.12, seed 42; `uv.lock` pins
every version.

## 7. Trade-offs and 10×
- **Coverage is per cell, not per bond;** within-bond correlation adds variance. Calls are not modelled as options.
- **The α_t floor** prevents wind-up. Under extreme shifts ACI abstains, and the coverage alert
  calls for recalibration.
- **Batch skips SHAP by default** for latency.
- **At 10× scale:** stateless replicas behind a load balancer; SQLite's single writer becomes
  the bottleneck, so Postgres behind the same repository layer, with async audit writes.
- **Yubi data:** map columns to the canonical schema; missing history is T0, OOD inputs flagged.

## 8. AI audit
Claude Code built it; a reviewer agent audited it. `docs/AI_AUDIT_LOG.md` lists
each flaw with its diagnosis. Examples:
- **Additive calibration.** One constant per tier over-covered narrow quotes and under-covered
  wide and OOD ones; normalized scores fixed it.
- **ACI lock-in (reviewer).** Observations on abstained quotes were rejected,
  so a tier whose α_t fell below 1/(n+1) abstained forever. Infinite intervals now count as covered.
- **Tied timestamps.** The API rejected histories with tied timestamps, which is 64% of real
  trades. Real data exposed it; ties are now allowed.
