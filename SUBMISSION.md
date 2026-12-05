# Submission: Problem 2, Illiquid Asset Valuation & Uncertainty Calibration

**Candidate:** Arnav (23BAI11012) · **Repo:** https://github.com/arnav-156/yubi-challenge-23BAI11012-bondcal
**Commit:** `6de41d57fc19` (code and results; CI green) · **Run:** `make run` (exit ≠ 0 if an invariant fails) · `make test`

## 1. Problem
Most Indian corporate bonds rarely trade, yet platforms must quote them and say how far to
trust the quote. A precise-looking number without an honest error bar is dangerous, most of all
where data is thinnest.

## 2. Approach and use case
bondcal returns, per bond:
- a fair price;
- 80% and 95% intervals whose coverage guarantee holds **within each liquidity tier** (T0 = no history … T3 = least liquid);
- OOD and abstain flags;
- the top-3 TreeSHAP attributions.

Desks call `/v1/price` or `/batch`; risk teams run `bondcal predict` on a book; ML engineers
watch `/v1/monitoring/coverage`, fed by realised trades posted to `/v1/observations`.

The model learns the residual over the curve price. Mondrian conformal calibration stops liquid
bonds from lending false tightness to illiquid ones. ACI keeps coverage on target under drift.
When the guarantee cannot be met, the service abstains instead of guessing.

## 3. UI
A no-build page at `/`: one held-out preset per tier, nested interval bars, flag chips, SHAP
bars, a "record realised trade" control that updates coverage and α_t, a common-scale quote
comparison, the model card and plots.

## 4. Architecture and maths
A modular monolith: the CLI pipeline and FastAPI share one `pricing.engine`. Artifacts are
sha256-verified LightGBM text, npz and JSON, never pickled. SQLite (WAL) holds the audit log,
observations and ACI state.

- **Target:** y = price − curve price. Five LightGBM quantile models (q = .025 to .975) use 33
  features computed only from the row itself.
- **Calibration:** on bonds disjoint from training, s = max(q_lo − y, y − q_hi), and
  Q_g = s_(⌈(n_g+1)(1−α)⌉) per tier. Small tiers merge (flagged). k > n gives an abstention.
- **Post-processing only widens:** sort the quantiles, contain the point, nest 80 in 95.
- **ACI:** α_t ← α_t + γ(α − err_t), per tier and level.

See `docs/ARCHITECTURE.md` and `docs/DECISIONS.md` (deviations).

## 5. Invariants
`tests/invariants` holds all eleven; `run-all` re-checks 1–5, 7 and 11.
1. Per-tier coverage is inside its binomial band.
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

All 72 tests pass.

## 6. Benchmarks
**Real data:** Kaggle bond-trade challenge, 762k US corporate bond trades.
Test = 747 unseen bonds (134,828 trades), read once.
- **wMAE:** 0.699 vs 1.120 for the best rule (last trade), **+37.6%**. T1 +35.3%, T2 +38.3%,
  T3 +36.8%.
- **Coverage:** 0.794 / 0.947 (raw quantiles 0.767 / 0.936). Every tier is in band. Failure
  cases: 10–20y maturities (0.778 / 0.937) and OOD-flagged quotes.
- **Validation experiments** (paired bond bootstrap): side-specific features plus more trees win
  in every tier; weighted training does not.

**Synthetic** (`make run`): wMAE +10.8% vs best baseline, coverage 0.794 / 0.947. Drift at 95%:
static 0.852 vs ACI 0.943.

**Speed:** sample model, quote p95 8.6 ms. Real model 64 ms with SHAP, 9 ms with
`?explain=false`.

Environment: i5-11400H (6C/12T), 23.7 GB RAM, Windows 11, Python 3.12, seed 42; `uv.lock` pins
every version.

## 7. Trade-offs and 10×
- **Coverage is per tier, not per bond;** within-bond correlation adds variance.
- **The α_t floor** prevents wind-up. Under extreme shifts ACI abstains, and the coverage alert
  calls for recalibration.
- **The batch skips SHAP by default** to meet its latency target.
- **At 10× scale:** inference is stateless, so replicas can sit behind a load balancer. SQLite's
  single writer becomes the bottleneck; the fix is Postgres behind the same repository layer,
  plus async audit writes.
- **Different data from Yubi:** map columns to the canonical schema; missing history maps to T0
  and OOD inputs are flagged.

## 8. AI audit
Claude Code built it; a reviewer agent audited it. `docs/AI_AUDIT_LOG.md` lists
each flaw with its diagnosis. Examples:
- **ACI clipped quantile.** Clipping at the largest calibration score silently capped coverage
  at 0.925. Fixed with the faithful +∞ → abstain.
- **ACI lock-in (reviewer).** Observations on abstained quotes were rejected,
  so a tier whose α_t fell below 1/(n+1) abstained forever. Infinite intervals now count as covered.
- **Tied timestamps.** The API rejected histories with tied timestamps, which is 64% of real
  trades. Real data exposed it; ties are now allowed.
