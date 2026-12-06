# Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** Arnav Rai  
**Institution & Roll Identifier:** VIT Bhopal University | 23BAI11012  
**GitHub Repository Link:** https://github.com/arnav-156/yubi-challenge-23BAI11012-bondcal  
**Target Commit Hash:** `148eff7d56ac951968a475b01b7d3735835044c3` (CI green; later commits edit this file only)  
**Run:** `make run` (fails on any invariant breach) · `make test` · `make serve`

## 1. Problem Definition
Most corporate bonds rarely trade, yet platforms must quote them. A price alone is unsafe: the
quote must say how far to trust it, with intervals whose coverage holds for illiquid bonds too.

## 2. Solution Approach with use case
1. A desk posts bond terms, curve price and up to 10 past trades to `/v1/price` or `/batch`.
2. It gets a fair price, 80%/95% intervals, an evidence grade, OOD/abstain flags, SHAP reasons, yield, spread and DV01.
3. Risk teams run `bondcal predict` on a book CSV.
4. Realised trades posted to `/v1/observations` update rolling coverage and adaptive α_t.

**Trade-offs:**
- Residual target: the curve carries rates; the model learns liquidity.
- Calibrate per cell (liquidity tier × width decile, plus OOD) so liquid bonds cannot lend false tightness to illiquid ones.
- Abstain with a reason rather than return an interval the guarantee cannot back.

## 3. User Interface Design
A no-build page at `/`: tier presets, nested interval bars, grade/flag chips, SHAP bars, a
"record realised trade" control updating coverage and α_t live, model card and plots.

## 4. System Architecture & Technical Approach
- **Formulation:** y = trade price − curve price. Five LightGBM quantile boosters (q = .025 to .975), 43 row-local features (liquidity, residual history, side, yield, duration, spread).
- **Calibration (normalized Mondrian CQR):** on bonds disjoint from training, s = max(q_lo − y, y − q_hi) / max(q_hi − q_lo, 0.02); per cell Q = s₍⌈(n+1)(1−α)⌉₎; bounds widen by Q × raw width. Cells under 200 rows merge (flagged).
- **ACI:** α_t ← α_t + γ(α − err_t) per tier and level.
- **Why:** boosting fits tabular NaN-heavy data with exact TreeSHAP; conformal is distribution-free.
- **Runtime:** FastAPI and CLI share one `pricing.engine`; sha256-verified LightGBM text/npz/JSON artifacts (no pickle); SQLite (WAL) for audit log, observations and ACI state.

## 5. Invariants, Concurrency & Edge Conditions
Eleven in `tests/invariants`; `make run` re-checks 1–5, 7, 11: (1) per-tier coverage in band; (2) `l95 ≤ l80 ≤ point ≤ u80 ≤ u95`; (3) finite positive output or reasoned abstention; (4) no look-ahead, disjoint bond splits; (5) train/serve feature parity; (6) same seed, same artifact hash; (7) batch order never changes a price; (8) tampered artifact refused; (9) graceful degradation; (10) garbage input → 422, never 500 (hypothesis); (11) ACI recovers after a regime shift.

**Edge cases:** no history (T0), tied timestamps, OOD inputs, crossing quantiles, sparse cells,
regime shift, ACI state across restart.
**Concurrency:** read-only engine; SQLite writes serialised by one lock per transaction; each ACI
update and its save are atomic under a lock. Unseen 500-bond dataset via
`--data`: +32.7% vs best rule, coverage 0.802 / 0.949. All 77 tests pass.

## 6. Empirical Benchmarks & Performance Metrics
**Data:** Kaggle Benchmark Bond Trade Price Challenge, 762k **US corporate bond trades from
2012**; not Indian-market calibrated. Bond-grouped 60/20/20 split (seed 42); test = 747 unseen
bonds, 134,828 trades, used only for reporting.

- **wMAE:** 0.693 vs 1.120 for the best rule (last trade), **+38.1%**; every tier ≥ +35%.
- **Coverage 80%/95%:** 0.796/0.948 (raw 0.766/0.936); every tier in band. Winkler 1.96/3.20.
- **MAE by grade** strong/moderate/weak: 0.14/0.46/0.93.
- **Latency p50/p95:** 68/80 ms with SHAP, 4.4/6.3 ms without; 1,000-quote batch 246 ms.
- **Synthetic drift (95%):** static 0.875 vs ACI 0.946.

Short maturities: 0.784 at 80%. XGBoost, CatBoost, ensembles lost on validation.

**Environment:** i5-11400H, 23.7 GB RAM, Windows 11, Python 3.12, seed 42; `uv.lock` and image
digests pin everything. `make run` (synthetic): 44 s on a cold CI runner.

## 7. Trade-Off Analysis & Scalability Limits
- Coverage holds per cell, not per bond.
- Call options are not modelled; yields are to maturity, and the UI says so.
- SHAP costs 15× latency; batch skips it by default.
- Five boosters stay in memory (227 MB RSS) for millisecond quotes.

**10× load:** SQLite's single writer saturates first (observations, audit), then CPU on SHAP.
Remedy: stateless replicas, Postgres behind the existing repository layer, async audit writes.
**10× data:** single-node training (~3.5 min) grows ~10×. Remedy: distributed LightGBM or
bond-stratified subsampling.

## 8. AI Assistance Audit Log
Claude Code (Anthropic Claude) wrote most code; a separate reviewer agent audited it.
Full log: `docs/AI_AUDIT_LOG.md`. Examples:
- **ACI lock-in (reviewer).** Observations on abstained quotes were rejected, so a tier whose α_t fell below 1/(n+1) abstained forever. Fix: infinite intervals count as covered.
- **Additive calibration.** One constant per tier over-covered narrow quotes and under-covered wide and OOD ones. Fix: normalized scores and width cells.
