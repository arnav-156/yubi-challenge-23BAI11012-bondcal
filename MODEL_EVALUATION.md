# Model evaluation (real data)

Final model: experiment **E4** ([EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)), trained with
`uv run bondcal run-all --profile full --reports reports/kaggle/full --artifacts artifacts_kaggle`.
Model version `6614ab111a0a`. Two independent runs produced byte-identical metrics and the same
artifact hash.

- **Data:** Kaggle Benchmark Bond Trade Price Challenge, 762,296 clean rows
  ([DATASETS.md](DATASETS.md), [DATA_ANALYSIS.md](DATA_ANALYSIS.md)).
- **Splits:** bond-grouped. Train 464,443 rows (60% of bonds), calibration 163,025 (20%), and a
  test set of **134,828 trades on 747 bonds** no model has seen.
- **Test discipline:** the test split was read once, for this evaluation, after every decision
  had been made on validation.
- Raw outputs: `reports/kaggle/full/metrics.json`, `invariants.json` and the plots.

## Point accuracy on test (weighted MAE, competition weights)

| Tier | Rows | **bondcal** | Last trade | Curve price | Curve + last residual | Curve + decayed residual | Lift vs best baseline |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 134,828 | **0.6986** | 1.1203 | 1.1209 | 1.1589 | 1.1310 | **+37.6%** |
| T1 (most liquid) | 43,570 | **0.2411** | 0.3724 | 0.8941 | 0.3729 | 0.3889 | +35.3% |
| T2 | 41,171 | **0.4006** | 0.6738 | 0.8145 | 0.6838 | 0.6496 | +38.3% |
| T3 (least liquid) | 50,087 | **0.7240** | 1.1588 | 1.1450 | 1.1999 | 1.1720 | +36.8% |

- **Baseline (E0, the pipeline before this phase) on validation:** wMAE 0.7134. The final config
  (E4) scores 0.6997 on the same rows, a paired bond-bootstrap gain of [−0.0187, −0.0089].
- **Raw-quantile pinball loss on test:** q.025 0.0418 · q.10 0.1005 · q.50 0.1987 · q.90 0.0974 ·
  q.975 0.0399.
- T0 (no history) has no rows in this dataset: every Kaggle trade has at least one previous trade.

## Interval calibration on test

| Tier | 80%: raw → conformal | Bond-bootstrap 95% CI | Median width | 95%: raw → conformal | Bond-bootstrap 95% CI | Median width |
|---|---|---|---:|---|---|---:|
| all | 0.767 → **0.794** | [0.788, 0.799] | 1.00 | 0.936 → **0.947** | [0.944, 0.950] | 1.81 |
| T1 | 0.760 → **0.795** | [0.788, 0.802] | 0.53 | 0.939 → **0.948** | [0.944, 0.951] | 1.11 |
| T2 | 0.770 → **0.790** | [0.781, 0.798] | 0.99 | 0.935 → **0.946** | [0.942, 0.950] | 1.82 |
| T3 | 0.771 → **0.795** | [0.788, 0.802] | 1.46 | 0.933 → **0.947** | [0.943, 0.951] | 2.57 |

- Every tier and level is inside its acceptance band (D35: binomial or bond-cluster variance,
  plus calibration-set variance).
- **Calibration matters:** raw LightGBM quantiles under-cover by 3 points (80%) and 1.4 points
  (95%). Mondrian CQR closes most of that gap.
- **Illiquid bonds get honestly wider intervals:** at 95%, T3 is 2.3× as wide as T1.
- **Runtime invariants on the real data:** all pass (coverage band, ordering, finite-or-abstain,
  no look-ahead, train/serving parity on 198 real rows with max diff 0.0, batch independence).
  Abstention rate 0.0%, OOD rate 4.5%, quantile crossing fixed on 7.9% of rows.

## Error analysis and failure cases (test; analysis only, no tuning)

| Slice | Rows | wMAE | Coverage 80 / 95 | Median 95% width |
|---|---:|---:|---|---:|
| Customer buy | 48,449 | 0.660 | 0.794 / 0.949 | 2.10 |
| Customer sell | 28,861 | 0.719 | 0.791 / 0.950 | 2.08 |
| Dealer | 57,518 | 0.715 | 0.795 / 0.944 | 1.34 |
| In distribution | 128,732 | 0.592 | 0.795 / 0.948 | 1.75 |
| **OOD-flagged** | 6,096 | **1.409** | **0.768 / 0.932** | 5.17 |
| Non-callable | 117,578 | 0.673 | 0.794 / 0.947 | 1.74 |
| Callable | 17,250 | 0.828 | 0.790 / 0.946 | 2.34 |

Coverage at 80% / 95% by maturity bucket (0–2, 2–5, 5–10, 10–20, 20+ years):
0.813/0.956, 0.800/0.949, 0.783/0.944, **0.778/0.937**, 0.782/0.941.

1. **The 80% level is slightly under target overall:** 0.794, with a bootstrap CI of
   [0.788, 0.799]. This is within the acceptance band, but the CI excludes 0.80. Conformal
   validity needs calibration and test bonds to be exchangeable. With a few heavy bonds per split,
   that holds only approximately.
2. **Long maturities are under-covered** (10–20y: 0.778 / 0.937). The conformal guarantee is per
   liquidity tier, not per maturity. The next step is a Mondrian split that also uses maturity,
   validated on val only.
3. **OOD rows are the hardest:** 2.4× the error, and coverage 3 points short at 80%. The flag does
   its job: it marks quotes to trust less. Its intervals are also 3× wider.
4. **Heavy tails:** median absolute error is 0.19 points, the 99.9th percentile 6.3 and the
   maximum 28.3. The top 1% of rows by weighted error carry 36% of it.
5. **Callable bonds are about 23% worse.** The curve price ignores the call option, and the model
   has only `is_callable`.

## System-level effects
- **End-to-end check on the real model:** 50 real held-out trades were priced through
  `POST /v1/price`, then reported through `POST /v1/observations`. All returned 201, and
  monitoring counted them per tier.
- **API contract fix found by real data:** the API used to reject histories with tied
  timestamps, which is 64% of real rows. It now accepts them (D30 superseded). 4,999 of 5,000
  sampled real rows are valid requests, with exact feature parity against the batch path.
- **Latency/accuracy trade-off:** the real-data model's median booster has 3,394 trees.

| Real-data model (i5-11400H) | p50 | p95 |
|---|---:|---:|
| `price_requests`, single quote, with TreeSHAP | 63.7 ms | 74.1 ms |
| Single quote, `explain=false` | 9.4 ms | 10.9 ms |
| 1,000-quote batch, no SHAP | 108 ms | — |

  TreeSHAP costs about 16 µs per tree (measured: 300 trees 4.7 ms, 600 trees 9.9 ms, 3,394 trees
  59 ms). E7/E8 show that cutting trees costs significant accuracy. So the shipped choice is the
  accurate model, with `?explain=false` available on `/v1/price` for latency-critical callers.
  The synthetic `make run` model, at 250 trees, meets the 10 ms p95 target with SHAP
  (6.6 / 8.6 ms).

## Limitations
- **The data is 2012 US corporate bonds, not Indian private placements.** The method transfers;
  the numbers do not.
- **No timestamps**, so there is no real-data drift study. ACI is validated on the synthetic
  regime shift.
- **Coverage is per tier, marginal over bonds.** It is not per bond or per maturity (failure
  case 2).
- **The competition's own test set has no labels,** so there is no public-leaderboard
  comparison. All numbers come from bond-grouped held-out splits of `train.csv`.
