# Model evaluation (real data)

Final model: experiment **E12** ([EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)), model version
**`3337713025e0`**. Method: [docs/MODEL.md](docs/MODEL.md). It combines:
- 43 features, including fixed-income transforms (D40);
- normalized Mondrian CQR. Its cells are liquidity tier × raw-width decile, plus an
  out-of-distribution cell (D38, D41, D42);
- a per-quote evidence grade (D39).

Trained with `make kaggle-run`, which runs
`uv run bondcal run-all --profile full --reports reports/kaggle/full --artifacts artifacts_kaggle`.
For comparison: E4 (`6614ab111a0a`, first real-data model) and E10 (`30f9f33b804d`, same boosters as
E12, tier + OOD cells). All three were scored on the same test rows (asserted row by row,
`scripts/compare_test.py`).

- **Data:** Kaggle Benchmark Bond Trade Price Challenge, 762,296 clean rows of **2012 US corporate
  bond trades** ([DATASETS.md](DATASETS.md), [DATA_ANALYSIS.md](DATA_ANALYSIS.md)). Not Indian
  market data.
- **Splits:** bond-grouped. Train has 464,443 rows (60% of bonds) and calibration 163,025 (20%).
  The test set is **134,828 trades on 747 bonds**; no model trained or calibrated on them.
- **Test discipline:** every decision was made on validation. The test split was read for E4,
  E10 and E12, for reporting only; no setting was changed after a read. Caveat: the E4 failure
  cases (OOD rows, long maturities) and the E10 narrow-quote under-coverage were known when the
  next hypotheses were chosen. Those hypotheses were then accepted or rejected on validation.
- **Raw outputs** in `reports/kaggle/full/`:
  - `metrics.json`, `invariants.json`, `latency.json`, the plots;
  - `slices.json` (`scripts/test_slices.py`);
  - paired comparisons `e4_vs_e10_test.json`, `e10_vs_e12_test.json` and `e4_vs_e12_test.json`.

## Point accuracy on test (weighted MAE, competition weights)

| Tier | Rows | **bondcal E12** | E4 | Last trade | Curve price | Curve + last residual | Curve + decayed residual | Lift vs best baseline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 134,828 | **0.6934** | 0.6986 | 1.1203 | 1.1209 | 1.1589 | 1.1310 | **+38.1%** |
| T1 (most liquid) | 43,570 | **0.2411** | 0.2411 | 0.3724 | 0.8941 | 0.3729 | 0.3889 | +35.2% |
| T2 | 41,171 | **0.3958** | 0.4006 | 0.6738 | 0.8145 | 0.6838 | 0.6496 | +39.1% |
| T3 (least liquid) | 50,087 | **0.7188** | 0.7240 | 1.1588 | 1.1450 | 1.1999 | 1.1720 | +37.2% |

- **E4 → E12, paired bond bootstrap** (2,000 resamples of whole bonds), Δ wMAE 95% CI:
  - all [−0.0075, −0.0027];
  - T2 [−0.0063, −0.0031];
  - T3 [−0.0078, −0.0026];
  - T1 [−0.0013, +0.0013], no difference.
- The curve (discounted-cash-flow) price is the model's anchor: it predicts the residual from the
  curve. Every baseline is beaten in every tier.
- **Raw-quantile pinball loss:** q.025 0.0415 · q.10 0.1001 · q.50 0.1972 · q.90 0.0964 ·
  q.975 0.0393, lower than E4 at every quantile.
- **T0 (no history):** no rows in this dataset.

## Interval calibration on test

| Tier | 80%: raw → conformal | Bond-bootstrap 95% CI | Width | Interval score (E4) | 95%: raw → conformal | Bond-bootstrap 95% CI | Width | Interval score (E4) |
|---|---|---|---:|---|---|---|---:|---|
| all | 0.766 → **0.796** | [0.791, 0.800] | 1.00 | **1.960** (1.976) | 0.936 → **0.948** | [0.946, 0.951] | 1.78 | **3.203** (3.250) |
| T1 | 0.754 → **0.796** | [0.788, 0.802] | 0.53 | **1.106** (1.111) | 0.939 → **0.950** | [0.947, 0.954] | 1.10 | **1.884** (1.908) |
| T2 | 0.772 → **0.791** | [0.784, 0.797] | 0.99 | **1.878** (1.899) | 0.935 → **0.946** | [0.941, 0.949] | 1.80 | **3.111** (3.152) |
| T3 | 0.773 → **0.800** | [0.794, 0.805] | 1.52 | **2.771** (2.791) | 0.934 → **0.948** | [0.945, 0.951] | 2.60 | **4.426** (4.498) |

- Every tier and level is inside its acceptance band (D35). All runtime invariants pass: order,
  finite-or-abstain, no look-ahead, batch independence, and train/serving parity on real rows.
  Abstention rate 0.0%; OOD rate 5.5%.
- **The interval score** is width plus 2/α × miss distance, a proper scoring rule. Paired
  E4 → E12 differences (95% CI) are lower everywhere, and significant except T1 at 80%:

  | | all | T1 | T2 | T3 |
  |---|---|---|---|---|
  | 80% | [−0.023, −0.010] | [−0.011, +0.000] | [−0.032, −0.012] | [−0.030, −0.013] |
  | 95% | [−0.073, −0.028] | [−0.046, −0.007] | [−0.084, −0.011] | [−0.102, −0.045] |
- **E10 → E12** (width cells only, same boosters): no change in interval score, 80%
  [−0.0003, +0.0005] and 95% [−0.0078, +0.0011]. What changed is conditional coverage (below).
- **Width tracks error:** Spearman correlation 0.66 between 80% width and absolute error.
- **Calibration cells:** 41 cells merged into 31 groups of at least 200 rows. T0 is empty and
  merges with the OOD cell, which has 7,183 calibration rows.

## Coverage by raw-width decile on test (what D42 changed)

| Raw 80% width decile | 0 (narrowest) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 (widest) | Mean abs. gap |
|---|---|---|---|---|---|---|---|---|---|---|---:|
| 80%, E10 | **0.751** | 0.802 | 0.799 | 0.796 | 0.791 | 0.797 | 0.809 | 0.798 | 0.798 | 0.803 | 0.0085 |
| 80%, **E12** | **0.783** | 0.796 | 0.792 | 0.789 | 0.787 | 0.797 | 0.800 | 0.797 | 0.801 | 0.807 | **0.0068** |
| 95%, E10 | 0.964 | 0.955 | 0.951 | 0.949 | 0.944 | 0.949 | 0.948 | 0.941 | 0.945 | **0.938** | 0.0056 |
| 95%, **E12** | 0.953 | 0.946 | 0.954 | 0.949 | 0.940 | 0.946 | 0.947 | 0.945 | 0.951 | **0.950** | **0.0034** |

The validation gain carried over to test. Narrow quotes are no longer 5 points under at 80%, and
the 95% intervals are closer to nominal at both ends.

## Slices on test (coverage 80 / 95)

| Slice | Rows | E4 | E10 | **E12** | E12 bond-bootstrap CI, 80 / 95 |
|---|---:|---|---|---|---|
| OOD-flagged | 7,425 | 0.768 / 0.932 | 0.806 / 0.946 | **0.806 / 0.946** | [0.794, 0.819] / [0.940, 0.953] |
| Maturity 0–2y | 21,201 | 0.813 / 0.956 | 0.781 / 0.949 | **0.784 / 0.943** | [0.767, 0.797] / [0.933, 0.950] |
| Maturity 5–10y | 46,606 | 0.783 / 0.944 | 0.796 / 0.948 | **0.796 / 0.951** | [0.788, 0.803] / [0.946, 0.954] |
| Maturity 10–20y | 6,981 | 0.778 / 0.937 | 0.796 / 0.944 | **0.797 / 0.951** | [0.775, 0.818] / [0.942, 0.962] |
| Maturity 20y+ | 10,972 | 0.782 / 0.941 | 0.801 / 0.948 | **0.802 / 0.954** | [0.789, 0.814] / [0.949, 0.959] |
| Coupon ≤ 3% | 4,803 (47 bonds) | 0.813 / 0.952 | 0.783 / 0.945 | **0.790 / 0.939** | [0.768, 0.811] / [0.929, 0.950] |
| Callable | 17,250 | 0.790 / 0.946 | 0.803 / 0.950 | **0.805 / 0.954** | [0.794, 0.815] / [0.948, 0.959] |
| Dealer trades | 57,518 | 0.795 / 0.944 | 0.790 / 0.942 | **0.791 / 0.942** | [0.785, 0.797] / [0.938, 0.945] |

## Evidence grades on test (liquidity-aware confidence, D39)

| Grade | Share | wMAE | MAE [bond-bootstrap CI] | Coverage 80 [CI] / 95 | Median 95% width |
|---|---:|---:|---|---|---:|
| strong | 43% | 0.195 | 0.142 [0.136, 0.148] | 0.789 [0.783, 0.795] / 0.948 | 0.95 |
| moderate | 41% | 0.508 | 0.465 [0.453, 0.478] | 0.798 [0.790, 0.805] / 0.947 | 2.33 |
| weak | 15% | 1.149 | 0.926 [0.888, 0.962] | 0.809 [0.799, 0.818] / 0.951 | 4.80 |

- The grades separate difficulty: their MAE CIs do not overlap, and weak quotes have 6.5× the MAE
  of strong ones.
- Intervals stay near nominal in every grade, so the system widens rather than abstains. The
  grade says how much to trust the point estimate. It is not a probability.

## Error analysis and failure cases (test; analysis only, no tuning)

| Slice | Rows | wMAE | Coverage 80 / 95 | Median 95% width |
|---|---:|---:|---|---:|
| Customer buy | 48,449 | 0.653 | 0.799 / 0.954 | 2.12 |
| Customer sell | 28,861 | 0.714 | 0.798 / 0.951 | 2.07 |
| Dealer | 57,518 | 0.711 | 0.791 / 0.942 | 1.28 |
| In distribution | 127,403 | 0.585 | 0.795 / 0.948 | 1.71 |
| OOD-flagged | 7,425 | 1.349 | 0.806 / 0.946 | 4.91 |
| Callable | 17,250 | 0.826 | 0.805 / 0.954 | 2.40 |
| Maturity 0–2y | 21,201 | 0.317 | **0.784 / 0.943** | 1.01 |
| Coupon ≤ 3% | 5,347 | 0.376 | 0.789 / **0.936** | 1.01 |
| Within-bond first / middle / last third | ~45k each | 0.767 / 0.698 / 0.612 | 0.791 / 0.794 / 0.801 | 1.82 / 1.80 / 1.71 |

1. **Short maturities remain slightly under-covered** (0.784 at 80%; the CI upper end 0.797 is
   below 0.80). E4's additive calibration over-covered them (0.813); normalized scores (D38)
   overshot, and width cells (D42) won back only part of it. Width cells fixed narrow quotes as a group, but maturity is not a cell: quotes
   of the same width can still differ by maturity. Low coupons (47 bonds) are at 0.936 at 95%,
   with a CI that only just reaches 0.95.
2. **Dealer prints are under-covered at 95%** (0.942, CI [0.938, 0.945]). Dealer trades sit
   between the customer bid and ask, and the model gives them the narrowest intervals.
3. **OOD rows remain the hardest point estimates** (2.3× the error). Their intervals are
   calibrated, and they are always graded weak.
4. **Heavy tails:** the error distribution has excess kurtosis of about 118 on validation. The
   top 1% of rows by weighted error carry about 40% of it.
5. **Time stability:** with no calendar time in the data, within-bond order is the only time
   axis. Coverage is stable across each bond's thirds (0.791 → 0.801 at 80%), and errors fall
   later in a bond's life as history fills in.

## System-level effects
- **API:** `/v1/price` returns `confidence` (evidence grade, width percentile, last-trade age,
  history depth) and a fixed-income view (curve and fair yield, spread vs curve in bp, modified
  duration, DV01; docs/API.md). `/v1/models/current` reports `data_source` (`kaggle` or
  `synthetic`), and the UI shows it as a banner.
- **Model and report versioning:** artifacts trained on a different feature set are refused at
  load (`ModelNotReady`). Older calibrators load with their own cells (tier, or tier + OOD).
  Report plots are served only when `metrics.json` beside them names the loaded model version.
- **Latency** (i5-11400H; `reports/kaggle/full/latency.json`, `reports/latency.json`):

| Path | Real-data model (median booster 3,392 trees) | Synthetic `make run` model (250 trees) |
|---|---:|---:|
| Single quote with TreeSHAP, p50 / p95 | 67.7 / 80.4 ms | 7.4 / 11.1 ms |
| Single quote, `explain=false`, p50 / p95 | **4.4 / 6.3 ms** | 2.8 / 3.5 ms |
| 1,000-quote batch, no SHAP | 246 ms | 93 ms |
| HTTP `/v1/price/batch`, 1,000 items (in-process / real socket) | 421 ms / 410–550 ms | 251 ms / — |
| Server memory after a 1,000-item batch (RSS / peak) | 227 / 233 MB | — |

  TreeSHAP sets the single-quote cost: about 4 ms on the synthetic model and about 60 ms on the
  real one. With `?explain=false`, a quote stays under 10 ms on both. The synthetic p95 with
  SHAP is 10.1–11.1 ms, slightly over the 10 ms target.

## Limitations
- **The data is 2012 US corporate bonds, not Indian bonds.** The model is not calibrated to the
  Indian market or to any other period. The method transfers; the fitted numbers do not.
- **No issuer, sector, rating or timestamps.** Performance by credit rating or issuer cannot be
  measured. Coupon is the only credit proxy. There is no real-data drift study, so ACI is
  validated only on the synthetic regime shift.
- **Coverage is marginal within each calibration cell** (tier × width decile, or OOD). It is not
  guaranteed per bond, per maturity or per grade. Short maturities (0.784 at 80%) and dealer
  prints (0.942 at 95%) remain slightly under nominal.
- **Exchangeability across bonds is assumed.** Calibration and test bonds come from the same
  period. A market-wide shift between calibration and use would break coverage until ACI adapts.
- **Finer cells cost ACI headroom.** Each width cell has fewer calibration rows than a whole tier,
  so under a large shock ACI reaches its quantile limit sooner and abstains more. On the
  synthetic ×2.5 shock it abstained on 4.4% of post-shift quotes, against 1.8% with tier cells.
- **The yield view is a semiannual bullet approximation:** no accrued interest, no stub period,
  no call option. For callable bonds, spread and DV01 are to-maturity figures, not
  option-adjusted. Callable pricing is learned only as an average effect of the `is_callable`
  feature.
- **Valuation time is report time:** `reporting_delay` is a feature (D43). Removing it costs
  accuracy in every tier (E11).
- **Demo inputs:** real training rows almost always carry 10 history trades. A request with a
  short history can therefore be flagged OOD on the real model. One sell out of one trade gives
  `hist_frac_sell` = 1.0, above its 99.5th percentile. Such quotes are graded weak.
- **No labels for the competition's own test set,** so there is no leaderboard comparison.
