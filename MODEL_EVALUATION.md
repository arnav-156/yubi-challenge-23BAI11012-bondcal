# Model evaluation (real data)

Final model: experiment **E10** ([EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)). It combines:
- the fixed-income features (43 in total);
- normalized Mondrian CQR with an out-of-distribution calibration cell;
- a per-quote evidence grade.

It was trained with
`uv run bondcal run-all --profile full --reports reports/kaggle/full --artifacts artifacts_kaggle`
and has model version `30f9f33b804d`. The previous model (E4, `6614ab111a0a`) is shown for
comparison; its numbers come from the same test split and are recorded in git history.

- **Data:** Kaggle Benchmark Bond Trade Price Challenge, 762,296 clean rows
  ([DATASETS.md](DATASETS.md), [DATA_ANALYSIS.md](DATA_ANALYSIS.md)).
- **Splits:** bond-grouped. Train is 464,443 rows (60% of bonds) and calibration 163,025 (20%).
  The test set is **134,828 trades on 747 bonds** that no model has seen.
- **Test discipline:** every decision was made on validation. The test split was read once for
  E4 and once for E10, for reporting only. No setting was changed after either read.
- **Raw outputs:** in `reports/kaggle/full/`: `metrics.json`, `invariants.json`, `slices.json`
  (from `scripts/test_slices.py`), `latency.json`, and the plots.

## Point accuracy on test (weighted MAE, competition weights)

| Tier | Rows | **bondcal E10** | E4 | Last trade | Curve price | Curve + last residual | Curve + decayed residual | Lift vs best baseline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 134,828 | **0.6934** | 0.6986 | 1.1203 | 1.1209 | 1.1589 | 1.1310 | **+38.1%** |
| T1 (most liquid) | 43,570 | **0.2411** | 0.2411 | 0.3724 | 0.8941 | 0.3729 | 0.3889 | +35.2% |
| T2 | 41,171 | **0.3958** | 0.4006 | 0.6738 | 0.8145 | 0.6838 | 0.6496 | +39.1% |
| T3 (least liquid) | 50,087 | **0.7188** | 0.7240 | 1.1588 | 1.1450 | 1.1999 | 1.1720 | +37.2% |

- The financial baseline is kept and beaten in every tier. The curve (discounted-cash-flow) price
  is the model's anchor: it predicts the residual from the curve.
- **Raw-quantile pinball loss:** q.025 0.0415 · q.10 0.1001 · q.50 0.1972 · q.90 0.0964 ·
  q.975 0.0393, lower than E4 at every quantile.
- **T0 (no history):** no rows in this dataset.

## Interval calibration on test

| Tier | 80%: raw → conformal | Bond-bootstrap 95% CI | Width | Interval score (E4) | 95%: raw → conformal | Bond-bootstrap 95% CI | Width | Interval score (E4) |
|---|---|---|---:|---|---|---|---:|---|
| all | 0.766 → **0.795** | [0.791, 0.800] | 1.00 | **1.960** (1.976) | 0.936 → **0.948** | [0.945, 0.950] | 1.79 | **3.206** (3.250) |
| T1 | 0.754 → **0.795** | [0.786, 0.803] | 0.54 | **1.106** (1.111) | 0.939 → **0.950** | [0.947, 0.953] | 1.10 | **1.883** (1.908) |
| T2 | 0.772 → **0.790** | [0.783, 0.796] | 0.99 | **1.878** (1.899) | 0.935 → **0.944** | [0.940, 0.948] | 1.80 | **3.117** (3.152) |
| T3 | 0.773 → **0.800** | [0.794, 0.805] | 1.49 | **2.770** (2.791) | 0.934 → **0.948** | [0.945, 0.951] | 2.58 | **4.430** (4.498) |

- Every tier and level is inside its acceptance band (D35). All runtime invariants pass: order,
  finite-or-abstain, no look-ahead, batch independence, and train/serving parity on 198 real rows
  (max diff 0.0). Abstention rate 0.0%, OOD rate 5.5%.
- **The interval score** (width plus 2/α × miss distance, a proper scoring rule) is lower in
  every tier and at both levels, and widths are about the same.
- **Width tracks error:** the Spearman correlation between 80% width and absolute error is 0.66.
- **Calibration cells used:** T1, T2, T3, and OOD (7,183 calibration rows). T0 is empty, so it
  is merged into the OOD cell.

## Where the changes helped most (test coverage 80 / 95)

| Slice | Rows | E4 | **E10** |
|---|---:|---|---|
| OOD-flagged | 7,425 (E4: 6,096) | 0.768 / 0.932 | **0.806 / 0.946** |
| Maturity 10–20y | 6,981 | 0.778 / 0.937 | **0.796 / 0.944** |
| Maturity 20y+ | 10,972 | 0.782 / 0.941 | **0.801 / 0.948** |
| Maturity 5–10y | 46,606 | 0.783 / 0.944 | **0.796 / 0.948** |
| Callable | 17,250 | 0.790 / 0.946 | **0.803 / 0.950** |

## Evidence grades on test (liquidity-aware confidence, D39)

| Grade | Share | wMAE | MAE | Coverage 80 / 95 | Median 95% width |
|---|---:|---:|---:|---|---:|
| strong | 43% | 0.193 | 0.142 | 0.788 / 0.952 | 0.96 |
| moderate | 41% | 0.503 | 0.464 | 0.800 / 0.945 | 2.31 |
| weak | 15% | 1.149 | 0.926 | 0.804 / 0.941 | 4.53 |

- The grade separates well-supported quotes from weakly supported ones: weak quotes have
  6.5 times the MAE of strong ones.
- The intervals stay close to nominal in every grade, so the system widens instead of abstaining.
  The grade is a label for how much to trust the point estimate, not a probability.

## Error analysis and failure cases (test; analysis only, no tuning)

| Slice | Rows | wMAE | Coverage 80 / 95 | Median 95% width |
|---|---:|---:|---|---:|
| Customer buy | 48,449 | 0.653 | 0.799 / 0.952 | 2.11 |
| Customer sell | 28,861 | 0.714 | 0.800 / 0.952 | 2.08 |
| Dealer | 57,518 | 0.711 | 0.790 / 0.942 | 1.29 |
| In distribution | 127,403 | 0.585 | 0.795 / 0.948 | 1.73 |
| OOD-flagged | 7,425 | 1.349 | 0.806 / 0.946 | 4.91 |
| Callable | 17,250 | 0.826 | 0.803 / 0.950 | 2.39 |
| Maturity 0–2y | 21,201 | 0.317 | **0.781** / 0.949 | 1.01 |
| Coupon ≤ 3% | 5,347 | 0.376 | **0.783 / 0.942** | 1.02 |
| Within-bond first / middle / last third | ~45k each | 0.767 / 0.698 / 0.612 | 0.791 / 0.794 / 0.802 | 1.84 / 1.81 / 1.73 |

1. **Narrow quotes are now slightly under-covered at 80%** (short maturities 0.781, low coupons
   0.783). Normalized CQR removed the old over-coverage of narrow quotes, and on test it slightly
   overshoots for them. 95% coverage is unaffected. This is the cost of the change, and it is
   smaller than what it fixed (OOD and long maturities).
2. **Dealer prints are under-covered at 95%** (0.942), most likely because dealer trades have
   the narrowest intervals.
3. **OOD rows remain the hardest point estimates** (2.3× the error), but their intervals are now
   calibrated, and they are always graded weak.
4. **Heavy tails:** the error distribution has excess kurtosis of about 118 on validation. The top
   1% of rows by weighted error carry about 40% of it.
5. **Time stability:** with no calendar time in the data, within-bond order is the only time axis
   (verified: 100% of validation rows chain to the previous trade of their bond). Coverage is
   stable across thirds (0.791 → 0.802 at 80%), and errors fall later in each bond's life as
   history fills in.

## System-level effects
- **API:** `/v1/price` now also returns `confidence` (evidence grade, width percentile, last-trade
  age, history depth) and a fixed-income view in `explanation` (curve and fair yield, spread vs
  curve in bp, modified duration, DV01). See docs/API.md.
- **Model versioning:** artifacts trained on a different feature set are refused at load
  (`ModelNotReady`: retrain). Models from before D41 still load and calibrate without the OOD
  cell.
- **Latency** (i5-11400H, `reports/kaggle/full/latency.json` and `reports/latency.json`):

| Path | Real-data model (median booster 3,392 trees) | Synthetic `make run` model (250 trees) |
|---|---:|---:|
| Single quote with TreeSHAP, p50 / p95 | 67.0 / 80.7 ms | 7.7 / 11.1 ms |
| Single quote, `explain=false`, p50 / p95 | **4.4 / 6.8 ms** | 2.5 / 4.3 ms |
| 1,000-quote batch, no SHAP | 267 ms | 84 ms |
| HTTP `/v1/price/batch`, 1,000 items | 409 ms | 227 ms |

  TreeSHAP is about 4 ms on the synthetic model and about 60 ms on the real one, so it sets the
  single-quote cost; `?explain=false` stays well under 10 ms on both. The synthetic p95 with
  SHAP measured 10.1–11.1 ms over three runs this phase, against 8.6 ms before. That is now
  slightly over the 10 ms target. The 43 features and the yield solve add about 1 ms per quote.
  An early-exit Newton solver (0.1 ms per call, down from 0.6 ms) recovered part of it.

## Limitations
- **The data is 2012 US corporate bonds, not Indian private placements.** The method transfers;
  the numbers do not.
- **No issuer, sector, rating or timestamps.** Performance by credit rating and by issuer cannot
  be measured. Coupon is the only credit proxy, and it is reported above. There is no real-data
  drift study: ACI is validated on the synthetic regime shift.
- **Coverage is marginal within each calibration cell** (tier or OOD). It is not guaranteed per
  bond, per maturity or per grade, although the slices above stay close to nominal.
- **The yield view is a semiannual bullet approximation.** Accrued interest and call options are
  ignored, so for callable bonds the spread and DV01 are yield-to-maturity figures, not
  option-adjusted.
- **No labels for the competition's own test set,** so there is no leaderboard comparison.
