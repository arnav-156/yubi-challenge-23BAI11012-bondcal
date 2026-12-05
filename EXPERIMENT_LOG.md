# Experiment log (real data: Kaggle Benchmark Bond Trade Price Challenge)

Every decision below was made on the **validation split**: 20% of the outer-train bonds,
106,020 rows. The test split was read once, at the end ([MODEL_EVALUATION.md](MODEL_EVALUATION.md)).
Splits and cleaning are described in [DATA_ANALYSIS.md](DATA_ANALYSIS.md).

- **Harness:** `uv run python scripts/experiment.py NAME [model_key=value ...]` appends one JSON
  line to `reports/kaggle/experiments.jsonl` (full config, seeds, metrics) and saves the
  validation predictions to `data/kaggle/experiments/NAME.npz`, which is gitignored.
- **Decision rule:** `uv run python scripts/compare.py BASE CANDIDATE` gives a paired bond-level
  bootstrap (2,000 resamples of whole validation bonds) of the weighted-MAE difference. A change
  is kept only if the 95% interval excludes 0 in its favour, overall and in no tier against it.
  Coverage must stay inside the band in every tier.
- **Fixed for every run:** profile `configs/full.toml` (seed 42; learning rate 0.05; 63 leaves;
  min_child_samples 100; bagging 0.8; feature fraction 0.8; λ₂ = 1; early stopping 50 on a
  bond-grouped internal split), conformal min_n 200, `num_threads=6`.
- **Reproducibility check:** E0 and E2 were rerun from scratch and reproduced every metric to
  6 decimals.

Best rule-based baseline on validation: last trade, wMAE 1.1121 (T1 0.3838, T2 0.6314,
T3 1.1578).

## Runs

| Run | Change | wMAE all | T1 | T2 | T3 | Coverage 80 / 95 | Median width 80 / 95 | Mean pinball | Median-model trees | Fit s |
|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|
| E0 | Baseline: pipeline as shipped (33 features, ≤ 600 trees) | 0.7134 | 0.2484 | 0.3953 | 0.7552 | 0.798 / 0.949 | 0.945 / 1.691 | 0.0900 | 600 (cap) | 75 |
| E1 | Train with the evaluation weights | 0.7255 | 0.3873 | 0.4209 | 0.7642 | 0.803 / 0.953 | 1.218 / 2.345 | 0.1079 | 290 | 91 |
| E2 | Tree budget 600 → 2,000 | 0.7056 | 0.2421 | 0.3891 | 0.7472 | 0.800 / 0.949 | 0.939 / 1.691 | 0.0892 | 2000 (cap) | 110 |
| E3 | + 5 side-specific history features | 0.7097 | 0.2346 | 0.3896 | 0.7518 | 0.798 / 0.949 | 0.920 / 1.665 | 0.0884 | 599 | 85 |
| **E4** | **E3 features + budget 4,000** | **0.6997** | **0.2295** | **0.3819** | **0.7415** | 0.798 / 0.949 | **0.913 / 1.665** | **0.0876** | 2587 | 137 |
| E5 | E4 + 127 leaves | 0.7014 | 0.2278 | 0.3822 | 0.7434 | 0.798 / 0.948 | 0.909 / 1.673 | 0.0876 | 2188 | 178 |
| E6 | E4 + min_child_samples 400 | 0.7009 | 0.2298 | 0.3825 | 0.7428 | 0.799 / 0.949 | 0.914 / 1.643 | 0.0872 | 3094 | 222 |
| E7 | E4 at learning rate 0.1 | 0.7034 | 0.2308 | 0.3853 | 0.7452 | 0.798 / 0.949 | 0.919 / 1.674 | 0.0880 | 1184 | 77 |
| E8 | E4 at learning rate 0.2 | 0.7093 | 0.2338 | 0.3883 | 0.7515 | 0.799 / 0.950 | 0.936 / 1.685 | 0.0890 | 740 | 51 |
| **E9** | **E4 + fixed-income features** (curve yield, modified duration, spread-space residuals in bp, reference volatility; 43 features) and normalized CQR | **0.6959** | **0.2284** | **0.3766** | **0.7379** | 0.798 / 0.947 | 0.938 / 1.667 | **0.0866** | 2722 | 159 |
| E10 | E9 + OOD calibration cell | 0.6959 | 0.2284 | 0.3766 | 0.7379 | 0.798 / 0.947 | 0.938 / 1.666 | 0.0866 | 2722 | 141 |
| E11 | E10 with `reporting_delay` held at 0 (feature-availability audit) | 0.7056 | 0.2381 | 0.3889 | 0.7473 | 0.801 / 0.949 | 0.962 / 1.725 | 0.0890 | 2386 | 122 |
| **E12** | **E10 + tier × width-decile calibration cells (D42)** (the final configuration; same boosters, so point metrics equal E10) | **0.6959** | **0.2284** | **0.3766** | **0.7379** | 0.798 / 0.948 | — | **0.0866** | 2722 | — |

## Paired comparisons (Δ wMAE = candidate − base, 95% bond-bootstrap interval)

| Comparison | all | T1 | T2 | T3 | Verdict |
|---|---|---|---|---|---|
| E0 → E2 (more trees) | [−0.0101, −0.0054] | [−0.0075, −0.0052] | [−0.0074, −0.0052] | [−0.0107, −0.0055] | Better |
| E0 → E3 (side features) | [−0.0079, +0.0005] | [−0.0178, −0.0109] | [−0.0078, −0.0040] | [−0.0082, +0.0016] | Better in T1/T2; neutral overall |
| E0 → E4 | [−0.0187, −0.0089] | [−0.0233, −0.0156] | [−0.0161, −0.0110] | [−0.0194, −0.0086] | **Better everywhere** |
| E2 → E4 (features, given more trees) | [−0.0100, −0.0019] | [−0.0163, −0.0100] | [−0.0092, −0.0054] | [−0.0102, −0.0014] | **Better everywhere** |
| E4 → E5 (127 leaves) | [−0.0007, +0.0042] | [−0.0026, −0.0010] | [−0.0010, +0.0015] | [−0.0008, +0.0048] | No overall gain; slower. Rejected |
| E4 → E6 (stronger regularisation) | [−0.0009, +0.0036] | [−0.0003, +0.0010] | [−0.0003, +0.0015] | [−0.0013, +0.0039] | No gain. Rejected |
| E4 → E7 (lr 0.1) | [+0.0009, +0.0065] | [+0.0004, +0.0023] | [+0.0021, +0.0048] | [+0.0005, +0.0070] | Worse; half the trees |
| E4 → E8 (lr 0.2) | [+0.0057, +0.0135] | [+0.0029, +0.0061] | [+0.0049, +0.0084] | [+0.0056, +0.0143] | Worse |
| E4 → E9 (fixed-income features) | [−0.0070, −0.0005] | [−0.0022, +0.0000] | [−0.0071, −0.0033] | [−0.0073, −0.0000] | **Better overall, T2, T3; neutral T1.** Adopted |
| E9 → LightGBM on a spread-space target (residual / DV01) | [+0.0013, +0.0141] | [+0.0011, +0.0058] | [+0.0028, +0.0074] | [+0.0004, +0.0150] | Worse everywhere. Rejected |
| E9 → XGBoost median (same features, early stopping) | [−0.0009, +0.0057] | [+0.0006, +0.0033] | [+0.0004, +0.0025] | [−0.0013, +0.0062] | Worse in T1/T2. Rejected |
| E9 → CatBoost median | [−0.0014, +0.0076] | [+0.0049, +0.0080] | [+0.0001, +0.0037] | [−0.0017, +0.0081] | Worse in T1/T2. Rejected |
| E10 → E11 (`reporting_delay` = 0) | [+0.0065, +0.0131] | [+0.0076, +0.0118] | [+0.0091, +0.0149] | [+0.0060, +0.0127] | Worse everywhere: the feature stays (D43) |
| E9 → mean of LightGBM + XGBoost + CatBoost | [−0.0045, −0.0001] | [−0.0015, +0.0001] | [−0.0024, −0.0008] | [−0.0050, +0.0000] | Better by 0.3%, for two new dependencies and ~3× scoring and SHAP cost. Rejected on cost |

## What each experiment taught
- **E1, weights:** training on the evaluation weights shrinks the effective sample size (weights
  range 0.013–43). Every booster stopped early, T1 fell below the last-trade baseline, and
  intervals widened by 30–40%. Rejected; the training code was reverted, so no unused option
  remains.
- **E2, capacity:** E0's median model hit the 600-tree cap; the data supports far more trees.
- **E3, side features:** the most recent residual *of the same trade type*, its age, and the most
  recent dealer / customer-buy / customer-sell residuals. Dealer and customer prints sit on
  different sides of the bid/ask. The gain is largest where trading is busy (T1 −5.6%) and
  intervals narrow everywhere (T1 95%: 1.132 → 1.069). With more trees (E4) it also helps T3.
- **E5/E6:** capacity in leaves or leaf size is saturated.
- **E7/E8:** a higher learning rate buys fewer trees, and so cheaper TreeSHAP (about 16 µs per
  tree), at a significant accuracy cost. Recorded as the latency/accuracy trade-off in
  MODEL_EVALUATION.md.
- **Coverage:** every run kept 80/95 coverage at 0.798–0.803 / 0.948–0.953 on validation.
  Conformal calibration does its job whatever the point model is.

## Calibration experiments (boosters fixed, only the conformal step changes)
`scripts/cache_dev.py` trains the E4 configuration once on train_e and caches raw quantiles for
calib and val. `scripts/uq_experiments.py` then compares calibration rules in seconds
(`reports/kaggle/uq_experiments.json`). "Conditional error" is the mean absolute gap between
coverage and nominal over 9 slice families (tier, raw-width decile, maturity, coupon, trade type,
callable, curve move, history dispersion, within-bond time third; slices ≥ 1,000 rows).

| Variant | Coverage 80 / 95 | Interval score 80 / 95 | Conditional error 80 / 95 | Δ interval score 95 vs U0 (95% CI) |
|---|---|---|---|---|
| U0 additive CQR per tier (previous) | 0.798 / 0.949 | 1.808 / 2.975 | 0.0109 / 0.0066 | — |
| **U1 normalized CQR per tier** | 0.800 / 0.950 | 1.807 / 2.965 | **0.0071 / 0.0045** | **[−0.0160, −0.0051]** |
| U2 additive, tier × maturity | 0.800 / 0.950 | 1.808 / 2.973 | 0.0095 / 0.0053 | [−0.0119, +0.0064] |
| U3 normalized, tier × maturity | 0.800 / 0.950 | 1.808 / 2.966 | 0.0081 / 0.0047 | [−0.0195, +0.0005] |
| U4 normalized, one group | 0.800 / 0.950 | 1.807 / 2.968 | 0.0075 / 0.0050 | [−0.0115, −0.0035] |
| **U5 = U1 + OOD cell** | 0.800 / 0.950 (OOD rows 0.820 / 0.950, was 0.801 / 0.941) | 1.807 / 2.962 | — | vs U1: [−0.0049, −0.0009] |

- **Why U1 works:** the additive correction adds one constant per tier, so narrow quotes got
  relatively too much (narrowest width decile: 80% coverage 0.846) and wide ones too little
  (0.77–0.79). Scaling the correction by the row's own raw width removes most of that.
- **Evidence grades (validation, U1):** strong / moderate / weak hold 47% / 42% / 11% of rows,
  with MAE 0.14 / 0.46 / 0.95 and 80% coverage 0.795 / 0.802 / 0.811. The grade tells the user
  how well supported a price is, while the intervals stay valid in every grade.

### Round 2: narrow-quote under-coverage (E10 boosters, `scripts/uq_round2.py`)
After D38, the narrowest raw-width decile was under-covered at 80% on validation (0.737), and on
test so were short maturities and strong-grade quotes. Same protocol as above, rebuilt on the
E10 dev model (`reports/kaggle/uq_round2.json`). "Narrowest decile" is the 80% coverage gap in the
narrowest raw-width decile.

| Variant | Coverage 80 / 95 | Interval score 80 / 95 | Conditional error 80 / 95 | Narrowest decile (80%) | Δ interval score vs V1, 80 / 95 (95% CI) |
|---|---|---|---|---|---|
| V1 normalized, tier + OOD cells (E10) | 0.798 / 0.948 | 1.788 / 2.909 | 0.0092 / 0.0045 | −0.063 | — |
| V2 scale = width^0.5 | 0.798 / 0.947 | 1.788 / 2.913 | 0.0084 / 0.0047 | −0.032 | [−0.0006, +0.0012] / **worse** [+0.0018, +0.0072] |
| V3 scale = width^0.75 | 0.798 / 0.947 | 1.788 / 2.911 | 0.0084 / 0.0046 | −0.048 | [−0.0005, +0.0004] / **worse** [+0.0005, +0.0033] |
| V4 additive, tier + OOD cells | 0.797 / 0.948 | 1.789 / 2.920 | 0.0096 / 0.0057 | — | [−0.0001, +0.0032] / **worse** [+0.0065, +0.0174] |
| V5 cells × width tercile | 0.798 / 0.948 | 1.788 / 2.906 | 0.0093 / 0.0049 | −0.058 | [−0.0004, +0.0002] / [−0.0078, +0.0008] |
| V7 width-decile cells + OOD (no tiers) | 0.799 / 0.948 | 1.788 / 2.910 | 0.0079 / 0.0042 | −0.027 | [−0.0003, +0.0004] / [−0.0043, +0.0054]; per-tier coverage drifts (T2 +0.005, T3 −0.006 at 80%) |
| **V8 tier × width decile + OOD (adopted, D42)** | 0.798 / 0.948 | 1.788 / 2.909 | **0.0076 / 0.0043** | **−0.027** | [−0.0001, +0.0006] / [−0.0053, +0.0045] |
| V9 additive width-decile cells | 0.798 / 0.948 | 1.789 / 2.916 | 0.0077 / 0.0042 | −0.030 | **worse** [+0.0006, +0.0024] / **worse** [+0.0016, +0.0127] |

- V8 conditions on something known at prediction time, so the guarantee holds per cell. It
  halves the narrow-quote miss and keeps per-tier coverage (T1 / T2 / T3 at 80%: 0.794 / 0.800 /
  0.801). About 2.7 points of under-coverage remain in the narrowest decile: the raw width is
  only a proxy for difficulty there.
- The integrated version (`fit_calibrator`) reproduces V8 on validation exactly (coverage 0.7979
  / 0.9480, interval score 1.7882 / 2.9087).

## Adopted
- **E4:** side-specific features and `n_estimators = 4000` in `configs/full.toml`.
- **E9/E10:** fixed-income features (43 in total), normalized CQR (D38), the evidence grade
  (D39) and the OOD calibration cell (D41).
- **E12:** tier × width-decile calibration cells (D42). The synthetic `sample` profile keeps its 250-tree
  budget for the 3-minute Docker run.
- Model-family script: `uv run --with xgboost --with catboost python scripts/model_families.py
  lgb|lgb_bp|xgb|cat` (XGBoost 3.4.1, CatBoost 1.2.10; experiment-only, not project
  dependencies). Each family uses the same features, early-stopping bonds and 4,000-round budget.

## Not tried, and why
- **Neural nets, quantile forests:** XGBoost and CatBoost (closest alternatives on tabular data)
  did not beat LightGBM; the coverage guarantee comes from conformal calibration whatever the model.
- **Comparable-bond valuation and issuer/rating effects:** the data has no issuer, sector,
  rating or calendar time, so "comparable bonds trading at the same moment" cannot be built
  without leakage. The closest proxies (coupon, maturity, callability) are already features.
- **Hyperparameter search beyond E5–E8:** leaves, leaf size and learning rate were all saturated
  or worse; a wider search would be tuning noise on one validation split.
- **Target winsorising:** quantile loss is already robust to the tails, and dropping hard rows
  would flatter the metrics.
- **Tuning on test, or seed-averaging to chase test noise:** excluded by design.
