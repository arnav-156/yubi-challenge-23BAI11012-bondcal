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

## Adopted
E4: side-specific features in `src/bondcal/features/` (now 38 features) and `n_estimators = 4000`
in `configs/full.toml`. The synthetic `sample` profile keeps its 250-tree budget for the
3-minute Docker run.

## Not tried, and why
- **Different model families (NN, QRF):** the blueprint fixes LightGBM quantiles (D4), and the
  coverage guarantee comes from conformal calibration, whatever the model.
- **Target winsorising:** quantile loss is already robust to the tails, and dropping hard rows
  would flatter the metrics.
- **Tuning on test, or seed-averaging to chase test noise:** excluded by design.
