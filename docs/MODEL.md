# Model: methodology, features, evaluation, assumptions

This is the reference for *how* bondcal values a bond. Results are in
[MODEL_EVALUATION.md](../MODEL_EVALUATION.md) (test) and [EXPERIMENT_LOG.md](../EXPERIMENT_LOG.md)
(validation); design choices are in [DECISIONS.md](DECISIONS.md).

**Scope.** The real-data model is trained on the Kaggle Benchmark Bond Trade Price Challenge:
**US corporate bond trades from 2012**. It is **not calibrated to the Indian market**, nor to any
other market or period. The method transfers; the fitted numbers do not. The Docker demo trains on
synthetic data and is labelled as such in the UI and in `/v1/models/current` (`data_source`).

## 1. What is predicted

- **Target:** the residual y = trade_price − curve_based_price, in price points (% of par).
  The curve-based price is a discounted-cash-flow price supplied with each trade; the model
  learns how real trades deviate from it.
- **Point price:** curve price + the predicted median residual.
- **Intervals:** 80% and 95% prediction intervals for the *trade price*, from five quantile
  models (q = 0.025, 0.10, 0.50, 0.90, 0.975), conformally calibrated (section 4).

## 2. Inputs and valuation time

One quote needs the bond's static terms (coupon, maturity, callable flag), the trade's context
(size, type, reporting delay), the current curve price, and up to 10 previous trades of the same
bond (price, size, type, age, curve price at the time). **The valuation time is when the trade is
reported**, as in the Kaggle task: `reporting_delay` is known then and is a feature (D43). An API
caller pricing a hypothetical trade leaves it at 0, which is in the training range.

Every feature is a pure function of that one row (no cross-row state), and the same function
builds training and serving features (a test checks parity). Nothing from after the trade is used.

## 3. Features (43; `src/bondcal/features/names.py`)

| Group | Features | Definition |
|---|---|---|
| Static | `current_coupon`, `time_to_maturity`, `is_callable` | As given (coupon %, years, 0/1) |
| Trade context | `log_size`, `reporting_delay`, `side_sign`, `size_x_side`, `tt_buy`, `tt_sell`, `tt_dealer` | log trade size; seconds to report; +1 customer buy / −1 customer sell / 0 dealer; side × log size; trade-type one-hot |
| Liquidity | `n_hist`, `log_dt_last`, `mean_log_gap` | Trades in the history (0–10); log(1 + seconds since the last trade); mean log gap between history trades |
| Market move | `ref_move`, `ref_move_rel`, `last_vs_ref` | Curve price now − curve price at the last trade (absolute, relative); last trade price − curve price now |
| Residual history | `res_1` … `res_10`, `res_decay`, `res_mean`, `res_std` | Residual (price − curve price) of each previous trade; exponentially decayed mean with τ = median trade gap on training rows; mean; std (≥ 2 trades) |
| History sides | `hist_frac_buy`, `hist_frac_sell`, `last_side`, `last_log_size` | Share of customer buys / sells in the history; side and log size of the last trade |
| Side-specific | `res_same_type`, `log_dt_same_type`, `res_last_dealer`, `res_last_buy`, `res_last_sell` | Latest residual (and its age) of a trade of the same type; latest dealer / customer-buy / customer-sell residual (dealer and customer prints sit on different sides of the bid/ask) |
| Fixed income | `ytm_ref`, `mod_duration`, `spread_last_bp`, `spread_same_type_bp`, `ref_vol` | Yield (%) and modified duration at the curve price; last-trade and same-type residuals in spread bp (−10⁴ × residual / (D × curve price)); mean absolute curve-price change across the history |

Missing history gives NaN, which LightGBM routes natively. Liquidity tiers: **T0** = no history;
**T1/T2/T3** = tertiles of `log_dt_last` fitted on training rows (T1 most liquid).

## 4. Models and calibration

- **Quantile models:** five LightGBM boosters (quantile loss), 63 leaves, learning rate 0.05,
  up to 4,000 trees with early stopping (50 rounds) on 10% of the training bonds, held out whole.
  Quantile crossing is fixed by sorting (`crossing_fixed`).
- **Normalized Mondrian CQR** (D38, D41, D42), fitted on calibration bonds disjoint from the
  training bonds:
  - score s = max(q_lo − y, y − q_hi) / max(q_hi − q_lo, 0.02);
  - cells = liquidity tier × decile of the raw 80% width, plus one cell for out-of-distribution
    rows (any continuous feature outside its training range); small cells merge to ≥ 200 rows;
  - interval = [q_lo − Q·w, q_hi + Q·w], with Q the conformal quantile of the row's cell and w
    the raw width; then widened to contain the point and nested (95% ⊇ 80%).
- **Guarantee:** if bonds are exchangeable within a cell, P(y ∈ interval) ≥ level, marginally
  within each cell. It is not a per-bond or per-quote guarantee.
- **Adaptive Conformal Inference** (optional, per tier and level) adjusts the quantile level
  from realised trades posted to `/v1/observations`.
- **Evidence grade** (D39): percentile of the quote's calibrated 80% width among calibration
  rows: ≤ 50 strong, ≤ 90 moderate, else weak; OOD caps it at weak. It ranks how well supported a
  price is. It is a label, not a probability.
- **Abstention:** if a cell has too few calibration rows for a level, or the output is
  non-finite or disordered, the quote abstains with a reason instead of returning a fake interval.

## 5. Yield, spread, duration and DV01 conventions

Reported in `explanation` for context; they are not model inputs beyond the features above.

- Semiannual **bullet** yield-to-maturity from price (% of par), annual coupon and maturity,
  solved by Newton's method; yields outside [0.01%, 100%] are reported as null.
- n = 2 × maturity coupon periods, possibly fractional: **no stub-period or accrued-interest
  handling, no day count**. Treat these figures as approximations.
- `modified_duration` is computed at the curve price. `dv01` = duration × fair price / 10,000,
  in price points per 100 par per 1 bp. `spread_vs_curve_bp` = fair yield − curve yield.
- **Callable bonds:** the call option is **not modelled**. `is_callable` is a feature, so the
  price residual learns the average effect, but yields, spreads, duration and DV01 are
  to-maturity figures, not yield-to-worst or option-adjusted. The UI says so on callable quotes.

## 6. Evaluation methodology

- **Splits are bond-grouped:** 60% / 20% / 20% of bonds (seed 42) for training, calibration and
  test. No bond appears in two splits. For model selection, the training bonds are split again
  80/20 (seed 1) into train_e and validation.
- **Decisions use validation only.** Each candidate is compared with a paired bond-level
  bootstrap (2,000 resamples of whole bonds) of the wMAE difference, overall and per tier.
  It is kept only if the 95% interval favours it and nothing gets significantly worse.
- **Test is for reporting.** It was read for E4, E10 and the final E12 model. The E4 failure
  cases (OOD and long maturities) were known before the later phases, so they guided which
  hypotheses were tried. The choices themselves were made on validation.
- **Metrics:** weighted MAE with the competition weights, against four rule baselines (last
  trade; curve price; curve + last residual; curve + decayed residual). Coverage comes with a
  bond-bootstrap CI and an acceptance band (D35). The interval (Winkler) score is width plus
  2/α × miss distance, a proper scoring rule. Pinball loss is reported per quantile. Coverage is
  also reported by slice: maturity, coupon, trade type, callable, OOD, grade, within-bond time.
- **Temporal dependence:** the data has no calendar time, so a time split is impossible. The
  safeguards are bond-grouped splits (all trades of a bond stay together), bond-level bootstraps
  (correlated trades are resampled together), and a within-bond time check (coverage by first,
  middle and last third of each bond's trades). Conformal validity assumes calibration and test
  bonds are exchangeable. A market-wide regime shift between them would break that; ACI is the
  online remedy and is tested on a synthetic regime shift only.

## 7. Known limitations

See the Limitations sections of [README.md](../README.md#limitations) and
[MODEL_EVALUATION.md](../MODEL_EVALUATION.md#limitations).
