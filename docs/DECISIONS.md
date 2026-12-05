# Decision log

D1–D13 come from BLUEPRINT §13.D and still hold. D14 onwards were made during implementation;
each one deviates from or refines the blueprint.

| # | Decision | Justification | Alternative rejected |
|---|---|---|---|
| D1 | Problem 2 | Real labelled data; provable invariant; best ML depth-to-risk balance | P4, P3 |
| D2 | Modular monolith | 1 developer, CPU-bound, < 10 ms inference | Microservices |
| D3 | Residual target over the reference price | Generalises across bonds; strong baseline to beat | Raw price |
| D4 | LightGBM quantile × 5 | Speed, quantile loss, SHAP, text format | XGBoost / CatBoost / QRF |
| D5 | In-house Mondrian CQR | Per-tier finite-sample guarantee; fully explainable | MAPIE, bootstrap, Bayesian |
| D6 | ACI for drift | Long-run coverage under shift | Periodic recalibration only |
| D7 | Bond-grouped splits | Tests unseen instruments; prevents leakage | Random row split |
| D8 | Synthetic data shipped, Kaggle kept local | Licence + 3-minute run | Commit Kaggle data |
| D9 | SQLite + raw SQL | Zero ops | Postgres, SQLAlchemy |
| D10 | Static HTML UI | No build step, works offline | React, Streamlit |
| D11 | No pickle; sha256-verified artifacts | Security + integrity invariant | joblib/pickle |
| D12 | Abstain as HTTP 200 with a flag | Uncertainty is a business answer | 5xx / silent output |
| D13 | uv lockfile | Reproducible, fast install | pip-tools / Poetry |
| D14 | **Dropped scikit-learn and pyarrow** | Each was used for a few lines (group split, parquet I/O). Removing them takes scikit-learn, joblib, threadpoolctl and pyarrow out of the image and the 3-minute build. Splits are a seeded permutation of bond ids; data is CSV. (scipy stays: LightGBM depends on it.) | Keep them as in §4 |
| D15 | **No monotone constraints** | LightGBM 4.7 raises "Cannot use monotone_constraints in quantile objective". Found in M2 | Use a different objective; give up quantile models |
| D16 | **OOD margin: [p0.5, p99.5] widened by 10% of the range** | Raw percentiles over ~30 features flagged 10% of in-distribution test rows (multiple testing). With the margin, 2% are flagged | Raw percentiles; Isolation Forest |
| D17 | **Coverage band upper side = target + max(0.03, 3σ)** | A fixed +0.03 is tighter than binomial noise when n is small (for example T0 with n = 80). The lower side stays at −3σ as specified | Fixed +0.03 |
| D18 | **ACI quantile is not clipped. +∞ → abstain. α_t ∈ [1e-4, 0.999]** | The first version capped Q at the largest calibration score, which silently limited ACI (final-window coverage 0.925). The faithful Gibbs–Candès quantile is +∞ when α_t < 1/(n+1), and the engine reports it as an abstention. The floor keeps the DB `CHECK (alpha_t > 0)` and stops wind-up; the cost is that under extreme shifts ACI abstains rather than fully restoring coverage | Clip to the max score; unbounded α_t |
| D19 | **Batch skips TreeSHAP unless `?explain=true`** | SHAP costs ~4 ms per row, so 4.3 s per 1,000-item batch. Without it the batch takes 92 ms, against a 250 ms target. `/v1/price` always explains | Always explain |
| D20 | **Single-stage Dockerfile; uv bind-mounted, not shipped** | The multi-stage COPY of a 450 MB venv cost ~40 s on Docker Desktop. There are no build tools in the image either way; it runs as a non-root user on a pinned `python:3.12.13-slim-bookworm` | Multi-stage |
| D21 | **One long-lived SQLite connection behind a lock** | A connection per operation made every close checkpoint and delete the WAL (~25 ms on Windows; HTTP p50 was 79 ms, now 11 ms). Combined with `synchronous=NORMAL` under WAL | Connection per request; a pool |
| D22 | **Merge order T1–T2–T3–T0** | T0 (no history) is economically closest to the least liquid tier, so it merges with T3, not T1 | Numeric adjacency |
| D23 | **Interval always contains the point (widen-only)** | CQR scores can be negative and shrink an interval past the median. Widening keeps invariant 2 and only raises coverage | Clip the point into the interval |
| D24 | **Regime shift on the rate factor only; invariant 11 judged on the last 5,000 streamed trades** | The blueprint DGP specifies the rate factor. A 1,000-trade window is noisy and is still reported. The drift model is trained on the first half of the timeline | Shift every volatility; a 1,000-trade window |
| D25 | **`top_features[].value` added (optional)** | Without the value, "res_1 +1.27" on a no-history bond reads as a bug; it is the attribution of *missingness*. Additive change, so existing clients are unaffected | — |
| D26 | **Single-quote `request_id` = `X-Request-ID`** | One id for logs, audit and observations. Batch items get their own uuid4 | Separate ids |
| D27 | **Observation on an unpriced request → 409.** Superseded for `insufficient_calibration` by D33 | There is no interval to score; the DB requires covered_80/95 | Store with nulls |
| D28 | **`pipeline.py` added at package level** | Training orchestration shared by `run-all`, the drift study and the tests, which keeps `cli.py` thin | Put it in cli.py |
| D29 | **Synthetic data for the Docker path; real Kaggle results reported separately** | The original D29 ("results are synthetic-only") is superseded. The account owner gave access and accepted the rules, so real-data results are in MODEL_EVALUATION.md. The data and the models trained on it are not redistributed | Ship the Kaggle data |
| D30 | **History timestamp ties are allowed everywhere (superseded)** | The first version rejected ties at the API. On real data that refused 64% of rows (several prints in the same second). The API now sorts stably and keeps the client's order for ties | Reject ties |
| D31 | **An infinite quantile at any calibrated level abstains the whole quote; `alpha_t` lists every level** | Conservative and simple: a quote never comes with only part of its uncertainty. Reporting every level's α_t shows the client why it abstained | Per-level abstention (more contract surface) |
| D32 | **`card.json`'s model-affecting fields (`tau`, `tier_cuts`, `ood_ranges`) are part of the artifact digest; the digest is recomputed at load** | Editing them changed predictions without tripping the sha256 check (independent review) | Hash only the model files |
| D33 | **Calibration abstentions keep their point and ±∞ bounds in the audit log, and their observations update ACI as covered** | Gibbs–Candès treat an infinite interval as covering (err = 0). Rejecting those observations froze α_t below 1/(n+1), so the tier abstained forever (independent review, reproduced) | 409 on every abstention |
| D34 | **Drift study scores static and ACI on the same rows; invariant 11 caps ACI abstention at 10% of the final window** | Static abstentions counted as misses while ACI abstentions counted as hits, so the comparison was not like-for-like and the invariant could pass by abstaining | Unchanged |
| D35 | **Coverage band: σ² = max(binomial, bond-bootstrap SE²) + α(1−α)/(n_cal+2)** | The binomial band assumes independent rows. In real data 99.7% of rows chain to another row of the same bond, and coverage given a finite calibration set is itself random. On 37k validation rows the binomial band failed a tier by 0.00006 even though the bond bootstrap showed no miscalibration | Binomial band (too tight); dropping the invariant |
| D36 | **Side-specific history features (38 features); full profile tree budget 4,000; `/v1/price?explain=false`** | Paired bond-bootstrap gains on validation in every tier (EXPERIMENT_LOG E3/E4). TreeSHAP costs about 16 µs per tree, so it is optional per request on the large real-data model. The default stays on, as in the blueprint contract | Fewer trees (significantly less accurate, E7/E8) |
| D37 | **Kaggle preparation clips negative reporting_delay to 0** | 20,309 rows (2.7%) are a few seconds negative (reporting-clock skew, min −58.6 s). Rejecting them would bias the sample | Reject them |
