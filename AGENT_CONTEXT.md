# Agent context (persistent state for future sessions)

Last updated: 2026-12-06 (IST). Submission deadline: Sun 2026-12-06 17:00 IST.

## Where things stand
- **Project:** bondcal, fair value plus calibrated intervals for illiquid bonds. The blueprint is
  `docs/BLUEPRINT.md` (the user's "PROJECT_BLUEPRINT.md").
- **Shipping path:** `make run` (Docker, synthetic `sample` profile, about 3 min). CI is green
  on GitHub `main`.
- **Real data:** acquired and integrated (Kaggle Benchmark Bond Trade Price Challenge).
  - Raw: `data/kaggle/raw`, read-only, sha256 recorded.
  - Processed: `data/kaggle/processed`.
  - Neither is committed (competition licence). See `DATASETS.md`.
- **Real-data model:** experiment **E12**, version `3337713025e0` (E10 boosters + D42 width
  cells). Test results: `MODEL_EVALUATION.md`, `reports/kaggle/full/`. Artifacts in
  `artifacts_kaggle/`; backups `artifacts_kaggle_E4/`, `artifacts_kaggle_E10/` (all gitignored).
  Serve: `BONDCAL_ARTIFACT_DIR=artifacts_kaggle BONDCAL_REPORTS_DIR=reports/kaggle/full uv run bondcal serve`.

## Kaggle access (no secrets here)
- Auth uses the Kaggle CLI's OAuth sign-in (`uvx --from kaggle --with six kaggle auth login`),
  done by the account owner. The cached credentials live in `~/.kaggle/credentials.json`.
- The legacy `~/.kaggle/kaggle.json` key returned 401 and shadowed the OAuth credentials. It was
  renamed to `kaggle.json.rejected-401`, not deleted.
- The competition rules were accepted by the account owner.

## Decisions made in this phase
See the decision log in `docs/DECISIONS.md`.
- **D35:** the coverage acceptance band adds the bond-bootstrap variance and the calibration-set
  variance. The binomial band assumed independent rows, which is false in real data (99.7% of
  rows chain within a bond).
- **D36:** side-specific history features and a 4,000-tree budget for the full profile.
  `/v1/price?explain=false` was added because TreeSHAP on the large real-data model costs about
  59 ms per quote.
- **D37:** negative `reporting_delay` is clipped to 0 when the Kaggle data is prepared.
- **D30 superseded:** the API now accepts tied history timestamps. Before, it rejected 64% of real
  rows.
- Rejected on evidence: weighted training (E1), 127 leaves (E5), stronger regularisation (E6), and a
  higher learning rate (E7/E8). See `EXPERIMENT_LOG.md`.

## Optimization phase (2026-12-05/06)
- **Audit:** `scripts/cache_dev.py` trains once on the dev split and caches quantiles.
  `scripts/audit_dev.py` writes `reports/kaggle/audit.json`. The biggest weakness it found:
  additive CQR over-covered narrow quotes and under-covered wide, long-maturity, high-coupon and
  OOD quotes.
- **Adopted:**
  - D38: normalized CQR.
  - D39: evidence grade in `confidence`.
  - D40: fixed-income features and the yield/spread/DV01 explanation.
  - D41: an OOD calibration cell.
  - Artifacts from an older feature set are refused at load (retrain).
- **Rejected on evidence:** spread-space target; XGBoost; CatBoost; 3-model average (cost);
  tier × maturity Mondrian.
- Scripts: `uq_experiments.py` (calibration variants), `model_families.py` (needs `uv run --with
  xgboost --with catboost`), `test_slices.py` (held-out slice report).

## Final validation phase (2026-12-06)
- **Audit:** `scripts/compare_test.py` recomputes test metrics from row-level predictions
  (`data/kaggle/experiments/TEST_E*.npz`, made by pricing the outer test split) and gives paired
  bond-bootstrap CIs. E4 → E12 is significant overall, in T2 and in T3; T1 shows no difference.
- **D42:** tier × raw-width-decile cells (`scripts/uq_round2.py`, chosen on validation).
  **D43:** `reporting_delay` stays (E11). `/v1/models/current` reports `data_source`; the UI shows
  a real/synthetic banner; report plots are served only for the matching model version.
- **New doc:** `docs/MODEL.md` (method, features, conventions, evaluation design).
- **Known residuals:** short maturities 0.784 at 80%; dealer prints 0.942 at 95%; synthetic SHAP
  p95 11.1 ms (target 10).

## Rules to keep
- **Test isolation:** never use the outer test split for decisions. Use
  `scripts/experiment.py` and `scripts/compare.py`, which score on validation only.
- **Adopting a change:** only when the paired bond-bootstrap interval excludes 0, and coverage
  stays in band.
- **Determinism:** E0 and E2 reproduce every metric exactly, and so do two `run-all --profile
  full` runs.

## Open items / next actions
1. Real-data latency: with TreeSHAP a quote takes about 68 ms (p50); without it, 4.4 ms.
   Options: asynchronous explanations, or a capped-tree serving profile (E7/E8 give the cost).
2. Short-maturity under-coverage (0.784 at 80% on test). Maturity cells did not help on
   validation (U2/U3). Any new attempt must be validated on validation only; test has been read
   three times.
3. The user still has to tag `submission-v1` and freeze the repo.
