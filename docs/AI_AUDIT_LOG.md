# AI audit log

## Tools used
- **Claude Code** (Claude Opus 5.5) was the implementing agent. It worked milestone by milestone
  against `docs/BLUEPRINT.md`.
- **A separate Claude code-reviewer subagent** reviewed `src/` against the blueprint after the
  core was built. Its findings are listed below.
- Human role: author of the blueprint, scope decisions, and review of the diffs.

Entries 1–7 and 11–19 were caught by running something: a test, the pipeline, a benchmark, or a
browser check. Entries 8–10 were pitfalls spotted while designing the code and fixed before they
could fail; a test now pins each one.

## Flaws caught and fixed

| # | Where | What the AI did wrong | How it was caught | Fix |
|---|---|---|---|---|
| 1 | `models/quantile_gbm.py` | Implemented the blueprint's monotone constraint (§3.8) without checking that LightGBM supports `monotone_constraints` with `objective="quantile"` | The first `run-all` crashed with LightGBM's fatal error | Removed the option (D15) |
| 2 | `data/synthetic.py` | Applied the ×2.5 regime multiplier to the idiosyncratic OU volatility as well as the rate factor, contrary to the spec | The drift study showed static 80% coverage collapsing to 0.51 and ACI saturating; re-reading §3.3 | Shift on the rate factor only |
| 3 | `conformal/cqr.py` + ACI | Clipped the ACI quantile at the largest calibration score "to avoid infinite intervals". This silently capped intervals, so ACI could not restore coverage (0.925 vs a 0.95 target) | Raising γ did not help, which pointed to a structural cap. α_t was sitting near its floor | Faithful +∞ → abstention; clip removed (D18) |
| 4 | `pricing/ood.py` | A per-feature [p0.5, p99.5] check across ~30 features flagged 10% of normal rows (a multiple-testing blind spot) | `ood_rate` in `metrics.json` | 10% range margin; 2% flagged (D16) |
| 5 | Coverage band | Copied the fixed +0.03 upper tolerance; at n = 80 that is tighter than binomial noise | The CLI end-to-end test failed on T0 with the tiny fixture | +max(0.03, 3σ) (D17) and a larger fixture |
| 6 | `storage/db.py` | A connection per operation. Every close checkpointed and deleted the WAL | Benchmark: HTTP p50 79 ms; cProfile showed `commit` + `close` taking 54 ms of each request | One locked connection (D21): 10.7 ms |
| 7 | Batch endpoint | Ran TreeSHAP for every batch item | Benchmark: 4.3 s per 1,000 items against a 250 ms target | `?explain=true` opt-in (D19): 92 ms |
| 8 | `pricing/engine.py` | Rounded response bounds while the audit log needed exact values for the coverage check | Design review while writing `/v1/observations` | Full-precision `_audit` bounds stored separately |
| 9 | `conformal/cqr.py` | `ceil((n+1)*(1-alpha))` with n = 999, α = 0.2 gives 801, because the float product is 800.0000000000001 | Known agent pitfall (blueprint §8); pinned by a parametrised unit test | 1e-9 guard plus parametrised test |
| 10 | `registry/artifacts.py` | `np.savez` writes zip timestamps, so `model_version` would change on every run and break the determinism invariant | Reasoning about invariant 6 before running it | Fixed-timestamp npz writer plus a byte-equality test |
| 11 | `contracts/api.py` | Duplicate-history check as a model-level validator gave `loc: []`, so the UI showed ": history must…" | Manual UI check in the browser | Field validator: `loc: ["history"]` |
| 12 | UI SHAP panel | Showed "res_1 +1.275" on a no-history bond with no explanation, which looks like leakage | Manual UI check | Feature value in the attribution (`value: null` = missing) (D25) |
| 13 | UI compare chart | Scaled by half-width; asymmetric intervals overflowed into the labels | Screenshot | Scale by the larger one-sided distance |
| 14 | Edit tooling | Read UTF-8 files with Windows' default cp1252 and crashed mid-edit | Exception | Explicit `encoding="utf-8"` |
| 15 | Fixture-dependent test | The merge-flag test assumed T0 < 200 calibration rows; after enlarging the fixture, T0 had exactly 200 | Test failure | The test now forces the merge explicitly via `min_n` |
| 16 | `contracts/api.py` | Rejected history with tied `seconds_ago` as "invalid" (D30), on the assumption that real tapes have strictly increasing timestamps | Real data: only 36% of Kaggle rows converted into valid API requests | Ties allowed, stable sort; 4,999 of 5,000 rows now convert with exact parity |
| 17 | `evaluation/metrics.py` | The coverage band assumed independent rows (binomial σ) | Real data: one tier failed by 0.00006 on 37k rows, while the bond bootstrap showed no miscalibration (rows chain within bonds) | D35: cluster plus calibration variance |
| 18 | Full profile | Adopting the most accurate model would have silently raised single-quote latency from 7 ms to 64 ms (TreeSHAP ∝ trees) | Benchmarking the real-data model after the experiments | Measured the trade-off; `?explain=false`; documented (D36) |
| 19 | Training | Weighting the loss by the evaluation weights looked like an obvious win for a weighted metric | Validation experiment E1: worse in every tier | Rejected and code reverted |

## Independent review

A separate code-reviewer subagent read `src/` against the blueprint. It reported only and edited
nothing. It confirmed the conformal maths, the ACI sign, widen-only post-processing, train-only
fitting of τ, tier cuts and OOD ranges, disjoint splits and parametrised SQL. It reproduced findings
1, 2, 7 and 8 by running code.

| # | Finding | Verdict | Action |
|---|---|---|---|
| R1 | **High.** Once a tier's α_t fell below 1/(n+1), every quote abstained, every observation returned 409, and α_t could never recover. The state was also persisted | Real bug; reproduced | D33. Regression test `test_calibration_abstention_still_feeds_aci` |
| R2 | `levels: [0.8]` abstains when only the 95% quantile is infinite, and `alpha_t` hid the reason | Design gap | D31: documented, and `alpha_t` now lists every level |
| R3 | The audit stored a rounded point next to full-precision bounds. When containment pins a bound to the point, the CHECK could fail and drop a whole batch's audit | Real, latent (0 of 7,842 rows) | Full-precision point in the audit row |
| R4 | The drift study counted static abstentions as misses and ACI abstentions as hits | Real | D34. ACI abstains on 1.9% of the final window; coverage over answered quotes alone is 0.943 |
| R5 | ACI update and upsert were not atomic across concurrent observations | Real race | One re-entrant lock held across update and persist |
| R6 | `card.json` (τ, tier cuts, OOD ranges) was not covered by the hash | Real integrity gap | D32. Tamper test extended |
| R7 | pandas 3 keeps NaN through `astype(str)`, so a missing `bond_id` crashed the split | Real; reproduced | `fillna("")` before the cast |
| R8 | A batch item that is not a JSON object rejected the whole batch with 422 | Real; reproduced | `items: list[Any]`. Test added |
| R9 | A tier where every row abstained would crash `run-all` (None in `min`) | Real, latent | Empty groups skipped |
| R10 | TreeSHAP explains the raw median booster, not the sorted median | Nit | Listed under Limitations |
| R11 | NaN rows were counted as `crossing_fixed` | Real nit | Only finite rows are flagged |
| R12 | Runtime invariant 7 compared only the point | Real nit | It now compares the point, every bound, the tier and the abstain reason |
| R13 | The calibration curve did not mask abstentions; the train/calib overlap guard was an `assert` (stripped by `-O`) | Real nits | Masked; it now raises `ValueError` |
| 20 | `conformal/mondrian.py` | The additive CQR correction (one constant per tier, as in the blueprint) was accepted as "calibrated" because per-tier coverage was in band | Audit of conditional coverage on validation: 0.846 in the narrowest width decile and 0.77 in the middle ones; OOD and long maturities short on test | Normalized scores (D38) and an OOD cell (D41), chosen on validation by interval score and conditional coverage |
| 21 | `features/builder.py` | The first yield solver ran 30 fixed Newton steps, which added 1.2 ms to every quote | Profiling the single-quote path after the latency benchmark regressed | Early exit at convergence (0.1 ms per call); test metrics unchanged byte for byte |
| 22 | Experiment harness | A background check hung for minutes; the cause was a stray `cat >>` waiting on stdin, not the experiment | No output from a fast script | Rerun from a written script file; no results were lost |
| 23 | Documentation | E4 → E10 was reported as better on test by comparing point values; no significance test had been run on test | Final-validation audit: independent recomputation from row-level test predictions (`scripts/compare_test.py`, same rows asserted) | Paired bond-bootstrap CIs now reported (wMAE all [−0.0075, −0.0027]; T1 no difference). Numbers in metrics.json reproduced exactly |
| 24 | `conformal/mondrian.py` | Normalized CQR (D38) over-corrected narrow quotes: on test the narrowest width decile was at 0.751 at 80%, so were strong-grade quotes and short maturities | Test slices with bond-bootstrap CIs; then a validation study of 9 calibration variants (`scripts/uq_round2.py`) | D42: tier × width-decile cells, chosen on validation (interval score unchanged); on test that decile moved to 0.783. Short maturities improved only to 0.784, documented |
| 25 | Feature audit | `reporting_delay` is known only after a trade is reported, so it could be leakage for pre-trade valuation | Availability check of every feature; E11 held it at 0 | Significantly worse in every tier (E11). Kept, with the valuation time defined as report time (D43) |
| 26 | `conformal/mondrian.py` | `tier_merged` was true for OOD quotes because the OOD cell shares a group with the empty T0 cells | Pricing a real quote in the live service | A cell counts as merged only if it borrows rows from other cells; test added |
| 27 | UI / reports route | When serving the real model, the UI showed the synthetic model's plots (including a drift study that does not exist for real data); tier cuts of 25 s and 24 min displayed as "0.0 d" | Browser check of both modes | Plots are served only when `metrics.json` names the loaded model version (test added); durations formatted by size |
| 28 | Benchmarking | A real-socket 1,000-item batch took 2.5 s against 421 ms in-process | The server's own log said 419 ms | The client was resolving `localhost` to IPv6 first (Windows retry); 410–550 ms via 127.0.0.1. No product change |
| 29 | Benchmarking | My second benchmark run omitted `BONDCAL_ARTIFACT_DIR` and wrote the synthetic model's timings into the real model's `latency.json` | `trees_per_booster` in the output showed 250-tree boosters | Rerun with the real artifacts; `trees_per_booster` checked in every latency file |

