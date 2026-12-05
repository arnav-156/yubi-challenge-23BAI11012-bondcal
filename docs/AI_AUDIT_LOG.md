# AI audit log

## Tools used
- **Claude Code** (Claude Opus 5.5) was the implementing agent. It worked milestone by milestone
  against `docs/BLUEPRINT.md`.
- **A separate Claude code-reviewer subagent** reviewed `src/` against the blueprint after the
  core was built. Its findings are listed below.
- Human role: author of the blueprint, scope decisions, and review of the diffs.

Entries 1–7 and 11–15 were caught by running something: a test, the pipeline, a benchmark, or a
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

## Review findings
See the "Independent review" section below.
