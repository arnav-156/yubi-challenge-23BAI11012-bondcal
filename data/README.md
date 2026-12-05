# Data

Nothing in this folder is committed except this file.

## Synthetic (default, shipped as code)
`bondcal run-all --profile sample` generates a seeded dataset in the canonical schema
(`src/bondcal/data/synthetic.py`). To write it to CSV: `bondcal generate --output data/synth.csv --hide`.

## Kaggle: Benchmark Bond Trade Price Challenge (real US corporate bond trades)
Not redistributed (competition licence). To reproduce the real benchmark locally:

```bash
uvx --from kaggle --with six kaggle auth login   # your account; accept the competition rules on kaggle.com first
make kaggle-data   # train.zip -> data/kaggle/raw (read-only) -> data/kaggle/processed/train.csv + manifest.json
make kaggle-run    # bondcal run-all --profile full -> reports/kaggle/full, artifacts_kaggle/
```
Layout: `data/kaggle/raw/` holds the untouched download and its `SHA256SUMS`;
`data/kaggle/processed/` holds the cleaned file, `rejects.csv` and `manifest.json`;
`data/kaggle/experiments/` holds validation predictions from `scripts/experiment.py`.
See [DATASETS.md](../DATASETS.md) and [DATA_ANALYSIS.md](../DATA_ANALYSIS.md).

## Canonical row schema
`bond_id, trade_price*, weight*, current_coupon, time_to_maturity, is_callable, reporting_delay,
trade_size, trade_type, curve_based_price`, and for k = 1..10:
`received_time_diff_last{k}, trade_price_last{k}, trade_size_last{k}, trade_type_last{k}, curve_based_price_last{k}`.

- `*` optional at inference.
- `trade_type`: 2 = customer sell, 3 = customer buy, 4 = dealer-to-dealer.
- Missing history is NaN; history slots must be contiguous and ordered by `received_time_diff_last{k}` (seconds).
- Unknown columns are ignored. Any tabular source can be adapted by renaming its columns to this schema.
