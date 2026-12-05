# Datasets

## Used

### 1. Kaggle: Benchmark Bond Trade Price Challenge (real data, primary)
- **Source:** https://www.kaggle.com/competitions/benchmark-bond-trade-price-challenge/data
  (Benchmark Solutions, 2012). Downloaded 2026-12-05 with the Kaggle CLI 2.2.5 (account owner's
  OAuth sign-in, rules accepted by the account owner).
- **Licence:** "Subject to Competition Rules". Not redistributed: `data/kaggle/` and models
  trained on it (`artifacts_kaggle*/`) are gitignored; only aggregate metrics and plots are
  committed. Anyone reproducing must accept the rules themselves.
- **Market and period:** US corporate bonds, 2012 (the competition year). No Indian bonds, so
  the real-data model is **not calibrated to the Indian market**.
- **Content:** US corporate bond trades. Each row is one trade with bond terms, the trade, a
  curve-based fair price, and the previous 10 trades of the same bond. That is exactly bondcal's
  canonical schema, so the loader only drops `id` and casts types.
- **Files downloaded:** only `train.zip` (labelled). The competition's `test.csv` has no
  `trade_price` and no `bond_id`, so it can neither score a model nor be split by bond. All
  evaluation uses bond-grouped splits of `train.csv`.

| File | Bytes | sha256 |
|---|---:|---|
| `data/kaggle/raw/train.zip` | 58,310,855 | `800613dab88a8693a72c09f7b4e5a37c2a9f0de7ea2104e82c3e5eb1519a787a` |
| `data/kaggle/raw/train.csv` (unzipped) | 357,628,031 | `14713fa41b22f4216ce836e3a573b746b622a528821732694281ea3ce9f91701` |
| `data/kaggle/processed/train.csv` | — | recorded in `data/kaggle/processed/manifest.json` |

- 762,678 rows, 3,736 bonds, 61 columns. Raw files are write-protected and never modified.
  Processing is described in [DATA_ANALYSIS.md](DATA_ANALYSIS.md).

### 2. Synthetic generator (shipped as code)
`src/bondcal/data/synthetic.py`: a seeded DGP in the same schema with known ground truth and a
volatility regime shift. It runs the Docker/CI path (`make run`), the drift study, and the tests.
Kaggle rows carry no timestamps, so the drift study can only run on synthetic data.

## Considered and rejected

| Candidate | Why not |
|---|---|
| [CompanyBondData](https://www.kaggle.com/datasets/rakeshhansrajani/companybonddata) (Indian bonds) | One 56 kB snapshot of last-traded prices: no curve price, no trade history, no time series. Licence "Unknown". Cannot train or evaluate this model |
| [Daily US Corporate Bond Yield Curves 2021–2025](https://www.kaggle.com/datasets/alexandrefrank/daily-us-corporate-bond-yield-curves-2021-2025) | Fitted curves, not individual trades |
| [Moody's Seasoned Baa series](https://www.kaggle.com/datasets/stlouisfed/moody's-seasoned-baa-corporate-bond-time-series) | One index time series |
| Competition `test.csv`, `.mat`, `.7z` files | Unlabelled or duplicate formats |

No Kaggle dataset of Indian corporate bond trades exists (searched 2026-12-05). The Kaggle data is
2012 US trades, so the results show how the method behaves on real illiquid-bond microstructure,
not Indian private-placement prices.

## Reproduce
```powershell
uvx --from kaggle --with six kaggle auth login
uvx --from kaggle --with six kaggle competitions download -c benchmark-bond-trade-price-challenge -f train.zip -p data/kaggle/raw
python -m zipfile -e data/kaggle/raw/train.zip data/kaggle/raw
uv run python scripts/prepare_kaggle.py
```
