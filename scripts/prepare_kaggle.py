"""Raw Kaggle train.csv -> data/kaggle/processed/train.csv (+ rejects.csv, manifest.json).

Usage: uv run python scripts/prepare_kaggle.py
Raw files in data/kaggle/raw are read-only inputs and are never modified.

Cleaning (documented in DATA_ANALYSIS.md):
1. reporting_delay < 0 is clipped to 0. All negatives are small (min -58.6 s): reporting-clock
   skew, not bad trades. Rejecting them would drop 2.7% of real trades.
2. Everything else goes through bondcal's own validate_frame (the same rules as `run-all`);
   failing rows go to rejects.csv with the first failing rule.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from bondcal.contracts.rows import CANONICAL_COLS
from bondcal.data.kaggle_loader import load_kaggle
from bondcal.data.validate import validate_frame

RAW = Path("data/kaggle/raw/train.csv")
OUT = Path("data/kaggle/processed")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    df = load_kaggle(RAW)
    n_neg = int((df["reporting_delay"] < 0).sum())
    df["reporting_delay"] = df["reporting_delay"].clip(lower=0.0)
    valid, rejects = validate_frame(df, require_target=True)
    OUT.mkdir(parents=True, exist_ok=True)
    valid[CANONICAL_COLS].to_csv(OUT / "train.csv", index=False, float_format="%.10g", lineterminator="\n")
    rejects.to_csv(OUT / "rejects.csv", index=False, lineterminator="\n")
    manifest = {
        "raw_file": RAW.as_posix(),
        "raw_sha256": sha256(RAW),
        "raw_rows": len(df),
        "negative_reporting_delay_clipped": n_neg,
        "rejected_rows": len(rejects),
        "reject_reasons": {str(k): int(v) for k, v in rejects["reason"].value_counts().items()},
        "processed_rows": len(valid),
        "processed_bonds": int(valid["bond_id"].nunique()),
        "processed_sha256": sha256(OUT / "train.csv"),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
