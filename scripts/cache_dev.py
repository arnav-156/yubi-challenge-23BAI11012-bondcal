"""Train the adopted config once on the dev split and cache everything later analyses need.

Usage: uv run python scripts/cache_dev.py
Same splits as scripts/experiment.py (outer test dropped). Writes (gitignored):
  data/kaggle/experiments/dev_art/      artifacts fitted on train_e, calibrated on calib
  data/kaggle/experiments/dev_cache.npz features, raw quantiles, targets for calib and val
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np

from bondcal.data.kaggle_loader import load_kaggle
from bondcal.data.splits import bond_grouped_split
from bondcal.data.validate import validate_frame
from bondcal.features.builder import build_features
from bondcal.models.quantile_gbm import predict_quantiles
from bondcal.pipeline import residual_target, train_and_calibrate
from bondcal.registry.artifacts import load_artifacts

PROFILE = tomllib.loads(Path("configs/full.toml").read_text(encoding="utf-8"))
OUT = Path("data/kaggle/experiments")


def dev_splits():
    df, _ = validate_frame(load_kaggle(PROFILE["data"]["path"]), require_target=True)
    s = PROFILE["split"]
    train, calib, test = bond_grouped_split(df, tuple(s["fractions"]), s["seed"])
    del test  # never used in development
    train_e, val = bond_grouped_split(train, (0.8, 0.2), seed=1)
    return train_e, calib, val


def main() -> None:
    train_e, calib, val = dev_splits()
    art_dir = OUT / "dev_art"
    if not (art_dir / "card.json").exists():
        train_and_calibrate(
            train_e, calib, PROFILE["model"], PROFILE["calibration"]["min_n"], {"experiment": "dev"}, art_dir
        )
    art = load_artifacts(art_dir)
    tau = float(art.card["tau"])
    arrays = {}
    for name, part in (("cal", calib), ("val", val)):
        X = build_features(part, tau)
        arrays |= {
            f"X_{name}": X.astype(np.float32),
            f"q_{name}": predict_quantiles(art.boosters, X),
            f"y_{name}": residual_target(part),
            f"ref_{name}": part["curve_based_price"].to_numpy(float),
            f"w_{name}": part["weight"].to_numpy(float),
            f"bond_{name}": part["bond_id"].to_numpy(str),
            # within-bond order (file order is time order within a bond; checked in the audit)
            f"pos_{name}": part.groupby("bond_id").cumcount().to_numpy()
            / part.groupby("bond_id")["bond_id"].transform("size").to_numpy(),
            f"chain_{name}": (
                part["trade_price_last1"].to_numpy()
                == part.groupby("bond_id")["trade_price"].shift(1).to_numpy()
            ),
        }
    np.savez_compressed(OUT / "dev_cache.npz", **arrays)
    print({k: v.shape for k, v in arrays.items()})


if __name__ == "__main__":
    main()
