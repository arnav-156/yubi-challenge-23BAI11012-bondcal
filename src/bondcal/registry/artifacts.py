"""Artifact registry: LightGBM text models + npz + json, each verified by sha256. Never pickle."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from bondcal.conformal.mondrian import MondrianCalibrator
from bondcal.errors import ArtifactTampered, ModelNotReady
from bondcal.models.quantile_gbm import QUANTILES

CARD = "card.json"
CALIB = "calib.npz"


def model_filename(q: float) -> str:
    return f"model_q{round(q * 1000):04d}.txt"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """np.savez equivalent with fixed zip timestamps so identical arrays give identical bytes."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        for name in sorted(arrays):
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.asarray(arrays[name]), allow_pickle=False)
            zf.writestr(zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0)), buf.getvalue())


@dataclass
class Artifacts:
    boosters: list[lgb.Booster]
    calibrator: MondrianCalibrator
    card: dict[str, Any]

    @property
    def version(self) -> str:
        return self.card["model_version"]


def save_artifacts(
    out_dir: Path, boosters: list[lgb.Booster], calibrator: MondrianCalibrator, card: dict[str, Any]
) -> dict[str, Any]:
    """Write all files, record their sha256 in card.json, derive model_version. Returns the card."""
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    for q, b in zip(QUANTILES, boosters, strict=True):
        name = model_filename(q)
        (out_dir / name).write_text(b.model_to_string(), encoding="utf-8", newline="\n")
        files[name] = sha256_file(out_dir / name)
    _write_npz(out_dir / CALIB, calibrator.to_arrays())
    files[CALIB] = sha256_file(out_dir / CALIB)
    digest = hashlib.sha256("".join(f"{k}:{v}" for k, v in sorted(files.items())).encode()).hexdigest()
    card = {**card, "files": files, "artifact_sha256": digest, "model_version": digest[:12]}
    write_card(out_dir, card)
    return card


def write_card(out_dir: Path, card: dict[str, Any]) -> None:
    (out_dir / CARD).write_text(json.dumps(card, indent=2, sort_keys=True), encoding="utf-8")


def load_artifacts(art_dir: Path) -> Artifacts:
    """Load and verify. Raises ModelNotReady if absent, ArtifactTampered on any hash mismatch."""
    card_path = art_dir / CARD
    if not card_path.exists():
        raise ModelNotReady(f"no model card at {card_path}")
    card = json.loads(card_path.read_text(encoding="utf-8"))
    for name, expected in card["files"].items():
        path = art_dir / name
        if not path.exists() or sha256_file(path) != expected:
            raise ArtifactTampered(f"{name} does not match its recorded sha256")
    boosters = [
        lgb.Booster(model_str=(art_dir / model_filename(q)).read_text(encoding="utf-8")) for q in QUANTILES
    ]
    with np.load(art_dir / CALIB, allow_pickle=False) as z:
        calibrator = MondrianCalibrator.from_arrays({k: z[k] for k in z.files})
    return Artifacts(boosters, calibrator, card)
