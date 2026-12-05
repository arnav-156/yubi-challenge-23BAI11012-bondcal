"""Runtime settings (env, prefix BONDCAL_) and pipeline profiles (configs/*.toml)."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from pydantic_settings import BaseSettings, SettingsConfigDict


def _config_dir() -> Path:
    """configs/ in the working directory (Docker, repo root), else next to the source tree."""
    cwd = Path.cwd() / "configs"
    return cwd if cwd.is_dir() else Path(__file__).resolve().parents[2] / "configs"


class Settings(BaseSettings):
    """Service settings. Every field can be overridden with BONDCAL_<NAME>."""

    model_config = SettingsConfigDict(env_prefix="BONDCAL_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    artifact_dir: Path = Path("artifacts")
    reports_dir: Path = Path("reports")
    db_path: Path = Path("bondcal.db")
    api_key: str | None = None
    adaptive_conformal: bool = True
    aci_gamma: float = 0.005
    retention_days: int = 30
    log_level: str = "INFO"
    coverage_window: int = 500


def load_profile(name_or_path: str) -> dict[str, Any]:
    """Load a pipeline profile by name (configs/<name>.toml) or by explicit path."""
    path = Path(name_or_path)
    if not path.suffix:
        path = _config_dir() / f"{name_or_path}.toml"
    with path.open("rb") as fh:
        return tomllib.load(fh)
