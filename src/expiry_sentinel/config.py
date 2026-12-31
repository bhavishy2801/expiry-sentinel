"""Configuration and index metadata for Expiry Sentinel."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


@dataclass(frozen=True)
class IndexConfig:
    """Static metadata for one supported optionable index."""

    index: str
    upstox_key: str
    bhavcopy_symbol: str
    membership_key: str
    market_membership_key: str
    market_index: str


INDEX_CONFIGS: dict[str, IndexConfig] = {
    "BANKNIFTY": IndexConfig(
        index="BANKNIFTY",
        upstox_key="NSE_INDEX|Nifty Bank",
        bhavcopy_symbol="BANKNIFTY",
        membership_key="NIFTYBANK",
        market_membership_key="NIFTY50",
        market_index="NIFTY",
    ),
    "NIFTY": IndexConfig(
        index="NIFTY",
        upstox_key="NSE_INDEX|Nifty 50",
        bhavcopy_symbol="NIFTY",
        membership_key="NIFTY50",
        market_membership_key="NIFTYNEXT50",
        market_index="NIFTYNEXT50",
    ),
}

AUX_INDEX_KEYS: dict[str, str] = {
    "NIFTY": "NSE_INDEX|Nifty 50",
    "NIFTYNEXT50": "NSE_INDEX|Nifty Next 50",
    "INDIAVIX": "NSE_INDEX|India VIX",
}


class Settings(BaseSettings):
    """Runtime settings. Values can be overridden by environment variables."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    project_root: Path = Path.cwd()
    upstox_rate_seconds: float = 0.8
    http_timeout_seconds: float = 30.0
    cache_enabled: bool = True
    data_source: str = "market data (Upstox minute bars, NSE end-of-day files)"

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def clean_dir(self) -> Path:
        return self.data_dir / "clean"

    @property
    def feature_dir(self) -> Path:
        return self.data_dir / "features"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def results_dir(self) -> Path:
        return self.project_root / "results"

    @property
    def labels_path(self) -> Path:
        return self.data_dir / "labels" / "sebi_js_interim_order.csv"

    @property
    def preregistration_path(self) -> Path:
        return self.project_root / "docs" / "PREREGISTRATION.md"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def index_config(index: str) -> IndexConfig:
    key = index.upper()
    if key not in INDEX_CONFIGS:
        raise ValueError(f"unsupported index {index!r}; supported: {sorted(INDEX_CONFIGS)}")
    return INDEX_CONFIGS[key]
