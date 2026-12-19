"""Deterministic synthetic industrial predictive-maintenance dataset generator."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_COLUMNS: tuple[str, ...] = (
    "temperature_c",
    "vibration_mm_s",
    "pressure_bar",
    "rpm",
    "operating_hours",
    "error_count_24h",
)
SENSITIVE_COLUMN = "facility_region"
TARGET_COLUMN = "failure_risk"
ENTITY_COLUMN = "asset_id"
TIMESTAMP_COLUMN = "event_timestamp"
CREATED_COLUMN = "created"


def generate_predictive_maintenance_dataset(
    n_samples: int = 1200,
    seed: int = 42,
    drift_shift: float = 0.0,
    n_assets: int = 120,
    reference_time: datetime | None = None,
) -> pd.DataFrame:
    """Generate a deterministic tabular predictive-maintenance dataset.

    Args:
        n_samples: Number of telemetry rows to generate.
        seed: Random seed for numpy RNG reproducibility.
        drift_shift: Magnitude of covariate shift applied to sensor distributions.
        n_assets: Number of distinct asset identifiers in the fleet.
        reference_time: Anchor UTC timestamp; defaults to a fixed reproducible timestamp.

    Returns:
        DataFrame with asset IDs, timestamps, sensor features, region, and binary target.
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    if n_assets <= 0:
        raise ValueError("n_assets must be positive")

    rng = np.random.default_rng(seed)
    anchor = reference_time or datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)

    asset_indices = np.arange(n_samples) % n_assets
    asset_ids = [f"asset-{idx:04d}" for idx in asset_indices]

    # Spread timestamps backward over 14 days for Feast historical joins and materialization.
    offsets_minutes = np.arange(n_samples, dtype=np.int64) * 15
    timestamps = [anchor - timedelta(minutes=int(m)) for m in reversed(offsets_minutes)]

    regions = np.where(rng.random(n_samples) < 0.5, "eu-west", "us-east")

    # Sensor signals with optional covariate shift for drift testing.
    temperature_c = rng.normal(loc=68.0 + 18.0 * drift_shift, scale=8.5, size=n_samples)
    vibration_mm_s = np.clip(
        rng.normal(loc=3.2 + 2.8 * drift_shift, scale=1.1, size=n_samples), 0.2, 20.0
    )
    pressure_bar = np.clip(
        rng.normal(loc=5.5 - 1.2 * drift_shift, scale=0.8, size=n_samples), 1.0, 12.0
    )
    rpm = np.clip(
        rng.normal(loc=1450.0 + 250.0 * drift_shift, scale=180.0, size=n_samples), 500.0, 3200.0
    )
    operating_hours = np.clip(
        rng.normal(loc=2400.0 + 600.0 * drift_shift, scale=750.0, size=n_samples), 50.0, 10000.0
    )
    error_count_24h = rng.poisson(lam=max(0.2, 1.1 + 2.0 * drift_shift), size=n_samples)

    # Clear physical failure score independent of facility_region to satisfy fairness gates.
    # Under covariate shift (drift_shift != 0), operating thresholds adapt to the shifted regime
    # so both healthy and high-risk classes remain represented for retraining.
    temp_baseline = 72.0 + 18.0 * drift_shift
    vib_baseline = 3.6 + 2.8 * drift_shift
    pres_baseline = 5.2 - 1.2 * drift_shift
    hours_baseline = 2600.0 + 600.0 * drift_shift
    err_baseline = 1.2 + 2.0 * drift_shift

    risk_logit = (
        0.18 * (temperature_c - temp_baseline)
        + 1.35 * (vibration_mm_s - vib_baseline)
        - 0.70 * (pressure_bar - pres_baseline)
        + 0.0025 * (operating_hours - hours_baseline)
        + 0.85 * (error_count_24h - err_baseline)
        + rng.normal(loc=0.0, scale=0.35, size=n_samples)
    )
    failure_risk = (risk_logit > 0.45).astype(np.int64)

    return pd.DataFrame(
        {
            ENTITY_COLUMN: asset_ids,
            TIMESTAMP_COLUMN: pd.to_datetime(timestamps, utc=True),
            CREATED_COLUMN: pd.to_datetime(timestamps, utc=True),
            "temperature_c": np.round(temperature_c, 3),
            "vibration_mm_s": np.round(vibration_mm_s, 3),
            "pressure_bar": np.round(pressure_bar, 3),
            "rpm": np.round(rpm, 2),
            "operating_hours": np.round(operating_hours, 1),
            "error_count_24h": error_count_24h.astype(np.int64),
            SENSITIVE_COLUMN: regions,
            TARGET_COLUMN: failure_risk,
        }
    )


def write_parquet_dataset(df: pd.DataFrame, output_path: Path) -> Path:
    """Persist a generated dataset to Parquet, creating parent directories as needed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    return output_path
