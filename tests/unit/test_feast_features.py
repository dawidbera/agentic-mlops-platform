"""Unit tests for deterministic data generation and Feast feature store integration."""

import shutil
from pathlib import Path

from mlops.data_gen import (
    FEATURE_COLUMNS,
    SENSITIVE_COLUMN,
    TARGET_COLUMN,
    generate_predictive_maintenance_dataset,
)
from mlops.feature_store import (
    bootstrap_feature_store,
    get_historical_training_df,
    get_online_features,
)


def test_dataset_generator_is_deterministic_and_bounded() -> None:
    """Verify repeated calls with the same seed yield identical DataFrames."""
    df_a = generate_predictive_maintenance_dataset(n_samples=200, seed=7)
    df_b = generate_predictive_maintenance_dataset(n_samples=200, seed=7)

    assert df_a.equals(df_b)
    assert not df_a.isna().any().any()
    assert set(FEATURE_COLUMNS).issubset(df_a.columns)
    assert SENSITIVE_COLUMN in df_a.columns
    assert set(df_a[TARGET_COLUMN].unique()).issubset({0, 1})


def test_feast_bootstrap_and_online_historical_lookup(tmp_path: Path) -> None:
    """Verify Feast apply, materialization, online lookup, and historical join."""
    source_repo = Path(__file__).resolve().parents[2] / "feature_repo"
    temp_repo = tmp_path / "feature_repo"
    temp_repo.mkdir(parents=True, exist_ok=True)
    shutil.copy(source_repo / "feature_store.yaml", temp_repo / "feature_store.yaml")
    shutil.copy(source_repo / "features.py", temp_repo / "features.py")

    parquet_path = bootstrap_feature_store(temp_repo, n_samples=180, seed=42)
    assert parquet_path.exists()

    online = get_online_features(temp_repo, ["asset-0000", "asset-0001"])
    assert len(online) == 2
    assert online[0]["asset_id"] == "asset-0000"
    for col in FEATURE_COLUMNS:
        assert online[0][col] is not None

    base_df = generate_predictive_maintenance_dataset(n_samples=12, seed=42)
    entity_df = base_df[["asset_id", "event_timestamp"]].copy()
    historical = get_historical_training_df(temp_repo, entity_df)
    assert len(historical) == 12
    for col in FEATURE_COLUMNS:
        assert col in historical.columns
