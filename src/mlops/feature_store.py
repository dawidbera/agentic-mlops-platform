"""Feast feature store bootstrap, materialization, and retrieval helpers."""

import importlib.util
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
from feast import FeatureStore

from mlops.data_gen import (
    FEATURE_COLUMNS,
    SENSITIVE_COLUMN,
    generate_predictive_maintenance_dataset,
    write_parquet_dataset,
)

FEATURE_REFS: list[str] = [
    f"asset_telemetry_features:{col}" for col in (*FEATURE_COLUMNS, SENSITIVE_COLUMN)
]


def _load_repo_objects(repo_path: Path) -> list[Any]:
    """Import Feast definitions from feature_repo/features.py for programmatic apply."""
    features_file = repo_path / "features.py"
    spec = importlib.util.spec_from_file_location("feast_repo_features", features_file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load Feast definitions from {features_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return [
        module.asset,
        module.asset_telemetry_source,
        module.asset_telemetry_features,
        module.predictive_maintenance_v1,
    ]


def bootstrap_feature_store(
    repo_path: Path,
    *,
    n_samples: int = 600,
    seed: int = 42,
) -> Path:
    """Generate telemetry Parquet data, apply Feast definitions, and materialize online features.

    Args:
        repo_path: Path to the Feast feature repository containing feature_store.yaml.
        n_samples: Number of deterministic rows to generate.
        seed: Random seed for dataset generation.

    Returns:
        Path to the generated Parquet dataset inside the feature repository.
    """
    dataset = generate_predictive_maintenance_dataset(n_samples=n_samples, seed=seed)
    parquet_path = write_parquet_dataset(dataset, repo_path / "data" / "asset_telemetry.parquet")

    store = FeatureStore(repo_path=str(repo_path))
    store.apply(_load_repo_objects(repo_path))

    end_ts = datetime(2026, 12, 2, 0, 0, 0, tzinfo=UTC)
    start_ts = end_ts - timedelta(days=30)
    store.materialize(start_date=start_ts, end_date=end_ts)
    return parquet_path


def get_online_features(repo_path: Path, asset_ids: list[str]) -> list[dict[str, Any]]:
    """Fetch materialized online features for a list of asset IDs."""
    if not asset_ids:
        return []
    store = FeatureStore(repo_path=str(repo_path))
    entity_rows = [{"asset_id": asset_id} for asset_id in asset_ids]
    response = store.get_online_features(features=FEATURE_REFS, entity_rows=entity_rows)
    table = response.to_dict()

    records: list[dict[str, Any]] = []
    for idx in range(len(asset_ids)):
        row: dict[str, Any] = {key: values[idx] for key, values in table.items()}
        records.append(row)
    return records


def get_historical_training_df(repo_path: Path, entity_df: pd.DataFrame) -> pd.DataFrame:
    """Retrieve point-in-time historical features joined onto an entity DataFrame."""
    store = FeatureStore(repo_path=str(repo_path))
    job = store.get_historical_features(entity_df=entity_df, features=FEATURE_REFS)
    result: pd.DataFrame = job.to_df()
    return result
