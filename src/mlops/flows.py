"""Prefect workflow orchestrating Feast loading, Evidently drift check, and retraining."""

import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from prefect import flow, task

from mlops.data_gen import generate_predictive_maintenance_dataset
from mlops.drift_monitor import DriftReportResult, evaluate_drift
from mlops.feature_store import bootstrap_feature_store, get_historical_training_df
from mlops.train_sklearn import SklearnTrainingResult, train_sklearn_pipeline
from platform_api.config import ThresholdsConfig

os.environ.setdefault("PREFECT_SERVER_ANALYTICS_ENABLED", "false")
os.environ.setdefault("DO_NOT_TRACK", "1")


@dataclass(frozen=True)
class RetrainFlowResult:
    """Structured result emitted by the automated Prefect retraining flow."""

    status: str
    drift_report: DriftReportResult
    training_result: SklearnTrainingResult | None


@task(name="load-training-features")
def load_features_task(
    feature_repo_path: Path | None = None,
    n_samples: int = 600,
    seed: int = 42,
) -> pd.DataFrame:
    """Load training data enriched from Feast when a feature repo is provided."""
    base_df = generate_predictive_maintenance_dataset(n_samples=n_samples, seed=seed)
    if feature_repo_path is None:
        return base_df

    if not (feature_repo_path / "data" / "asset_telemetry.parquet").exists():
        bootstrap_feature_store(feature_repo_path, n_samples=n_samples, seed=seed)

    entity_df = base_df[["asset_id", "event_timestamp", "failure_risk"]].copy()
    joined_df = get_historical_training_df(
        feature_repo_path,
        entity_df[["asset_id", "event_timestamp"]],
    )
    merged = joined_df.merge(
        entity_df,
        on=["asset_id", "event_timestamp"],
        how="inner",
    )
    return merged


@task(name="evaluate-evidently-drift")
def check_drift_task(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    thresholds: ThresholdsConfig | None = None,
) -> DriftReportResult:
    """Run Evidently drift monitor comparing reference vs. production features."""
    return evaluate_drift(reference_df, current_df, thresholds=thresholds)


@task(name="train-and-promote-candidate")
def train_and_promote_task(
    dataset: pd.DataFrame,
    tracking_uri: str,
    model_name: str,
    thresholds: ThresholdsConfig | None = None,
    force_promote: bool = False,
) -> SklearnTrainingResult:
    """Train candidate model, enforce Fairlearn quality gates, and update MLflow aliases."""
    return train_sklearn_pipeline(
        dataset,
        tracking_uri=tracking_uri,
        model_name=model_name,
        thresholds=thresholds,
        enforce_gate=True,
        force_promote=force_promote,
    )


@flow(name="predictive-maintenance-retrain-flow")
def retrain_pipeline_flow(
    *,
    tracking_uri: str,
    feature_repo_path: Path | None = None,
    reference_df: pd.DataFrame | None = None,
    current_df: pd.DataFrame | None = None,
    force_retrain: bool = False,
    force_promote: bool = False,
    thresholds: ThresholdsConfig | None = None,
) -> RetrainFlowResult:
    """Check data drift and conditionally trigger model retraining and MLflow promotion."""
    cfg = thresholds or ThresholdsConfig()
    ref_df = (
        reference_df
        if reference_df is not None
        else load_features_task(feature_repo_path=feature_repo_path, n_samples=600, seed=42)
    )
    cur_df = (
        current_df
        if current_df is not None
        else generate_predictive_maintenance_dataset(n_samples=300, seed=99)
    )

    drift_report = check_drift_task(ref_df, cur_df, thresholds=cfg)
    if not drift_report.retrain_triggered and not force_retrain:
        return RetrainFlowResult(
            status="skipped_no_drift",
            drift_report=drift_report,
            training_result=None,
        )

    has_both_classes = cur_df["failure_risk"].nunique() >= 2 if "failure_risk" in cur_df else False
    training_dataset = cur_df if (len(cur_df) >= 200 and has_both_classes) else ref_df
    training_result = train_and_promote_task(
        dataset=training_dataset,
        tracking_uri=tracking_uri,
        model_name=cfg.model_registry.default_model_name,
        thresholds=cfg,
        force_promote=force_promote,
    )
    return RetrainFlowResult(
        status="retrained",
        drift_report=drift_report,
        training_result=training_result,
    )
