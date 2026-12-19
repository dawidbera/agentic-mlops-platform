"""Evidently-based covariate drift detection for predictive-maintenance features."""

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

from mlops.data_gen import FEATURE_COLUMNS
from platform_api.config import ThresholdsConfig


@dataclass(frozen=True)
class DriftReportResult:
    """Summary of Evidently PSI and KS drift metrics across monitored features."""

    max_psi: float
    dataset_drift_share: float
    drifted_columns: list[str]
    psi_by_column: dict[str, float]
    ks_pvalues: dict[str, float]
    retrain_triggered: bool
    evaluated_at: datetime


def _extract_value_drift_metrics(report_dict: dict[str, Any]) -> tuple[dict[str, float], float]:
    """Parse per-column ValueDrift scores and DriftedColumnsCount share from Evidently output."""
    per_column: dict[str, float] = {}
    drift_share = 0.0

    for metric in report_dict.get("metrics", []):
        config = metric.get("config", {})
        metric_type = str(config.get("type", ""))
        value = metric.get("value")
        if metric_type.endswith("DriftedColumnsCount") and isinstance(value, dict):
            drift_share = float(value.get("share", 0.0))
        elif metric_type.endswith("ValueDrift"):
            column = str(config.get("column", ""))
            if column and value is not None:
                per_column[column] = round(float(value), 4)

    return per_column, round(drift_share, 4)


def evaluate_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    thresholds: ThresholdsConfig | None = None,
) -> DriftReportResult:
    """Compare reference and current feature DataFrames using Evidently PSI and KS presets."""
    cfg = (thresholds or ThresholdsConfig()).drift_monitoring
    cols = list(FEATURE_COLUMNS)
    definition = DataDefinition(numerical_columns=cols)
    ref_features = Dataset.from_pandas(reference_df.loc[:, cols], data_definition=definition)
    cur_features = Dataset.from_pandas(current_df.loc[:, cols], data_definition=definition)

    psi_report = Report([DataDriftPreset(method="psi", threshold=cfg.psi_retrain_threshold)]).run(
        reference_data=ref_features, current_data=cur_features
    )
    psi_by_column, psi_drift_share = _extract_value_drift_metrics(psi_report.dict())

    ks_report = Report([DataDriftPreset(method="ks", threshold=cfg.ks_pvalue_threshold)]).run(
        reference_data=ref_features, current_data=cur_features
    )
    ks_pvalues, _ = _extract_value_drift_metrics(ks_report.dict())

    drifted_columns = sorted(
        col for col, psi in psi_by_column.items() if psi > cfg.psi_retrain_threshold
    )
    max_psi = max(psi_by_column.values(), default=0.0)
    retrain_triggered = (
        max_psi > cfg.psi_retrain_threshold or psi_drift_share >= cfg.dataset_drift_share_threshold
    )

    return DriftReportResult(
        max_psi=round(max_psi, 4),
        dataset_drift_share=psi_drift_share,
        drifted_columns=drifted_columns,
        psi_by_column=psi_by_column,
        ks_pvalues=ks_pvalues,
        retrain_triggered=retrain_triggered,
        evaluated_at=datetime.now(tz=UTC),
    )
