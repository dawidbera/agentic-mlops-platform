"""ML validation tests for Evidently drift detection and Prefect retraining flow."""

from pathlib import Path

import pytest
from prefect.testing.utilities import prefect_test_harness

from mlops.data_gen import generate_predictive_maintenance_dataset
from mlops.drift_monitor import evaluate_drift
from mlops.flows import retrain_pipeline_flow


def test_evidently_drift_monitor_detects_covariate_shift() -> None:
    """Verify PSI <= 0.25 on matching distributions and PSI > 0.25 under covariate shift."""
    reference_df = generate_predictive_maintenance_dataset(n_samples=400, seed=42)
    stable_df = generate_predictive_maintenance_dataset(n_samples=400, seed=101, drift_shift=0.0)
    drifted_df = generate_predictive_maintenance_dataset(n_samples=400, seed=202, drift_shift=1.2)

    stable_report = evaluate_drift(reference_df, stable_df)
    assert stable_report.max_psi <= 0.25
    assert not stable_report.retrain_triggered

    drifted_report = evaluate_drift(reference_df, drifted_df)
    assert drifted_report.max_psi > 0.25
    assert drifted_report.retrain_triggered
    assert len(drifted_report.drifted_columns) >= 1


def test_prefect_flow_skips_when_stable_and_retrains_on_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Prefect flow triggers retraining only when PSI drift exceeds threshold."""
    monkeypatch.chdir(tmp_path)
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"

    reference_df = generate_predictive_maintenance_dataset(n_samples=500, seed=42)
    stable_df = generate_predictive_maintenance_dataset(n_samples=350, seed=77, drift_shift=0.0)
    drifted_df = generate_predictive_maintenance_dataset(n_samples=350, seed=88, drift_shift=1.2)

    with prefect_test_harness():
        skipped_res = retrain_pipeline_flow(
            tracking_uri=tracking_uri,
            reference_df=reference_df,
            current_df=stable_df,
        )
        assert skipped_res.status == "skipped_no_drift"
        assert skipped_res.training_result is None

        retrained_res = retrain_pipeline_flow(
            tracking_uri=tracking_uri,
            reference_df=reference_df,
            current_df=drifted_df,
        )
        assert retrained_res.status == "retrained"
        assert retrained_res.drift_report.retrain_triggered
        assert retrained_res.training_result is not None
        assert retrained_res.training_result.metrics.passed
        assert retrained_res.training_result.alias == "champion"
