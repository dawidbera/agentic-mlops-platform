"""ML validation tests for sklearn/PyTorch training, SHAP drivers, Fairlearn gate, and MLflow."""

from pathlib import Path

import numpy as np
import pytest
from mlflow.tracking import MlflowClient

from mlops.data_gen import generate_predictive_maintenance_dataset
from mlops.fairness_gate import enforce_quality_gate, evaluate_quality_and_fairness
from mlops.train_pytorch import train_pytorch_pipeline
from mlops.train_sklearn import train_sklearn_pipeline
from platform_api.errors import QualityGateError


def test_sklearn_and_pytorch_training_promote_champion_in_mlflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify both trainers hit F1 >= 0.80, pass fairness gates, and register MLflow models."""
    monkeypatch.chdir(tmp_path)
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    dataset = generate_predictive_maintenance_dataset(n_samples=600, seed=42)

    sklearn_res = train_sklearn_pipeline(
        dataset,
        tracking_uri=tracking_uri,
        model_name="predictive_maintenance",
    )
    assert sklearn_res.metrics.passed
    assert sklearn_res.metrics.f1 >= 0.80
    assert sklearn_res.metrics.demographic_parity_diff <= 0.10
    assert sklearn_res.alias == "champion"
    assert len(sklearn_res.top_drivers) == 3

    torch_res = train_pytorch_pipeline(
        dataset,
        tracking_uri=tracking_uri,
        model_name="predictive_maintenance_torch",
        epochs=45,
    )
    assert torch_res.metrics.passed
    assert torch_res.metrics.f1 >= 0.80
    assert torch_res.metrics.demographic_parity_diff <= 0.10
    assert torch_res.alias == "champion"
    assert len(torch_res.top_drivers) == 3

    client = MlflowClient(tracking_uri=tracking_uri)
    champ = client.get_model_version_by_alias("predictive_maintenance", "champion")
    assert str(champ.version) == sklearn_res.model_version


def test_fairness_and_quality_gate_rejects_biased_or_weak_predictions() -> None:
    """Verify Fairlearn parity violations and low F1 raise QualityGateError."""
    y_true = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    y_pred = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    y_prob = np.array([0.9, 0.9, 0.8, 0.8, 0.1, 0.1, 0.2, 0.2])
    sensitive = np.array(["eu-west"] * 4 + ["us-east"] * 4)

    metrics = evaluate_quality_and_fairness(y_true, y_pred, y_prob, sensitive)
    assert not metrics.passed
    assert metrics.demographic_parity_diff > 0.10

    with pytest.raises(QualityGateError, match="demographic parity"):
        enforce_quality_gate(metrics)
