"""PyTorch predictive-maintenance training pipeline with gradient attribution and MLflow."""

from dataclasses import dataclass
from typing import Any

import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn

from mlops.data_gen import FEATURE_COLUMNS, SENSITIVE_COLUMN, TARGET_COLUMN
from mlops.fairness_gate import (
    EvaluationMetrics,
    enforce_quality_gate,
    evaluate_quality_and_fairness,
    format_top_drivers,
)
from mlops.registry import configure_mlflow, promote_if_qualified
from platform_api.config import ThresholdsConfig


class MaintenanceMLP(nn.Module):
    """Compact PyTorch MLP for binary predictive-maintenance classification."""

    def __init__(self, input_dim: int = len(FEATURE_COLUMNS)) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw failure-risk logits for input feature tensors."""
        out: torch.Tensor = self.net(x)
        return out


@dataclass(frozen=True)
class PyTorchTrainingResult:
    """Outcome of a PyTorch training and MLflow registration run."""

    run_id: str
    model_version: str
    alias: str
    metrics: EvaluationMetrics
    top_drivers: list[dict[str, float | str]]
    model_uri: str


def _compute_gradient_drivers(
    model: MaintenanceMLP,
    sample_scaled: np.ndarray[Any, Any],
) -> list[dict[str, float | str]]:
    """Compute local input-gradient feature attributions for a sample row."""
    model.eval()
    tensor_x = torch.tensor(sample_scaled[:1], dtype=torch.float32, requires_grad=True)
    logit = model(tensor_x).sum()
    logit.backward()
    grad = tensor_x.grad
    attributions = (
        (grad * tensor_x).detach().numpy()
        if grad is not None
        else np.zeros((1, len(FEATURE_COLUMNS)))
    )
    return format_top_drivers(FEATURE_COLUMNS, attributions[0])


def train_pytorch_pipeline(
    dataset: pd.DataFrame,
    *,
    tracking_uri: str,
    model_name: str = "predictive_maintenance_torch",
    experiment_name: str = "predictive-maintenance",
    epochs: int = 45,
    thresholds: ThresholdsConfig | None = None,
    enforce_gate: bool = True,
    force_promote: bool = False,
) -> PyTorchTrainingResult:
    """Train a PyTorch MLP, evaluate Fairlearn gates, and register in MLflow."""
    cfg = thresholds or ThresholdsConfig()
    client = configure_mlflow(tracking_uri, experiment_name)

    torch.manual_seed(42)
    x_data = dataset.loc[:, list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
    y_data = dataset[TARGET_COLUMN].to_numpy(dtype=np.float32)
    sensitive = dataset[SENSITIVE_COLUMN].to_numpy()

    x_train, x_test, y_train, y_test, _, sens_test = train_test_split(
        x_data,
        y_data,
        sensitive,
        test_size=0.25,
        random_state=42,
        stratify=y_data.astype(np.int64),
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train).astype(np.float32)
    x_test_scaled = scaler.transform(x_test).astype(np.float32)

    model = MaintenanceMLP(input_dim=len(FEATURE_COLUMNS))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    criterion = nn.BCEWithLogitsLoss()

    train_x_t = torch.from_numpy(x_train_scaled)
    train_y_t = torch.from_numpy(y_train).unsqueeze(1)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(train_x_t)
        loss = criterion(logits, train_y_t)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        test_logits = model(torch.from_numpy(x_test_scaled)).squeeze(1)
        y_prob = torch.sigmoid(test_logits).numpy()
        y_pred = (y_prob >= 0.5).astype(np.int64)

    metrics = evaluate_quality_and_fairness(
        y_true=y_test.astype(np.int64),
        y_pred=y_pred,
        y_prob=y_prob,
        sensitive_features=sens_test,
        gates=cfg.quality_gates,
    )
    top_drivers = _compute_gradient_drivers(model, x_test_scaled)

    with mlflow.start_run(run_name="pytorch-mlp") as run:
        mlflow.log_params(
            {
                "framework": "pytorch",
                "epochs": epochs,
                "n_train": len(x_train),
                "n_test": len(x_test),
            }
        )
        mlflow.log_metrics(
            {
                "f1": metrics.f1,
                "roc_auc": metrics.roc_auc,
                "accuracy": metrics.accuracy,
                "demographic_parity_diff": metrics.demographic_parity_diff,
            }
        )
        model_info = mlflow.pytorch.log_model(
            pytorch_model=model,
            name="model",
            registered_model_name=model_name,
            input_example=x_test_scaled[:2],
        )
        run_id = run.info.run_id

    if enforce_gate:
        enforce_quality_gate(metrics)

    versions = client.search_model_versions(f"run_id='{run_id}' and name='{model_name}'")
    version = str(versions[0].version) if versions else "1"

    alias = promote_if_qualified(
        client,
        model_name=model_name,
        version=version,
        metrics=metrics,
        registry_cfg=cfg.model_registry,
        force_promote=force_promote,
    )

    return PyTorchTrainingResult(
        run_id=run_id,
        model_version=version,
        alias=alias,
        metrics=metrics,
        top_drivers=top_drivers,
        model_uri=str(model_info.model_uri),
    )
