"""Shared MLflow model registry and alias promotion helpers."""

from typing import Any

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from mlops.fairness_gate import EvaluationMetrics
from platform_api.config import ModelRegistryConfig


def get_model_version_by_alias(
    client: MlflowClient,
    model_name: str,
    alias: str,
) -> Any | None:
    """Look up an MLflow model version by alias, returning None when absent."""
    try:
        return client.get_model_version_by_alias(name=model_name, alias=alias)
    except MlflowException:
        return None


def promote_if_qualified(
    client: MlflowClient,
    *,
    model_name: str,
    version: str,
    metrics: EvaluationMetrics,
    registry_cfg: ModelRegistryConfig | None = None,
    force_promote: bool = False,
) -> str:
    """Assign challenger alias and promote to champion when beating the current champion."""
    cfg = registry_cfg or ModelRegistryConfig()
    client.set_registered_model_alias(
        name=model_name,
        alias=cfg.challenger_alias,
        version=version,
    )
    client.set_model_version_tag(
        name=model_name,
        version=version,
        key="f1",
        value=f"{metrics.f1:.4f}",
    )
    client.set_model_version_tag(
        name=model_name,
        version=version,
        key="demographic_parity_diff",
        value=f"{metrics.demographic_parity_diff:.4f}",
    )

    if not metrics.passed and not force_promote:
        return cfg.challenger_alias

    current_champion = get_model_version_by_alias(client, model_name, cfg.champion_alias)
    should_promote = force_promote or current_champion is None
    if not should_promote and current_champion is not None:
        champion_run = client.get_run(current_champion.run_id)
        champion_f1 = float(champion_run.data.metrics.get("f1", 0.0))
        should_promote = metrics.f1 >= champion_f1

    if should_promote:
        client.set_registered_model_alias(
            name=model_name,
            alias=cfg.champion_alias,
            version=version,
        )
        return cfg.champion_alias

    return cfg.challenger_alias


def configure_mlflow(tracking_uri: str, experiment_name: str) -> MlflowClient:
    """Configure MLflow tracking URI and active experiment, returning a client."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    return MlflowClient(tracking_uri=tracking_uri)
