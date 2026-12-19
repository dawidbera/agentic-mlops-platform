"""Scikit-learn predictive-maintenance training pipeline with SHAP and MLflow."""

from dataclasses import dataclass
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from mlops.data_gen import FEATURE_COLUMNS, SENSITIVE_COLUMN, TARGET_COLUMN
from mlops.fairness_gate import (
    EvaluationMetrics,
    enforce_quality_gate,
    evaluate_quality_and_fairness,
    format_top_drivers,
)
from mlops.registry import configure_mlflow, promote_if_qualified
from platform_api.config import ThresholdsConfig


@dataclass(frozen=True)
class SklearnTrainingResult:
    """Outcome of a scikit-learn training and MLflow registration run."""

    run_id: str
    model_version: str
    alias: str
    metrics: EvaluationMetrics
    top_drivers: list[dict[str, float | str]]
    model_uri: str


def explain_prediction_sklearn(
    pipeline: Pipeline,
    sample_df: pd.DataFrame,
    background_df: pd.DataFrame | None = None,
) -> list[dict[str, float | str]]:
    """Compute SHAP feature attributions for a single sample using LinearExplainer."""
    scaler: StandardScaler = pipeline.named_steps["scaler"]
    clf: LogisticRegression = pipeline.named_steps["clf"]
    ref = background_df if background_df is not None else sample_df
    ref_scaled = scaler.transform(ref.loc[:, list(FEATURE_COLUMNS)])
    sample_scaled = scaler.transform(sample_df.loc[:, list(FEATURE_COLUMNS)])

    explainer = shap.LinearExplainer(clf, ref_scaled)
    shap_values: Any = explainer.shap_values(sample_scaled)
    return format_top_drivers(FEATURE_COLUMNS, np.asarray(shap_values)[0])


def train_sklearn_pipeline(
    dataset: pd.DataFrame,
    *,
    tracking_uri: str,
    model_name: str = "predictive_maintenance",
    experiment_name: str = "predictive-maintenance",
    thresholds: ThresholdsConfig | None = None,
    enforce_gate: bool = True,
    force_promote: bool = False,
) -> SklearnTrainingResult:
    """Train a scikit-learn classifier, evaluate Fairlearn gates, and register in MLflow."""
    cfg = thresholds or ThresholdsConfig()
    client = configure_mlflow(tracking_uri, experiment_name)

    x_data = dataset.loc[:, list(FEATURE_COLUMNS)]
    y_data = dataset[TARGET_COLUMN].to_numpy()
    sensitive = dataset[SENSITIVE_COLUMN].to_numpy()

    x_train, x_test, y_train, y_test, _, sens_test = train_test_split(
        x_data,
        y_data,
        sensitive,
        test_size=0.25,
        random_state=42,
        stratify=y_data,
    )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, random_state=42)),
        ]
    )
    pipeline.fit(x_train, y_train)

    y_pred = pipeline.predict(x_test)
    y_prob = pipeline.predict_proba(x_test)[:, 1]
    metrics = evaluate_quality_and_fairness(
        y_true=y_test,
        y_pred=y_pred,
        y_prob=y_prob,
        sensitive_features=sens_test,
        gates=cfg.quality_gates,
    )

    top_drivers = explain_prediction_sklearn(pipeline, x_test.iloc[[0]], x_train.iloc[:100])

    with mlflow.start_run(run_name="sklearn-logistic-regression") as run:
        mlflow.log_params(
            {
                "framework": "scikit-learn",
                "model_type": "LogisticRegression",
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
        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            registered_model_name=model_name,
            input_example=x_test.iloc[:2],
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

    return SklearnTrainingResult(
        run_id=run_id,
        model_version=version,
        alias=alias,
        metrics=metrics,
        top_drivers=top_drivers,
        model_uri=str(model_info.model_uri),
    )
