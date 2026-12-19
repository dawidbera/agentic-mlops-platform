"""Service container wiring Feast, MLflow, Evidently, Prefect, Haystack, and LangGraph."""

from pathlib import Path
from typing import Any
from uuid import uuid4

import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.pipeline import Pipeline

from agents.graph import AgentOrchestrator
from agents.haystack_rag import HaystackRagService
from mlops.data_gen import FEATURE_COLUMNS, generate_predictive_maintenance_dataset
from mlops.drift_monitor import DriftReportResult, evaluate_drift
from mlops.feature_store import get_online_features
from mlops.flows import retrain_pipeline_flow
from mlops.registry import get_model_version_by_alias
from mlops.train_sklearn import explain_prediction_sklearn, train_sklearn_pipeline
from platform_api.config import (
    PlatformSettings,
    ThresholdsConfig,
    load_thresholds_config,
    load_vllm_config,
)
from platform_api.errors import ResourceNotFoundError
from platform_api.telemetry import AGENT_QUERY_COUNT, PREDICTION_COUNT


class PlatformServices:
    """Lifecycle-managed container of MLOps and Agentic AI runtime services."""

    def __init__(self, settings: PlatformSettings) -> None:
        self.settings = settings
        self.thresholds: ThresholdsConfig = load_thresholds_config(settings.config_dir)
        self.vllm_config = load_vllm_config(settings.config_dir)
        self.rag_service = HaystackRagService(
            qdrant_url=settings.qdrant_url,
            in_memory=settings.qdrant_in_memory,
        )
        self.rag_service.seed_default_knowledge_base()
        self.latest_drift_report: DriftReportResult | None = None
        self.orchestrator = AgentOrchestrator(
            rag_service=self.rag_service,
            checkpointer_dsn=settings.checkpointer_dsn,
            llm_config=self.vllm_config,
            predict_fn=self._predict_for_agent,
        )

    def close(self) -> None:
        """Close persistent resources held by child orchestrators."""
        self.orchestrator.close()

    def _predict_for_agent(self, asset_id: str) -> dict[str, Any]:
        """Bridge LangGraph ml_predict_node to live prediction or deterministic fallback."""
        try:
            return self.predict(entity_id=asset_id, features_override=None, trace_id="otel-agent")
        except ResourceNotFoundError:
            dataset = generate_predictive_maintenance_dataset(n_samples=60, seed=42)
            row = dataset.iloc[0]
            return {
                "asset_id": asset_id,
                "prediction": int(row["failure_risk"]),
                "probability": 0.85 if int(row["failure_risk"]) == 1 else 0.15,
                "model_version": "untrained-fallback",
                "top_drivers": [
                    {
                        "feature": "vibration_mm_s",
                        "shap_value": round(float(row["vibration_mm_s"]), 3),
                    }
                ],
            }

    def _load_champion_pipeline(self, model_name: str) -> tuple[Pipeline, str]:
        """Load the registered MLflow champion sklearn pipeline and version."""
        client = MlflowClient(tracking_uri=self.settings.mlflow_tracking_uri)
        champion_alias = self.thresholds.model_registry.champion_alias
        mv = get_model_version_by_alias(client, model_name, champion_alias)
        if mv is None:
            raise ResourceNotFoundError(
                f"No '{champion_alias}' model registered for '{model_name}'. "
                "Trigger /api/v1/pipelines/retrain first."
            )
        mlflow.set_tracking_uri(self.settings.mlflow_tracking_uri)
        pipeline: Pipeline = mlflow.sklearn.load_model(f"models:/{model_name}@{champion_alias}")
        return pipeline, str(mv.version)

    def _resolve_feature_row(
        self,
        entity_id: str,
        features_override: dict[str, float | int] | None,
    ) -> pd.DataFrame:
        """Fetch online features from Feast when available and apply explicit overrides."""
        feature_values: dict[str, float | int] = {
            "temperature_c": 70.0,
            "vibration_mm_s": 3.1,
            "pressure_bar": 5.4,
            "rpm": 1450.0,
            "operating_hours": 2200.0,
            "error_count_24h": 1,
        }

        if (self.settings.feast_repo_path / "data" / "online_store.db").exists():
            online_rows = get_online_features(self.settings.feast_repo_path, [entity_id])
            if online_rows:
                row = online_rows[0]
                for col in FEATURE_COLUMNS:
                    val = row.get(col)
                    if val is not None:
                        feature_values[col] = val

        if features_override:
            for col, val in features_override.items():
                if col in FEATURE_COLUMNS:
                    feature_values[col] = val

        return pd.DataFrame([{col: feature_values[col] for col in FEATURE_COLUMNS}])

    def predict(
        self,
        *,
        entity_id: str,
        features_override: dict[str, float | int] | None,
        trace_id: str,
    ) -> dict[str, Any]:
        """Execute online prediction via Feast features, MLflow champion, and SHAP."""
        model_name = self.thresholds.model_registry.default_model_name
        pipeline, version = self._load_champion_pipeline(model_name)
        feature_df = self._resolve_feature_row(entity_id, features_override)

        prediction = int(pipeline.predict(feature_df)[0])
        probability = round(float(pipeline.predict_proba(feature_df)[0][1]), 4)
        background_df = generate_predictive_maintenance_dataset(n_samples=80, seed=42)
        top_drivers = explain_prediction_sklearn(pipeline, feature_df, background_df)

        PREDICTION_COUNT.labels(model_name=model_name, prediction=str(prediction)).inc()
        return {
            "asset_id": entity_id,
            "prediction": prediction,
            "probability": probability,
            "model_version": version,
            "top_drivers": top_drivers,
            "trace_id": trace_id,
        }

    def trigger_retrain(
        self,
        *,
        dataset_path: str | None = None,
        force_promote: bool = False,
    ) -> dict[str, Any]:
        """Run drift check and Prefect/sklearn retraining pipeline."""
        reference_df = generate_predictive_maintenance_dataset(n_samples=450, seed=42)

        if dataset_path is not None:
            path = Path(dataset_path)
            if not path.exists():
                raise ResourceNotFoundError(f"Dataset file '{dataset_path}' not found")
            current_df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
            self.latest_drift_report = evaluate_drift(
                reference_df, current_df, thresholds=self.thresholds
            )
            train_res = train_sklearn_pipeline(
                current_df,
                tracking_uri=self.settings.mlflow_tracking_uri,
                model_name=self.thresholds.model_registry.default_model_name,
                thresholds=self.thresholds,
                enforce_gate=not force_promote,
                force_promote=force_promote,
            )
            return {
                "run_id": train_res.run_id,
                "status": "retrained",
                "candidate_version": train_res.model_version,
            }

        flow_res = retrain_pipeline_flow(
            tracking_uri=self.settings.mlflow_tracking_uri,
            feature_repo_path=(
                self.settings.feast_repo_path if self.settings.feast_repo_path.exists() else None
            ),
            reference_df=reference_df,
            force_retrain=force_promote,
            force_promote=force_promote,
            thresholds=self.thresholds,
        )
        self.latest_drift_report = flow_res.drift_report
        return {
            "run_id": (
                flow_res.training_result.run_id
                if flow_res.training_result is not None
                else f"drift-{uuid4().hex[:8]}"
            ),
            "status": flow_res.status,
            "candidate_version": (
                flow_res.training_result.model_version
                if flow_res.training_result is not None
                else None
            ),
        }

    def get_model_status(self, model_name: str) -> dict[str, Any]:
        """Return champion/challenger MLflow metadata and latest Evidently drift summary."""
        client = MlflowClient(tracking_uri=self.settings.mlflow_tracking_uri)
        reg = self.thresholds.model_registry

        def _serialize_version(alias: str) -> dict[str, Any] | None:
            mv = get_model_version_by_alias(client, model_name, alias)
            if mv is None:
                return None
            run = client.get_run(mv.run_id)
            return {
                "model_name": model_name,
                "version": str(mv.version),
                "alias": alias,
                "run_id": mv.run_id,
                "metrics": {k: round(float(v), 4) for k, v in run.data.metrics.items()},
                "tags": dict(mv.tags),
            }

        drift_payload: dict[str, Any]
        if self.latest_drift_report is not None:
            drift_payload = {
                "max_psi": self.latest_drift_report.max_psi,
                "dataset_drift_share": self.latest_drift_report.dataset_drift_share,
                "drifted_columns": self.latest_drift_report.drifted_columns,
                "retrain_triggered": self.latest_drift_report.retrain_triggered,
                "evaluated_at": self.latest_drift_report.evaluated_at.isoformat(),
            }
        else:
            drift_payload = {"status": "not_evaluated"}

        return {
            "champion": _serialize_version(reg.champion_alias),
            "challenger": _serialize_version(reg.challenger_alias),
            "latest_drift": drift_payload,
        }

    def run_agent_query(
        self,
        *,
        query: str,
        thread_id: str | None,
        require_approval_for_actions: bool,
    ) -> dict[str, Any]:
        """Execute stateful LangGraph query and record Prometheus counters."""
        result = self.orchestrator.run_query(
            query=query,
            thread_id=thread_id,
            require_approval_for_actions=require_approval_for_actions,
        )
        AGENT_QUERY_COUNT.labels(route=result["route"], status=result["status"]).inc()
        return result

    def resume_agent_thread(
        self,
        *,
        thread_id: str,
        approved: bool,
        reviewer: str,
        comment: str | None,
    ) -> dict[str, Any]:
        """Resume interrupted agent workflow from persisted checkpointer."""
        return self.orchestrator.resume_thread(
            thread_id,
            approved=approved,
            reviewer=reviewer,
            comment=comment,
        )
