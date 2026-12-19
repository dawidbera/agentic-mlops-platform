"""Configuration models and YAML/environment loaders for the platform API."""

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_repo_root() -> Path:
    """Resolve the repository root directory from this module's location."""
    return Path(__file__).resolve().parents[2]


class ModelRegistryConfig(BaseModel):
    """Configuration for MLflow model registry names and aliases."""

    default_model_name: str = "predictive_maintenance"
    champion_alias: str = "champion"
    challenger_alias: str = "challenger"


class QualityGatesConfig(BaseModel):
    """Thresholds enforced before promoting candidate ML models."""

    min_f1: float = 0.80
    min_roc_auc: float = 0.82
    max_demographic_parity_diff: float = 0.10


class DriftMonitoringConfig(BaseModel):
    """Drift thresholds used by Evidently to trigger automated retraining."""

    psi_retrain_threshold: float = 0.25
    ks_pvalue_threshold: float = 0.05
    dataset_drift_share_threshold: float = 0.30


class ThresholdsConfig(BaseModel):
    """Root schema for configs/thresholds.yaml."""

    model_registry: ModelRegistryConfig = Field(default_factory=ModelRegistryConfig)
    quality_gates: QualityGatesConfig = Field(default_factory=QualityGatesConfig)
    drift_monitoring: DriftMonitoringConfig = Field(default_factory=DriftMonitoringConfig)


class LlmServingConfig(BaseModel):
    """Schema for the serving section of configs/vllm.yaml."""

    backend: str = "mock"
    base_url: str = "http://localhost:8001/v1"
    model_id: str = "Qwen/Qwen2.5-3B-Instruct"
    max_tokens: int = 512
    temperature: float = 0.1
    timeout_seconds: int = 30


class VllmConfig(BaseModel):
    """Root schema for configs/vllm.yaml."""

    serving: LlmServingConfig = Field(default_factory=LlmServingConfig)


class PlatformSettings(BaseSettings):
    """Runtime settings loaded from environment variables and YAML configs."""

    model_config = SettingsConfigDict(env_prefix="PLATFORM_", extra="ignore")

    app_name: str = "Agentic MLOps Platform"
    app_version: str = "0.1.0"
    config_dir: Path = Field(default_factory=lambda: _default_repo_root() / "configs")
    mlflow_tracking_uri: str = "sqlite:///mlruns.db"
    feast_repo_path: Path = Field(default_factory=lambda: _default_repo_root() / "feature_repo")
    qdrant_url: str = "http://localhost:6333"
    qdrant_in_memory: bool = True
    checkpointer_dsn: str = ":memory:"
    probe_external_services: bool = False


def _load_yaml_dict(path: Path) -> dict[str, Any]:
    """Load a YAML mapping from disk, returning an empty mapping if missing."""
    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        return raw
    return {}


@lru_cache(maxsize=1)
def get_settings() -> PlatformSettings:
    """Return cached platform runtime settings."""
    return PlatformSettings()


def load_thresholds_config(config_dir: Path | None = None) -> ThresholdsConfig:
    """Load model quality and drift thresholds from thresholds.yaml."""
    resolved_dir = config_dir or get_settings().config_dir
    data = _load_yaml_dict(resolved_dir / "thresholds.yaml")
    return ThresholdsConfig.model_validate(data)


def load_vllm_config(config_dir: Path | None = None) -> VllmConfig:
    """Load local LLM serving settings from vllm.yaml."""
    resolved_dir = config_dir or get_settings().config_dir
    data = _load_yaml_dict(resolved_dir / "vllm.yaml")
    return VllmConfig.model_validate(data)
