# Architecture Guide

## Overview

`agentic-mlops-platform` separates concerns into four cooperating Python packages under `src/` alongside declarative deployment manifests:

- `src/platform_api/`: FastAPI gateway, Pydantic v2 contracts, RFC 7807 `ProblemDetails` error handlers, OpenTelemetry tracing, and Prometheus `/metrics` instrumentation.
- `src/mlops/`: Deterministic industrial telemetry generator (`data_gen.py`), Feast materialization and lookup helpers (`feature_store.py`), scikit-learn and PyTorch trainers (`train_sklearn.py`, `train_pytorch.py`), Fairlearn parity/quality gate (`fairness_gate.py`), MLflow alias promotion (`registry.py`), Evidently PSI/KS drift detector (`drift_monitor.py`), and Prefect orchestration (`flows.py`).
- `src/agents/`: Haystack 2.x + Qdrant hybrid vector indexing and lexical reranking (`haystack_rag.py`), LangGraph multi-agent routing, compliance guardrails, and human-in-the-loop interrupts (`nodes.py`, `graph.py`), and PostgreSQL/SQLite persistence (`checkpointer.py`).
- `src/finetuning/`: Instruction dataset preparation (`prepare_dataset.py`), Unsloth/PEFT QLoRA adapter training with CPU CI fallback (`train_qlora.py`), and base-vs-tuned evaluation in MLflow (`evaluate_vllm.py`).

## Configuration & Thresholds

- `configs/thresholds.yaml`: Controls `min_f1` (`0.80`), `min_roc_auc` (`0.82`), `max_demographic_parity_diff` (`0.10`), and `psi_retrain_threshold` (`0.25`).
- `configs/vllm.yaml`: Selects serving backend (`mock`, `vllm`, or `llama_cpp`), OpenAI-compatible base URL, and CPU fallback options.
- `feature_repo/feature_store.yaml`: Uses local SQLite online store by default; `feature_repo/feature_store_redis.yaml` switches to Redis for Docker Compose and Kubernetes.

## Deployment Topologies

- **Local Development / CI**: SQLite MLflow store, SQLite Feast online store, SQLite LangGraph checkpointer, in-memory Qdrant, and mock OpenAI-compatible LLM backend.
- **Docker Compose (`docker-compose.yml`)**: Runs FastAPI, MLflow, PostgreSQL, Redis, Qdrant, Prefect Server, Prometheus, Grafana, and an optional `gpu` profile for `vllm`.
- **Kubernetes (`deploy/helm/mlops-platform/`)**: Deployment, ConfigMap, ClusterIP Service, liveness/readiness probes on `/healthz`, and CPU HorizontalPodAutoscaler.
- **Databricks (`databricks.yml`)**: Databricks Asset Bundle defining `training_job`, scheduled `drift_monitor_job`, and `batch_scoring_job` across `dev` and `prod` targets.
