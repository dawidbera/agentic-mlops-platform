# Agentic MLOps Platform

An end-to-end MLOps and stateful Agentic AI platform unifying classical ML lifecycle governance (Feast, MLflow, PyTorch, scikit-learn, SHAP, Fairlearn, Evidently, Prefect), stateful multi-agent RAG & human-in-the-loop orchestration (LangGraph, Haystack 2.x, Qdrant), reproducible QLoRA fine-tuning (PEFT / Unsloth, vLLM / Llama.cpp), and enterprise packaging (Docker Compose, Kubernetes Helm, Databricks Asset Bundles).

> [!NOTE]
> Every subsystem runs 100% locally at zero cloud cost using deterministic CPU/SQLite/in-memory CI defaults while supporting production PostgreSQL, Redis, Qdrant, MLflow, and GPU vLLM deployments via configuration.

![Agentic MLOps Platform Demo](docs/assets/demo.gif)

## Architecture

```mermaid
flowchart TB
    subgraph Clients["Clients & Triggers"]
        UI["Analyst / API Client"]
        Cron["Drift Scheduler / CI Trigger"]
    end

    subgraph AgentLayer["Stateful Agent & RAG Layer"]
        GW["FastAPI Gateway"]
        LG["LangGraph Orchestrator (Postgres / SQLite Checkpointer)"]
        HS["Haystack RAG Pipeline"]
        QD[("Qdrant Vector DB")]
        VLLM["vLLM / Llama.cpp / Mock Serving"]
    end

    subgraph MLOpsLayer["Classical MLOps & Feature Layer"]
        PR["Prefect Orchestrator"]
        FS["Feast Feature Store (Parquet + Redis / SQLite)"]
        TR["PyTorch & scikit-learn Trainers + SHAP"]
        FG["Fairlearn + Quality Gate"]
        MLF["MLflow Tracking & Model Registry"]
        EV["Evidently Drift Detector"]
    end

    subgraph FineTune["Fine-Tuning & Databricks"]
        FT["Unsloth / PEFT QLoRA Pipeline"]
        DAB["Databricks Asset Bundle (databricks.yml)"]
    end

    subgraph Obs["Observability"]
        OTEL["OpenTelemetry + Prometheus + Grafana"]
    end

    UI --> GW --> LG
    LG --> HS --> QD
    LG --> VLLM
    LG --> MLF
    GW --> FS
    Cron --> EV --> PR
    PR --> FS --> TR --> FG --> MLF
    FT --> MLF
    FT --> VLLM
    DAB -.-> TR
    GW --> OTEL
    PR --> OTEL
```

## Runtime Flows

### Classical ML Training, Fairness Gate & Drift Retraining

```mermaid
sequenceDiagram
    autonumber
    actor Engineer as ML Engineer / Scheduler
    participant Prefect as Prefect Workflow
    participant Feast as Feast Feature Store
    participant Trainer as PyTorch / scikit-learn Trainer
    participant Gate as Fairlearn & Quality Gate
    participant MLflow as MLflow Registry
    participant Evidently as Evidently Drift Monitor

    Engineer->>Prefect: Trigger training or drift pipeline
    Prefect->>Feast: Fetch historical training features
    Feast-->>Prefect: Feature DataFrame
    Prefect->>Trainer: Train candidate model (PyTorch & sklearn)
    Trainer->>MLflow: Log params, metrics, artifacts
    Trainer->>Gate: Evaluate F1 >= 0.80, ROC-AUC >= 0.82, parity <= 0.10
    alt Quality & Fairness Gates Pass
        Gate->>MLflow: Register model & assign "challenger" alias
        MLflow-->>Prefect: Promote to "champion" when beating current champion
    else Gate Fails
        Gate-->>Prefect: Reject candidate & raise RFC 7807 QualityGateError
    end
    loop Scheduled Monitoring
        Evidently->>MLflow: Compare reference vs. current PSI / KS distributions
        alt Drift Detected (PSI > 0.25)
            Evidently->>Prefect: Trigger automated retraining flow
        end
    end
```

### Stateful LangGraph Multi-Agent & Human-in-the-Loop Flow

```mermaid
sequenceDiagram
    autonumber
    actor User as Client / Analyst
    participant API as FastAPI Gateway
    participant Graph as LangGraph Orchestrator
    participant RAG as Haystack + Qdrant
    participant ML as ML Inference Service
    participant DB as Postgres / SQLite Checkpointer
    participant LLM as vLLM / Local LLM

    User->>API: POST /api/v1/agent/query
    API->>Graph: Invoke graph with thread_id
    Graph->>DB: Load or initialize state checkpoint
    Graph->>LLM: Classify intent (RAG, ML prediction, SQL analytics)
    alt Knowledge / Policy Query
        Graph->>RAG: Hybrid dense + lexical rerank retrieval
        RAG-->>Graph: Attributed context chunks & citations
    else Risk / Maintenance Prediction
        Graph->>ML: Request champion prediction + SHAP drivers
        ML-->>Graph: Prediction + top feature drivers
    end
    Graph->>LLM: Synthesize grounded response
    alt High-Risk Action Requested
        Graph->>DB: Persist interrupt state (awaiting_approval)
        Graph-->>API: Return HTTP 202 Pending Approval + thread_id
        User->>API: POST /api/v1/agent/resume/{thread_id} (approved=true)
        API->>Graph: Resume from checkpoint & complete action
    end
    Graph-->>API: Final structured answer + citations + route
```

## Domain Model

```mermaid
erDiagram
    MODEL_VERSION ||--o{ EVALUATION_REPORT : produces
    MODEL_VERSION ||--o{ DRIFT_SNAPSHOT : monitored_by
    FEATURE_VIEW ||--o{ MODEL_VERSION : feeds
    AGENT_THREAD ||--|{ AGENT_CHECKPOINT : persists
    AGENT_THREAD ||--o{ INFERENCE_AUDIT : logs

    MODEL_VERSION {
        string model_name
        string version
        string alias
        string framework
        float f1_score
        float fairness_parity_diff
        datetime created_at
    }
    FEATURE_VIEW {
        string name
        string entity_key
        string ttl
        string source_type
    }
    DRIFT_SNAPSHOT {
        string snapshot_id
        string model_version
        float dataset_drift_share
        float max_psi
        boolean retrain_triggered
        datetime evaluated_at
    }
    AGENT_THREAD {
        string thread_id
        string user_role
        string status
        datetime updated_at
    }
    AGENT_CHECKPOINT {
        string checkpoint_id
        string thread_id
        string current_node
        json state_payload
        datetime created_at
    }
    INFERENCE_AUDIT {
        string trace_id
        string thread_id
        string model_used
        int latency_ms
        datetime timestamp
    }
```

## API Contracts

All error responses conform to RFC 7807 `ProblemDetails` (`application/problem+json`):

```json
{
  "type": "https://platform.internal/errors/quality-gate-failed",
  "title": "Quality Gate Failed",
  "status": 422,
  "detail": "Fairness demographic parity difference 0.14 exceeds threshold 0.10",
  "instance": "/api/v1/pipelines/retrain",
  "trace_id": "otel-7f3c91a2"
}
```

| Method & Path | Purpose | Request Schema | Response Schema |
| --- | --- | --- | --- |
| `POST /api/v1/predict` | Online ML inference via Feast + MLflow champion | `{ "entity_id": str, "features_override": dict \| null }` | `{ "prediction": int, "probability": float, "model_version": str, "top_drivers": list, "trace_id": str }` |
| `POST /api/v1/agent/query` | Run stateful LangGraph multi-agent workflow | `{ "query": str, "thread_id": str \| null, "require_approval_for_actions": bool }` | `{ "status": "completed" \| "awaiting_approval" \| "rejected", "thread_id": str, "answer": str, "citations": list, "route": str }` |
| `POST /api/v1/agent/resume/{thread_id}` | Resume interrupted HITL workflow | `{ "approved": bool, "reviewer": str, "comment": str \| null }` | `{ "status": "completed" \| "rejected", "thread_id": str, "result": dict }` |
| `POST /api/v1/pipelines/retrain` | Trigger Prefect retraining & MLflow gate | `{ "dataset_path": str \| null, "force_promote": bool }` | `{ "run_id": str, "status": str, "candidate_version": str \| null }` |
| `GET /api/v1/models/status` | Champion/challenger metadata & latest drift | Query: `?model_name=predictive_maintenance` | `{ "champion": dict \| null, "challenger": dict \| null, "latest_drift": dict }` |
| `GET /healthz` | Liveness and subsystem readiness probe | None | `{ "status": "ok", "mlflow": str, "feast": str, "qdrant": str, "llm": str }` |
| `GET /metrics` | Prometheus metrics scrape endpoint | None | OpenMetrics / Prometheus text format |

## Quickstart

### Local Verification

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
make verify
```

### Bootstrap & Run API

```bash
make bootstrap
make run
```

### Docker Compose Stack

```bash
make up
# Optional GPU profile for local vLLM serving:
docker compose --profile gpu up -d
```

### Kubernetes (Helm) & Databricks

```bash
helm lint deploy/helm/mlops-platform
helm template mlops-platform deploy/helm/mlops-platform
databricks bundle validate -t dev
```

See [docs/architecture.md](docs/architecture.md) for component internals and configuration details.
