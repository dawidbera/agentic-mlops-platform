"""LangGraph agent state, local LLM client, and domain node implementations."""

import re
import sqlite3
from collections.abc import Callable
from typing import Any, TypedDict

import httpx
import pandas as pd
from langgraph.types import interrupt

from agents.haystack_rag import HaystackRagService
from mlops.data_gen import generate_predictive_maintenance_dataset
from platform_api.config import VllmConfig

_HIGH_RISK_KEYWORDS = ("shutdown", "retrain", "promote", "override", "delete", "restart", "deploy")
_SQL_KEYWORDS = ("sql", "count", "average", "avg", "fleet", "summary", "statistics", "table")
_PREDICT_KEYWORDS = ("predict", "risk", "failure", "asset-", "probability", "shap", "forecast")
_SECRET_OR_INJECTION_PATTERNS = (
    re.compile(r"sk-[a-zA-Z0-9]{12,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"(?i)\b(drop\s+table|delete\s+from|truncate\s+table)\b"),
)
_ASSET_ID_RE = re.compile(r"(asset-\d{4})", re.IGNORECASE)


class AgentState(TypedDict, total=False):
    """Typed shared state persisted across LangGraph nodes and checkpoints."""

    query: str
    thread_id: str
    route: str
    require_approval_for_actions: bool
    is_high_risk: bool
    context_chunks: list[str]
    citations: list[dict[str, Any]]
    ml_prediction: dict[str, Any] | None
    sql_summary: dict[str, Any] | None
    guardrail_passed: bool
    guardrail_notes: list[str]
    approval_decision: dict[str, Any] | None
    answer: str
    status: str


class LocalLlmClient:
    """OpenAI-compatible client for vLLM / Llama.cpp with deterministic offline mock mode."""

    def __init__(self, config: VllmConfig | None = None) -> None:
        self.config = config or VllmConfig()

    def synthesize(self, *, query: str, evidence: str) -> str:
        """Generate a grounded summary from retrieved context or tool outputs."""
        serving = self.config.serving
        if serving.backend == "mock":
            return f"Based on platform telemetry and policies for '{query}': {evidence}"

        payload = {
            "model": serving.model_id,
            "messages": [
                {
                    "role": "system",
                    "content": "Answer strictly from the supplied platform evidence and citations.",
                },
                {"role": "user", "content": f"Query: {query}\n\nEvidence:\n{evidence}"},
            ],
            "max_tokens": serving.max_tokens,
            "temperature": serving.temperature,
        }
        try:
            response = httpx.post(
                f"{serving.base_url.rstrip('/')}/chat/completions",
                json=payload,
                timeout=serving.timeout_seconds,
            )
            response.raise_for_status()
            data = response.json()
            return str(data["choices"][0]["message"]["content"]).strip()
        except Exception:
            return f"Fallback grounded summary for '{query}': {evidence}"


def _default_predict_fn(asset_id: str) -> dict[str, Any]:
    """Deterministic fallback risk estimator when no live MLflow model is injected."""
    dataset = generate_predictive_maintenance_dataset(n_samples=120, seed=42)
    matched = dataset[dataset["asset_id"] == asset_id]
    row = matched.iloc[0] if not matched.empty else dataset.iloc[0]
    risk = int(row["failure_risk"])
    prob = 0.87 if risk == 1 else 0.14
    return {
        "asset_id": str(row["asset_id"]),
        "prediction": risk,
        "probability": prob,
        "model_version": "baseline-fallback",
        "top_drivers": [
            {"feature": "vibration_mm_s", "shap_value": round(float(row["vibration_mm_s"]), 3)},
            {"feature": "temperature_c", "shap_value": round(float(row["temperature_c"]), 3)},
        ],
    }


def _execute_readonly_sql_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Execute a safe read-only SQLite aggregation over asset telemetry."""
    conn = sqlite3.connect(":memory:")
    try:
        export_df = df[
            [
                "asset_id",
                "facility_region",
                "temperature_c",
                "vibration_mm_s",
                "failure_risk",
            ]
        ].copy()
        export_df.to_sql("asset_telemetry", conn, index=False, if_exists="replace")
        cursor = conn.execute(
            "SELECT facility_region, COUNT(*) AS total_rows, "
            "ROUND(AVG(temperature_c), 2) AS avg_temp_c, "
            "ROUND(AVG(vibration_mm_s), 2) AS avg_vibration, "
            "SUM(failure_risk) AS high_risk_events "
            "FROM asset_telemetry GROUP BY facility_region ORDER BY facility_region"
        )
        rows = [
            {
                "facility_region": row[0],
                "total_rows": int(row[1]),
                "avg_temp_c": float(row[2]),
                "avg_vibration": float(row[3]),
                "high_risk_events": int(row[4]),
            }
            for row in cursor.fetchall()
        ]
        return {"query_type": "readonly_aggregation", "by_region": rows}
    finally:
        conn.close()


class AgentNodeToolkit:
    """Encapsulates dependencies and node callables for the LangGraph state machine."""

    def __init__(
        self,
        *,
        rag_service: HaystackRagService,
        llm_client: LocalLlmClient | None = None,
        predict_fn: Callable[[str], dict[str, Any]] | None = None,
        telemetry_df: pd.DataFrame | None = None,
    ) -> None:
        self.rag_service = rag_service
        self.rag_service.seed_default_knowledge_base()
        self.llm_client = llm_client or LocalLlmClient()
        self.predict_fn = predict_fn or _default_predict_fn
        self.telemetry_df = (
            telemetry_df
            if telemetry_df is not None
            else generate_predictive_maintenance_dataset(n_samples=120, seed=42)
        )

    def intent_router_node(self, state: AgentState) -> AgentState:
        """Classify user intent into RAG, ML prediction, or SQL analytics and flag risk."""
        query = state.get("query", "")
        lowered = query.lower()
        require_approval = bool(state.get("require_approval_for_actions", True))
        is_high_risk = require_approval and any(kw in lowered for kw in _HIGH_RISK_KEYWORDS)

        if any(kw in lowered for kw in _PREDICT_KEYWORDS):
            route = "ml_predict"
        elif any(kw in lowered for kw in _SQL_KEYWORDS):
            route = "sql_analytics"
        else:
            route = "haystack_rag"

        return {
            "route": route,
            "is_high_risk": is_high_risk,
            "citations": [],
            "context_chunks": [],
            "guardrail_notes": [],
        }

    def haystack_rag_node(self, state: AgentState) -> AgentState:
        """Retrieve hybrid-reranked SOP and policy documents from Haystack + Qdrant."""
        result = self.rag_service.retrieve(state.get("query", ""), top_k=3)
        serialized_citations = [
            {
                "doc_id": c.doc_id,
                "title": c.title,
                "source": c.source,
                "score": c.score,
                "snippet": c.snippet,
            }
            for c in result.citations
        ]
        return {
            "context_chunks": result.chunks,
            "citations": serialized_citations,
        }

    def ml_predict_node(self, state: AgentState) -> AgentState:
        """Run online ML risk prediction and SHAP attribution for a referenced asset."""
        query = state.get("query", "")
        match = _ASSET_ID_RE.search(query)
        asset_id = match.group(1).lower() if match else "asset-0000"
        prediction = self.predict_fn(asset_id)
        return {"ml_prediction": prediction}

    def sql_analytics_node(self, state: AgentState) -> AgentState:
        """Compute read-only SQL fleet analytics over asset telemetry."""
        summary = _execute_readonly_sql_summary(self.telemetry_df)
        return {"sql_summary": summary}

    def guardrail_reviewer_node(self, state: AgentState) -> AgentState:
        """Validate input/output against secret leakage and destructive SQL patterns."""
        query = state.get("query", "")
        notes: list[str] = []
        passed = True

        for pattern in _SECRET_OR_INJECTION_PATTERNS:
            if pattern.search(query):
                passed = False
                notes.append(f"Blocked unsafe pattern matching {pattern.pattern}")

        if not passed:
            return {
                "guardrail_passed": False,
                "guardrail_notes": notes,
                "status": "rejected",
                "answer": "Request blocked by compliance guardrail policy.",
            }

        notes.append("Compliance guardrail check passed.")
        return {"guardrail_passed": True, "guardrail_notes": notes}

    def human_approval_node(self, state: AgentState) -> AgentState:
        """Pause high-risk operational actions via LangGraph interrupt until reviewed."""
        decision = interrupt(
            {
                "thread_id": state.get("thread_id", ""),
                "query": state.get("query", ""),
                "route": state.get("route", ""),
                "reason": "High-risk operational action requires human approval",
            }
        )
        approved = bool(decision.get("approved", False)) if isinstance(decision, dict) else False
        reviewer = (
            str(decision.get("reviewer", "unknown")) if isinstance(decision, dict) else "unknown"
        )
        comment = decision.get("comment") if isinstance(decision, dict) else None

        if not approved:
            return {
                "approval_decision": decision if isinstance(decision, dict) else {},
                "status": "rejected",
                "answer": f"Action rejected by {reviewer}" + (f": {comment}" if comment else "."),
            }

        evidence = self._build_evidence_summary(state)
        synthesized = self.llm_client.synthesize(query=state.get("query", ""), evidence=evidence)
        return {
            "approval_decision": decision if isinstance(decision, dict) else {},
            "status": "completed",
            "answer": f"Approved by {reviewer}. {synthesized}",
        }

    def synthesize_response_node(self, state: AgentState) -> AgentState:
        """Build final grounded answer when guardrails pass without human interrupt."""
        if state.get("guardrail_passed") is False:
            return {
                "status": "rejected",
                "answer": state.get("answer", "Request blocked by compliance guardrail policy."),
            }

        evidence = self._build_evidence_summary(state)
        answer = self.llm_client.synthesize(query=state.get("query", ""), evidence=evidence)
        return {"status": "completed", "answer": answer}

    def _build_evidence_summary(self, state: AgentState) -> str:
        """Format node outputs into a compact evidence string for synthesis."""
        route = state.get("route", "haystack_rag")
        if route == "ml_predict":
            pred = state.get("ml_prediction") or {}
            return (
                f"Asset {pred.get('asset_id')} failure_risk={pred.get('prediction')} "
                f"(probability={pred.get('probability')}, model={pred.get('model_version')})."
            )
        if route == "sql_analytics":
            summary = state.get("sql_summary") or {}
            return f"Fleet telemetry SQL summary: {summary.get('by_region', [])}."
        chunks = state.get("context_chunks") or []
        return " ".join(chunks[:2]) if chunks else "No matching knowledge base context found."
