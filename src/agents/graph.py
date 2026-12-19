"""Stateful LangGraph multi-agent orchestrator with persistent checkpointing."""

from collections.abc import Callable
from typing import Any
from uuid import uuid4

import pandas as pd
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from agents.checkpointer import CheckpointerHandle, create_checkpointer
from agents.haystack_rag import HaystackRagService
from agents.nodes import AgentNodeToolkit, AgentState, LocalLlmClient
from platform_api.config import VllmConfig
from platform_api.errors import ResourceNotFoundError


def _route_after_intent(state: AgentState) -> str:
    """Select execution node based on classified intent route."""
    route = state.get("route", "haystack_rag")
    if route in {"haystack_rag", "ml_predict", "sql_analytics"}:
        return route
    return "haystack_rag"


def _route_after_guardrail(state: AgentState) -> str:
    """Branch to human approval interrupt for high-risk actions, else synthesize."""
    if state.get("guardrail_passed") is False:
        return "synthesize_response"
    if state.get("is_high_risk"):
        return "human_approval"
    return "synthesize_response"


class AgentOrchestrator:
    """Compiles and executes the stateful LangGraph workflow with checkpoint persistence."""

    def __init__(
        self,
        *,
        rag_service: HaystackRagService | None = None,
        checkpointer_dsn: str = ":memory:",
        llm_config: VllmConfig | None = None,
        predict_fn: Callable[[str], dict[str, Any]] | None = None,
        telemetry_df: pd.DataFrame | None = None,
    ) -> None:
        self.rag_service = rag_service or HaystackRagService(in_memory=True)
        self.checkpointer_handle: CheckpointerHandle = create_checkpointer(checkpointer_dsn)
        self.toolkit = AgentNodeToolkit(
            rag_service=self.rag_service,
            llm_client=LocalLlmClient(llm_config),
            predict_fn=predict_fn,
            telemetry_df=telemetry_df,
        )

        builder = StateGraph(AgentState)
        builder.add_node("intent_router", self.toolkit.intent_router_node)
        builder.add_node("haystack_rag_node", self.toolkit.haystack_rag_node)
        builder.add_node("ml_predict_node", self.toolkit.ml_predict_node)
        builder.add_node("sql_analytics_node", self.toolkit.sql_analytics_node)
        builder.add_node("guardrail_reviewer", self.toolkit.guardrail_reviewer_node)
        builder.add_node("human_approval", self.toolkit.human_approval_node)
        builder.add_node("synthesize_response", self.toolkit.synthesize_response_node)

        builder.add_edge(START, "intent_router")
        builder.add_conditional_edges(
            "intent_router",
            _route_after_intent,
            {
                "haystack_rag": "haystack_rag_node",
                "ml_predict": "ml_predict_node",
                "sql_analytics": "sql_analytics_node",
            },
        )
        builder.add_edge("haystack_rag_node", "guardrail_reviewer")
        builder.add_edge("ml_predict_node", "guardrail_reviewer")
        builder.add_edge("sql_analytics_node", "guardrail_reviewer")
        builder.add_conditional_edges(
            "guardrail_reviewer",
            _route_after_guardrail,
            {
                "human_approval": "human_approval",
                "synthesize_response": "synthesize_response",
            },
        )
        builder.add_edge("human_approval", END)
        builder.add_edge("synthesize_response", END)

        self.graph = builder.compile(checkpointer=self.checkpointer_handle.saver)

    def close(self) -> None:
        """Release underlying checkpointer database connections."""
        self.checkpointer_handle.close()

    def run_query(
        self,
        *,
        query: str,
        thread_id: str | None = None,
        require_approval_for_actions: bool = True,
    ) -> dict[str, Any]:
        """Execute or continue a stateful multi-agent query for a thread."""
        resolved_thread_id = thread_id or f"thread-{uuid4().hex[:10]}"
        config: RunnableConfig = {"configurable": {"thread_id": resolved_thread_id}}
        initial_state: AgentState = {
            "query": query,
            "thread_id": resolved_thread_id,
            "require_approval_for_actions": require_approval_for_actions,
        }

        result: dict[str, Any] = self.graph.invoke(
            initial_state,
            config=config,
        )

        snapshot = self.graph.get_state(config)
        has_interrupt = any(bool(task.interrupts) for task in snapshot.tasks)
        if has_interrupt:
            return {
                "status": "awaiting_approval",
                "thread_id": resolved_thread_id,
                "answer": "High-risk action paused awaiting human approval.",
                "citations": list(result.get("citations", [])),
                "route": str(result.get("route", "haystack_rag")),
                "ml_prediction": result.get("ml_prediction"),
                "sql_summary": result.get("sql_summary"),
            }

        return {
            "status": str(result.get("status", "completed")),
            "thread_id": resolved_thread_id,
            "answer": str(result.get("answer", "")),
            "citations": list(result.get("citations", [])),
            "route": str(result.get("route", "haystack_rag")),
            "ml_prediction": result.get("ml_prediction"),
            "sql_summary": result.get("sql_summary"),
        }

    def resume_thread(
        self,
        thread_id: str,
        *,
        approved: bool,
        reviewer: str,
        comment: str | None = None,
    ) -> dict[str, Any]:
        """Resume an interrupted human-in-the-loop thread from its persisted checkpoint."""
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
        snapshot = self.graph.get_state(config)
        if not snapshot.values:
            raise ResourceNotFoundError(f"Agent thread '{thread_id}' not found")

        resume_cmd: Command[Any] = Command(
            resume={
                "approved": approved,
                "reviewer": reviewer,
                "comment": comment,
            }
        )
        result: dict[str, Any] = self.graph.invoke(resume_cmd, config=config)

        return {
            "status": str(result.get("status", "completed" if approved else "rejected")),
            "thread_id": thread_id,
            "result": {
                "approved": approved,
                "reviewer": reviewer,
                "comment": comment,
                "answer": str(result.get("answer", "")),
                "route": str(result.get("route", "")),
            },
        }
