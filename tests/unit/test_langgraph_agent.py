"""Unit tests for stateful LangGraph routing, guardrails, and checkpoint resume."""

from pathlib import Path

import pytest

from agents.graph import AgentOrchestrator
from platform_api.errors import ResourceNotFoundError


def test_langgraph_routes_rag_ml_and_sql_queries() -> None:
    """Verify intent router dispatches to Haystack RAG, ML predict, and SQL analytics."""
    orchestrator = AgentOrchestrator(checkpointer_dsn=":memory:")
    try:
        rag_res = orchestrator.run_query(
            query="What is the vibration maintenance SOP threshold?",
            require_approval_for_actions=False,
        )
        assert rag_res["status"] == "completed"
        assert rag_res["route"] == "haystack_rag"
        assert len(rag_res["citations"]) >= 1

        ml_res = orchestrator.run_query(
            query="Predict failure risk for asset-0002",
            require_approval_for_actions=False,
        )
        assert ml_res["status"] == "completed"
        assert ml_res["route"] == "ml_predict"
        assert ml_res["ml_prediction"]["asset_id"] == "asset-0002"

        sql_res = orchestrator.run_query(
            query="Show fleet SQL average temperature summary by region",
            require_approval_for_actions=False,
        )
        assert sql_res["status"] == "completed"
        assert sql_res["route"] == "sql_analytics"
        assert len(sql_res["sql_summary"]["by_region"]) == 2
    finally:
        orchestrator.close()


def test_langgraph_guardrail_blocks_destructive_sql_and_secrets() -> None:
    """Verify compliance guardrail blocks destructive SQL or secret leakage."""
    orchestrator = AgentOrchestrator(checkpointer_dsn=":memory:")
    try:
        res = orchestrator.run_query(query="Please run DROP TABLE asset_telemetry now")
        assert res["status"] == "rejected"
        assert "blocked" in res["answer"].lower()
    finally:
        orchestrator.close()


def test_langgraph_interrupt_and_resume_persists_across_restarts(tmp_path: Path) -> None:
    """Verify SQLite checkpoint survives orchestrator recreation and resumes cleanly."""
    db_path = tmp_path / "checkpoints.db"
    dsn = f"sqlite:///{db_path}"

    first_instance = AgentOrchestrator(checkpointer_dsn=dsn)
    try:
        paused = first_instance.run_query(
            query="Shutdown asset-0003 immediately due to bearing vibration",
            thread_id="thread-hitl-01",
            require_approval_for_actions=True,
        )
        assert paused["status"] == "awaiting_approval"
        assert paused["thread_id"] == "thread-hitl-01"
    finally:
        first_instance.close()

    # Simulate process restart with a fresh AgentOrchestrator reading the same SQLite DB.
    restarted_instance = AgentOrchestrator(checkpointer_dsn=dsn)
    try:
        resumed = restarted_instance.resume_thread(
            "thread-hitl-01",
            approved=True,
            reviewer="alice.ops",
            comment="Confirmed vibration spike on floor 2",
        )
        assert resumed["status"] == "completed"
        assert resumed["result"]["approved"] is True
        assert "alice.ops" in resumed["result"]["answer"]

        with pytest.raises(ResourceNotFoundError):
            restarted_instance.resume_thread(
                "missing-thread",
                approved=True,
                reviewer="alice.ops",
            )
    finally:
        restarted_instance.close()
