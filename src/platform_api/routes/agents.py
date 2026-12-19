"""Stateful LangGraph multi-agent query and human-in-the-loop resume endpoints."""

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse

from platform_api.schemas import (
    AgentQueryRequest,
    AgentQueryResponse,
    AgentResumeRequest,
    AgentResumeResponse,
)
from platform_api.services import PlatformServices

router = APIRouter(prefix="/api/v1/agent", tags=["agents"])


@router.post(
    "/query",
    response_model=AgentQueryResponse,
    summary="Execute stateful LangGraph multi-agent query",
)
async def agent_query_endpoint(
    payload: AgentQueryRequest, request: Request
) -> AgentQueryResponse | JSONResponse:
    """Run stateful agent workflow, returning 202 when paused for human approval."""
    services: PlatformServices = request.app.state.services
    result = services.run_agent_query(
        query=payload.query,
        thread_id=payload.thread_id,
        require_approval_for_actions=payload.require_approval_for_actions,
    )
    response_model = AgentQueryResponse(
        status=str(result["status"]),
        thread_id=str(result["thread_id"]),
        answer=str(result["answer"]),
        citations=list(result["citations"]),
        route=str(result["route"]),
    )
    if response_model.status == "awaiting_approval":
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content=response_model.model_dump(),
        )
    return response_model


@router.post(
    "/resume/{thread_id}",
    response_model=AgentResumeResponse,
    summary="Resume interrupted human-in-the-loop agent thread",
)
async def agent_resume_endpoint(
    thread_id: str,
    payload: AgentResumeRequest,
    request: Request,
) -> AgentResumeResponse:
    """Resume an awaiting_approval LangGraph checkpoint with reviewer decision."""
    services: PlatformServices = request.app.state.services
    result = services.resume_agent_thread(
        thread_id=thread_id,
        approved=payload.approved,
        reviewer=payload.reviewer,
        comment=payload.comment,
    )
    return AgentResumeResponse(
        status=str(result["status"]),
        thread_id=str(result["thread_id"]),
        result=dict(result["result"]),
    )
