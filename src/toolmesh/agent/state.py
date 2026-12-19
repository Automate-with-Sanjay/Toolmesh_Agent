"""Typed LangGraph state definition for ToolMesh."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    """Stateful execution context persisted across turns via SqliteSaver."""

    messages: Annotated[list[BaseMessage], add_messages]
    session_id: str
    request_id: str
    user_query: str
    catalog_mode: str
    predicted_domains: list[dict[str, Any]]
    active_tool_ids: list[str]
    retrieval_debug: dict[str, Any]
    tools_executed: list[str]
    retry_count: int
    step_count: int
    llm_calls: int
    hitl_approved: bool | None
    started_at_perf: float
    final_status: str
    error_message: str | None
