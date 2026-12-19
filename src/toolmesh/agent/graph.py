"""Compiled LangGraph StateGraph orchestrator with SqliteSaver and HITL support."""

from __future__ import annotations

import sqlite3
import uuid
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from toolmesh.config import (
    ENTERPRISE_CATALOG_PATH,
    KNOWLEDGE_BASE_DIR,
    POSTMAN_COLLECTION_PATH,
    Settings,
    get_settings,
)
from toolmesh.llm.factory import get_embeddings, get_llm
from toolmesh.observability.tracer import LocalTelemetryStore, configure_langsmith
from toolmesh.registry.store import ToolRegistry
from toolmesh.retrieval.hybrid_retriever import HybridToolRetriever
from toolmesh.sandbox.db import SandboxDB
from toolmesh.sandbox.handlers import SandboxExecutor
from toolmesh.tools.executor import ResilientToolExecutor
from toolmesh.tools.rag_pipeline import KnowledgeBaseRAG
from toolmesh.tools.system_search import SystemSearchEngine
from .nodes import ToolMeshNodes, extract_text_content
from .state import AgentState


class TurnResult(BaseModel):
    """Structured result returned to CLI, Streamlit UI, or tests for one agent turn."""

    request_id: str
    session_id: str
    status: str
    response: str
    provider: str
    catalog_mode: str
    predicted_domains: list[dict[str, Any]] = Field(default_factory=list)
    active_tool_ids: list[str] = Field(default_factory=list)
    tools_executed: list[str] = Field(default_factory=list)
    retrieval_debug: dict[str, Any] = Field(default_factory=dict)
    pending_hitl: dict[str, Any] | None = None
    llm_calls: int = 0


class ToolMeshAgent:
    """Top-level facade wiring Registry, Retriever, Sandbox, Tools, and LangGraph."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        catalog_mode: str | None = None,
        provider_override: str | None = None,
        hitl_strict: bool | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        if catalog_mode:
            self.settings.catalog_mode = catalog_mode  # type: ignore[assignment]
        if hitl_strict is not None:
            self.settings.hitl_strict = hitl_strict

        configure_langsmith(self.settings)

        self.registry = ToolRegistry.from_mode(
            mode=self.settings.catalog_mode,
            postman_path=POSTMAN_COLLECTION_PATH,
            enterprise_path=ENTERPRISE_CATALOG_PATH,
        )
        self.embeddings = get_embeddings(self.settings)
        self.llm, self.active_provider = get_llm(self.settings, provider_override=provider_override)
        self.retriever = HybridToolRetriever(
            registry=self.registry,
            embeddings=self.embeddings,
            rrf_k=self.settings.rrf_k,
        )
        self.rag_engine = KnowledgeBaseRAG(
            kb_dir=KNOWLEDGE_BASE_DIR,
            embeddings=self.embeddings,
            rrf_k=self.settings.rrf_k,
        )
        self.sandbox_db = SandboxDB(self.settings.sandbox_db_path)
        self.sandbox = SandboxExecutor(self.sandbox_db)
        self.telemetry = LocalTelemetryStore(
            db_path=self.settings.telemetry_db_path,
            jsonl_path=self.settings.trace_jsonl_path,
        )
        self.system_engine = SystemSearchEngine(
            registry=self.registry,
            telemetry=self.telemetry,
            active_provider=self.active_provider,
            catalog_mode=self.settings.catalog_mode,
        )
        self.executor = ResilientToolExecutor(
            sandbox=self.sandbox,
            telemetry=self.telemetry,
        )

        self.nodes = ToolMeshNodes(
            settings=self.settings,
            llm=self.llm,
            registry=self.registry,
            retriever=self.retriever,
            rag_engine=self.rag_engine,
            system_engine=self.system_engine,
            executor=self.executor,
            telemetry=self.telemetry,
            hitl_strict=self.settings.hitl_strict,
            is_simulated=self.active_provider.startswith("simulated"),
        )

        self._ckpt_conn = sqlite3.connect(
            str(self.settings.checkpoint_db_path),
            check_same_thread=False,
        )
        self.checkpointer = SqliteSaver(self._ckpt_conn)
        self.graph = self._build_graph()

    def _route_after_planner(self, state: AgentState) -> str:
        last = state["messages"][-1]
        if state.get("step_count", 0) >= self.settings.max_agent_steps:
            return "finalize"
        if isinstance(last, AIMessage) and last.tool_calls:
            return "hitl_gate"
        return "finalize"

    def _route_after_hitl(self, state: AgentState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "execute_tools"
        return "planner"

    def _route_after_tools(self, state: AgentState) -> str:
        if state.get("retry_count", 0) > self.settings.max_retries + 2:
            return "finalize"
        return "planner"

    def _build_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node("ingress", self.nodes.ingress)
        builder.add_node("retrieve", self.nodes.retrieve)
        builder.add_node("planner", self.nodes.planner)
        builder.add_node("hitl_gate", self.nodes.hitl_gate)
        builder.add_node("execute_tools", self.nodes.execute_tools)
        builder.add_node("finalize", self.nodes.finalize)

        builder.add_edge(START, "ingress")
        builder.add_edge("ingress", "retrieve")
        builder.add_edge("retrieve", "planner")
        builder.add_conditional_edges(
            "planner",
            self._route_after_planner,
            {"hitl_gate": "hitl_gate", "finalize": "finalize"},
        )
        builder.add_conditional_edges(
            "hitl_gate",
            self._route_after_hitl,
            {"execute_tools": "execute_tools", "planner": "planner"},
        )
        builder.add_conditional_edges(
            "execute_tools",
            self._route_after_tools,
            {"planner": "planner", "finalize": "finalize"},
        )
        builder.add_edge("finalize", END)

        return builder.compile(checkpointer=self.checkpointer)

    def _format_output(self, raw_state: dict[str, Any], session_id: str) -> TurnResult:
        interrupts = raw_state.get("__interrupt__")
        if interrupts:
            payload = interrupts[0].value if hasattr(interrupts[0], "value") else interrupts[0]
            return TurnResult(
                request_id=raw_state.get("request_id", ""),
                session_id=session_id,
                status="AWAITING_APPROVAL",
                response="Financial safety gate paused execution for your confirmation.",
                provider=self.active_provider,
                catalog_mode=self.settings.catalog_mode,
                predicted_domains=raw_state.get("predicted_domains", []),
                active_tool_ids=raw_state.get("active_tool_ids", []),
                tools_executed=raw_state.get("tools_executed", []),
                retrieval_debug=raw_state.get("retrieval_debug", {}),
                pending_hitl=payload,
                llm_calls=raw_state.get("llm_calls", 0),
            )

        msgs = raw_state.get("messages", [])
        final_text = ""
        for m in reversed(msgs):
            if isinstance(m, AIMessage) and m.content:
                extracted = extract_text_content(m.content)
                if extracted:
                    final_text = extracted
                    break

        return TurnResult(
            request_id=raw_state.get("request_id", ""),
            session_id=session_id,
            status=raw_state.get("final_status", "COMPLETED"),
            response=final_text,
            provider=self.active_provider,
            catalog_mode=self.settings.catalog_mode,
            predicted_domains=raw_state.get("predicted_domains", []),
            active_tool_ids=raw_state.get("active_tool_ids", []),
            tools_executed=raw_state.get("tools_executed", []),
            retrieval_debug=raw_state.get("retrieval_debug", {}),
            llm_calls=raw_state.get("llm_calls", 0),
        )

    @property
    def llm_request_count(self) -> int:
        """Total live LLM requests sent by this agent instance (0 in simulated mode)."""
        return self.nodes.llm_request_count

    def run_turn(self, user_query: str, session_id: str = "default") -> TurnResult:
        """Execute a user turn on the LangGraph state machine."""
        req_id = f"req_{uuid.uuid4().hex[:10]}"
        config = {"configurable": {"thread_id": session_id}}
        initial: AgentState = {
            "messages": [HumanMessage(content=user_query)],
            "session_id": session_id,
            "request_id": req_id,
            "user_query": user_query,
            "catalog_mode": self.settings.catalog_mode,
        }
        result = self.graph.invoke(initial, config=config)
        return self._format_output(result, session_id)

    def resume_hitl(
        self,
        session_id: str,
        approved: bool,
        reason: str = "User cancelled financial action.",
    ) -> TurnResult:
        """Resume a paused HITL interrupt with user decision."""
        config = {"configurable": {"thread_id": session_id}}
        result = self.graph.invoke(
            Command(resume={"approved": approved, "reason": reason}),
            config=config,
        )
        return self._format_output(result, session_id)

    def close(self) -> None:
        self._ckpt_conn.close()
