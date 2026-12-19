"""LangGraph node implementations for ToolMesh."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.types import interrupt

from toolmesh.config import Settings
from toolmesh.observability.tracer import LocalTelemetryStore
from toolmesh.registry.models import ToolSpec
from toolmesh.registry.store import ToolRegistry
from toolmesh.retrieval.hybrid_retriever import HybridToolRetriever
from toolmesh.tools.executor import ResilientToolExecutor
from toolmesh.tools.meta_tools import build_pinned_meta_tools, hydrate_tool_specs
from toolmesh.tools.rag_pipeline import KnowledgeBaseRAG
from toolmesh.tools.system_search import SystemSearchEngine
from .prompts import SYSTEM_PROMPT
from .state import AgentState


def _extract_last_human(messages: list[Any]) -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return extract_text_content(m.content)
    return ""


def extract_text_content(content: Any) -> str:
    """Normalize LangChain/Gemini message content (str or list of content blocks) to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                if block:
                    parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") == "thinking":
                    continue
                text = block.get("text")
                if isinstance(text, str) and text:
                    parts.append(text)
        return "\n".join(parts)
    return str(content)


class ToolMeshNodes:
    """Encapsulates all stateful LangGraph nodes and dependencies."""

    def __init__(
        self,
        *,
        settings: Settings,
        llm: BaseChatModel,
        registry: ToolRegistry,
        retriever: HybridToolRetriever,
        rag_engine: KnowledgeBaseRAG,
        system_engine: SystemSearchEngine,
        executor: ResilientToolExecutor,
        telemetry: LocalTelemetryStore,
        hitl_strict: bool = True,
        is_simulated: bool = False,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.registry = registry
        self.retriever = retriever
        self.rag_engine = rag_engine
        self.system_engine = system_engine
        self.executor = executor
        self.telemetry = telemetry
        self.hitl_strict = hitl_strict
        self.is_simulated = is_simulated
        self.llm_request_count: int = 0
        self._discovered_buffer: list[str] = []

        self.pinned_tools = build_pinned_meta_tools(
            rag_engine=rag_engine,
            system_engine=system_engine,
            retriever=retriever,
            on_discover=self._on_discover,
        )
        self.pinned_map = {t.name: t for t in self.pinned_tools}

    def _on_discover(self, specs: list[ToolSpec]) -> None:
        for s in specs:
            if s.tool_id not in self._discovered_buffer:
                self._discovered_buffer.append(s.tool_id)

    def ingress(self, state: AgentState) -> dict[str, Any]:
        query = state.get("user_query") or _extract_last_human(state.get("messages", []))
        req_id = state.get("request_id") or f"req_{uuid.uuid4().hex[:10]}"
        return {
            "request_id": req_id,
            "user_query": query,
            "tools_executed": [],
            "retry_count": 0,
            "step_count": 0,
            "llm_calls": 0,
            "hitl_approved": None,
            "started_at_perf": time.perf_counter(),
            "final_status": "RUNNING",
            "error_message": None,
        }

    def retrieve(self, state: AgentState) -> dict[str, Any]:
        query = state.get("user_query") or _extract_last_human(state.get("messages", []))
        result = self.retriever.retrieve(
            query=query,
            top_k=self.settings.top_k_tools,
            top_m_domains=self.settings.top_m_domains,
        )
        debug = {
            "total_catalog_tools": result.total_catalog_tools,
            "latency_ms": result.latency_ms,
            "flat_prompt_tokens": result.flat_prompt_tokens,
            "hydrated_prompt_tokens": result.hydrated_prompt_tokens,
            "predicted_domains": [p.model_dump() for p in result.predicted_domains],
            "hydrated_candidates": [
                {
                    "tool_id": c.spec.tool_id,
                    "domain": c.spec.domain,
                    "risk_tier": c.spec.risk_tier,
                    "dense_score": c.dense_score,
                    "bm25_score": c.bm25_score,
                    "rrf_score": c.rrf_score,
                    "final_score": c.final_score,
                    "added_as_dependency": c.added_as_dependency,
                }
                for c in result.candidates
            ],
        }
        return {
            "predicted_domains": debug["predicted_domains"],
            "active_tool_ids": [t.tool_id for t in result.hydrated_tools],
            "retrieval_debug": debug,
        }

    def planner(self, state: AgentState) -> dict[str, Any]:
        active_specs = [
            spec
            for tid in state.get("active_tool_ids", [])
            if (spec := self.registry.get(tid)) is not None
        ]
        hydrated = hydrate_tool_specs(
            active_specs,
            runner=lambda s, a: json.dumps({"deferred": s.tool_id, "args": a}),
        )
        bound_tools = [*self.pinned_tools, *hydrated]
        bound_llm = self.llm.bind_tools(bound_tools)

        messages = [SystemMessage(content=SYSTEM_PROMPT), *state.get("messages", [])]
        llm_calls = state.get("llm_calls", 0)
        if not self.is_simulated:
            self.llm_request_count += 1
            llm_calls += 1
        ai_msg = bound_llm.invoke(messages)
        return {
            "messages": [ai_msg],
            "step_count": state.get("step_count", 0) + 1,
            "llm_calls": llm_calls,
        }

    def hitl_gate(self, state: AgentState) -> dict[str, Any]:
        last_msg = state["messages"][-1]
        if not isinstance(last_msg, AIMessage) or not last_msg.tool_calls:
            return {}

        if not self.hitl_strict or state.get("hitl_approved") is True:
            return {}

        financial_calls = []
        for tc in last_msg.tool_calls:
            spec = self.registry.get(tc["name"])
            if spec and spec.risk_tier == "WRITE_FINANCIAL":
                financial_calls.append(
                    {
                        "tool_call_id": tc.get("id"),
                        "tool_id": spec.tool_id,
                        "display_name": spec.display_name,
                        "domain": spec.domain,
                        "risk_tier": spec.risk_tier,
                        "args": tc.get("args", {}),
                    }
                )

        if not financial_calls:
            return {}

        decision = interrupt(
            {
                "type": "financial_approval_required",
                "request_id": state.get("request_id"),
                "calls": financial_calls,
            }
        )
        if isinstance(decision, dict) and decision.get("approved") is True:
            return {"hitl_approved": True}

        reason = (
            decision.get("reason", "Rejected by user at financial safety gate.")
            if isinstance(decision, dict)
            else "Rejected by user at financial safety gate."
        )
        reject_msgs = [
            ToolMessage(
                content=json.dumps({"error": "HITL_REJECTED", "message": reason}),
                tool_call_id=tc.get("id", f"rej_{idx}"),
                name=tc["name"],
            )
            for idx, tc in enumerate(last_msg.tool_calls)
        ]
        return {"messages": reject_msgs, "hitl_approved": False}

    def execute_tools(self, state: AgentState) -> dict[str, Any]:
        last_msg = state["messages"][-1]
        if not isinstance(last_msg, AIMessage) or not last_msg.tool_calls:
            return {}

        req_id = state.get("request_id", "req_unknown")
        sess_id = state.get("session_id", "default")
        executed = list(state.get("tools_executed", []))
        active_ids = list(state.get("active_tool_ids", []))
        retries = state.get("retry_count", 0)
        out_messages: list[ToolMessage] = []
        self._discovered_buffer.clear()

        for idx, tc in enumerate(last_msg.tool_calls):
            name = tc["name"]
            args = tc.get("args", {}) or {}
            tc_id = tc.get("id") or f"call_{idx}"

            if name in self.pinned_map:
                t0 = time.perf_counter()
                try:
                    raw_out = self.pinned_map[name].invoke(args)
                    status = "SUCCESS"
                    err = None
                except Exception as exc:
                    raw_out = json.dumps({"error": str(exc)})
                    status = "ERROR"
                    err = str(exc)
                self.telemetry.log_tool_call(
                    request_id=req_id,
                    session_id=sess_id,
                    tool_name=name,
                    risk_tier="READ",
                    args=args,
                    status=status,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    error_message=err,
                )
                executed.append(name)
                for tid in self._discovered_buffer:
                    if tid not in active_ids:
                        active_ids.append(tid)
                out_messages.append(ToolMessage(content=str(raw_out), tool_call_id=tc_id, name=name))
                continue

            spec = self.registry.get(name)
            if spec is None:
                # Self-healing fallback: re-retrieve candidate tools for unknown/hallucinated name
                recovery = self.retriever.retrieve(query=f"{state.get('user_query', '')} {name}", top_k=self.settings.top_k_tools)
                for cand in recovery.hydrated_tools:
                    if cand.tool_id not in active_ids:
                        active_ids.append(cand.tool_id)
                retries += 1
                out_messages.append(
                    ToolMessage(
                        content=json.dumps(
                            {
                                "error": "UNKNOWN_TOOL_NAME",
                                "message": f"Tool '{name}' does not exist. Try one of: {[t.tool_id for t in recovery.hydrated_tools]}",
                            }
                        ),
                        tool_call_id=tc_id,
                        name=name,
                    )
                )
                continue

            ok, result = self.executor.execute_spec(
                spec,
                args,
                request_id=req_id,
                session_id=sess_id,
                idempotency_key=f"{req_id}:{tc_id}",
                max_transient_retries=self.settings.max_retries,
            )
            executed.append(name)
            if not ok and isinstance(result, dict) and result.get("error") == "SCHEMA_VALIDATION_ERROR":
                retries += 1
            out_messages.append(ToolMessage(content=json.dumps(result), tool_call_id=tc_id, name=name))

        # Bound active_tool_ids to prevent unbounded drift
        max_bound = self.settings.top_k_tools + 4
        if len(active_ids) > max_bound:
            active_ids = active_ids[-max_bound:]

        return {
            "messages": out_messages,
            "tools_executed": executed,
            "active_tool_ids": active_ids,
            "retry_count": retries,
            "hitl_approved": None,
        }

    def finalize(self, state: AgentState) -> dict[str, Any]:
        started = state.get("started_at_perf") or time.perf_counter()
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        last_msg = state["messages"][-1] if state.get("messages") else None
        preview = extract_text_content(last_msg.content) if last_msg else ""
        debug = state.get("retrieval_debug", {})
        status = state.get("error_message") and "ERROR" or "COMPLETED"

        self.telemetry.log_request(
            request_id=state.get("request_id", f"req_{uuid.uuid4().hex[:8]}"),
            session_id=state.get("session_id", "default"),
            user_query=state.get("user_query", ""),
            catalog_mode=state.get("catalog_mode", self.settings.catalog_mode),
            total_tools=debug.get("total_catalog_tools", len(self.registry)),
            predicted_domains=[d["domain"] for d in state.get("predicted_domains", [])],
            hydrated_tools=state.get("active_tool_ids", []),
            tools_executed=state.get("tools_executed", []),
            status=status,
            latency_ms=latency_ms,
            prompt_tokens_est=debug.get("hydrated_prompt_tokens", 0) + 450,
            flat_tokens_est=debug.get("flat_prompt_tokens", 0),
            response_preview=preview,
            error_message=state.get("error_message"),
        )
        return {"final_status": status}
