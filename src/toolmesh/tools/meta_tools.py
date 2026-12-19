"""Pinned meta-tools and dynamic JIT StructuredTool hydration."""

from __future__ import annotations

import json
from typing import Any, Callable, Literal

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from toolmesh.registry.models import ToolSpec
from toolmesh.retrieval.hybrid_retriever import HybridToolRetriever
from .rag_pipeline import KnowledgeBaseRAG
from .system_search import SystemSearchEngine


class RagSearchInput(BaseModel):
    query: str = Field(..., description="Natural language question about product docs, policies, API guides, or errors.")
    top_k: int = Field(default=4, ge=1, le=8, description="Number of knowledge base chunks to retrieve.")


class SystemSearchInput(BaseModel):
    mode: Literal["capabilities", "request_status", "audit_logs", "system_health"] = Field(
        default="capabilities",
        description="Use 'capabilities' to find available tools, 'request_status' to check last/specific request status, 'audit_logs' for tool logs, or 'system_health' for diagnostics.",
    )
    query: str = Field(default="", description="Search keywords (e.g. 'invoice', 'dispute', or 'last').")
    request_id: str | None = Field(default=None, description="Optional specific request_id to inspect.")
    limit: int = Field(default=10, ge=1, le=30, description="Max entries to return.")


class DiscoverToolsInput(BaseModel):
    query: str = Field(..., description="Describe the capability needed for the next step.")
    domain_hint: str | None = Field(default=None, description="Optional domain filter (e.g. 'paypal.disputes').")
    top_k: int = Field(default=4, ge=1, le=8, description="Number of extra tools to hydrate.")


def build_pinned_meta_tools(
    rag_engine: KnowledgeBaseRAG,
    system_engine: SystemSearchEngine,
    retriever: HybridToolRetriever,
    on_discover: Callable[[list[ToolSpec]], None] | None = None,
) -> list[StructuredTool]:
    """Create the 3 always-available meta-tools bound to every planner turn."""

    def _run_rag(query: str, top_k: int = 4) -> str:
        return json.dumps(rag_engine.search(query=query, top_k=top_k))

    def _run_system_search(
        mode: Literal["capabilities", "request_status", "audit_logs", "system_health"] = "capabilities",
        query: str = "",
        request_id: str | None = None,
        limit: int = 10,
    ) -> str:
        return json.dumps(
            system_engine.search(mode=mode, query=query, request_id=request_id, limit=limit)
        )

    def _run_discover(query: str, domain_hint: str | None = None, top_k: int = 4) -> str:
        res = retriever.retrieve(query=query, top_k=top_k, domain_override=domain_hint)
        if on_discover:
            on_discover(res.hydrated_tools)
        return json.dumps(
            {
                "newly_hydrated_tools": [
                    {"tool_id": t.tool_id, "domain": t.domain, "description": t.description}
                    for t in res.hydrated_tools
                ],
                "predicted_domains": [p.domain for p in res.predicted_domains],
            }
        )

    return [
        StructuredTool.from_function(
            func=_run_rag,
            name="rag_pipeline_search",
            description="Search the product & FinTech knowledge base (PayPal invoicing guides, dispute SLAs, error codes, compliance policies) with citations.",
            args_schema=RagSearchInput,
        ),
        StructuredTool.from_function(
            func=_run_system_search,
            name="system_search",
            description="Query ToolMesh itself: discover available tools for a topic ('capabilities'), check status of the last/specific request ('request_status'), inspect audit logs ('audit_logs'), or view system health.",
            args_schema=SystemSearchInput,
        ),
        StructuredTool.from_function(
            func=_run_discover,
            name="discover_tools",
            description="Dynamically retrieve and hydrate additional API tool schemas mid-task when the current active tools lack a needed capability.",
            args_schema=DiscoverToolsInput,
        ),
    ]


def hydrate_tool_specs(
    specs: list[ToolSpec],
    runner: Callable[[ToolSpec, dict[str, Any]], str],
) -> list[StructuredTool]:
    """JIT-compile only the Top-K retrieved ToolSpecs into LangChain StructuredTools."""
    tools: list[StructuredTool] = []
    for spec in specs:
        args_schema = spec.build_args_model()

        def _make_fn(bound_spec: ToolSpec) -> Callable[..., str]:
            def _fn(**kwargs: Any) -> str:
                return runner(bound_spec, kwargs)

            return _fn

        tools.append(
            StructuredTool.from_function(
                func=_make_fn(spec),
                name=spec.tool_id,
                description=f"[{spec.domain} | {spec.risk_tier}] {spec.description}",
                args_schema=args_schema,
            )
        )
    return tools
