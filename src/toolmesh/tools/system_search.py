"""System Search Tool for querying registered capabilities, audit logs, and system health."""

from __future__ import annotations

from typing import Any, Literal

from toolmesh.observability.tracer import LocalTelemetryStore
from toolmesh.registry.store import ToolRegistry


class SystemSearchEngine:
    """Introspects ToolMesh capabilities, request execution history, and system status."""

    def __init__(
        self,
        registry: ToolRegistry,
        telemetry: LocalTelemetryStore,
        active_provider: str = "simulated",
        catalog_mode: str = "paypal_55",
    ) -> None:
        self.registry = registry
        self.telemetry = telemetry
        self.active_provider = active_provider
        self.catalog_mode = catalog_mode

    def search(
        self,
        mode: Literal["capabilities", "request_status", "audit_logs", "system_health"] = "capabilities",
        query: str = "",
        request_id: str | None = None,
        session_id: str | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        if mode == "capabilities":
            matches = self.registry.search_capabilities(query=query, limit=limit)
            return {
                "mode": "capabilities",
                "query": query,
                "total_indexed": len(self.registry),
                "domains": self.registry.domains(),
                "tools": [
                    {
                        "tool_id": t.tool_id,
                        "display_name": t.display_name,
                        "domain": t.domain,
                        "risk_tier": t.risk_tier,
                        "http_method": t.http_method,
                        "endpoint": t.endpoint,
                        "description": t.description,
                        "required_params": [p.name for p in t.parameters if p.required],
                    }
                    for t in matches
                ],
            }

        if mode == "request_status":
            reqs = self.telemetry.query_requests(request_id=request_id, session_id=session_id, limit=limit)
            return {
                "mode": "request_status",
                "count": len(reqs),
                "requests": reqs,
            }

        if mode == "audit_logs":
            logs = self.telemetry.query_tool_logs(request_id=request_id, limit=limit)
            return {
                "mode": "audit_logs",
                "count": len(logs),
                "tool_execution_logs": logs,
            }

        if mode == "system_health":
            return {
                "mode": "system_health",
                "status": "HEALTHY",
                "catalog_mode": self.catalog_mode,
                "active_llm_provider": self.active_provider,
                "registry_stats": self.registry.stats(),
            }

        return {"error": f"Unsupported system_search mode: {mode}"}
