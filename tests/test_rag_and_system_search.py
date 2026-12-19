"""Tests for the mandatory RAG Pipeline Tool and System Search Tool."""

from pathlib import Path

from toolmesh.config import ENTERPRISE_CATALOG_PATH, KNOWLEDGE_BASE_DIR, POSTMAN_COLLECTION_PATH
from toolmesh.llm.factory import LocalHashEmbeddings
from toolmesh.observability.tracer import LocalTelemetryStore
from toolmesh.registry.store import ToolRegistry
from toolmesh.tools.rag_pipeline import KnowledgeBaseRAG
from toolmesh.tools.system_search import SystemSearchEngine


def test_rag_pipeline_returns_grounded_citations() -> None:
    rag = KnowledgeBaseRAG(KNOWLEDGE_BASE_DIR, LocalHashEmbeddings())
    out = rag.search("What is the PayPal dispute SLA and seller protection evidence?", top_k=3)
    assert len(out["results"]) == 3
    titles = " ".join(r["doc_title"] for r in out["results"])
    assert "Dispute" in titles


def test_system_search_capabilities_and_request_logs(tmp_path: Path) -> None:
    reg = ToolRegistry.from_mode("enterprise_500", POSTMAN_COLLECTION_PATH, ENTERPRISE_CATALOG_PATH)
    telemetry = LocalTelemetryStore(tmp_path / "tel.db", tmp_path / "traces.jsonl")
    telemetry.log_request(
        request_id="req_test123",
        session_id="sess_1",
        user_query="What was my total sales volume last month?",
        catalog_mode="enterprise_500",
        total_tools=500,
        predicted_domains=["paypal.reporting"],
        hydrated_tools=["get_sales_summary"],
        tools_executed=["get_sales_summary"],
        status="COMPLETED",
        latency_ms=14.5,
        prompt_tokens_est=1200,
        flat_tokens_est=62000,
        response_preview="Gross sales $14,850.00",
    )

    sys_engine = SystemSearchEngine(reg, telemetry, active_provider="simulated", catalog_mode="enterprise_500")
    cap_res = sys_engine.search(mode="capabilities", query="invoice", limit=8)
    assert cap_res["total_indexed"] == 500
    assert any("invoice" in t["tool_id"] for t in cap_res["tools"])

    req_res = sys_engine.search(mode="request_status", query="last", limit=5)
    assert req_res["count"] == 1
    assert req_res["requests"][0]["request_id"] == "req_test123"

    health = sys_engine.search(mode="system_health")
    assert health["status"] == "HEALTHY"
    assert health["registry_stats"]["total_tools"] == 500
