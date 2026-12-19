"""End-to-end LangGraph tests across 55 PayPal and 500 enterprise tools."""

from pathlib import Path

from toolmesh.agent.graph import ToolMeshAgent
from toolmesh.config import Settings


def _make_agent(tmp_path: Path, catalog_mode: str = "enterprise_500") -> ToolMeshAgent:
    settings = Settings(
        llm_provider="simulated",
        catalog_mode=catalog_mode,  # type: ignore[arg-type]
        hitl_strict=False,
        checkpoint_db_path=tmp_path / "ckpt.db",
        sandbox_db_path=tmp_path / "sandbox.db",
        telemetry_db_path=tmp_path / "telemetry.db",
        trace_jsonl_path=tmp_path / "traces.jsonl",
    )
    return ToolMeshAgent(settings=settings)


def test_agent_e2e_assignment_queries_at_500_scale(tmp_path: Path) -> None:
    agent = _make_agent(tmp_path, catalog_mode="enterprise_500")
    try:
        r1 = agent.run_turn("Send an invoice for $50 to alice@example.com", session_id="e2e-1")
        assert r1.status == "COMPLETED"
        assert "create_draft_invoice" in r1.tools_executed
        assert "send_invoice" in r1.tools_executed
        assert "50.00" in r1.response

        r2 = agent.run_turn("What was my total sales volume last month?", session_id="e2e-1")
        assert "get_sales_summary" in r2.tools_executed
        assert "14,850.00" in r2.response

        r3 = agent.run_turn("Is there a dispute open from user_123?", session_id="e2e-1")
        assert "list_disputes" in r3.tools_executed
        assert "PP-D-9001" in r3.response

        r4 = agent.run_turn("What tools are available for managing invoices?", session_id="e2e-1")
        assert "system_search" in r4.tools_executed
        assert "create_draft_invoice" in r4.response

        r5 = agent.run_turn("What is the PayPal dispute SLA and seller protection policy?", session_id="e2e-1")
        assert "rag_pipeline_search" in r5.tools_executed
        assert "10 calendar days" in r5.response

        r6 = agent.run_turn("What's the status of my last request?", session_id="e2e-1")
        assert "system_search" in r6.tools_executed
        assert "COMPLETED" in r6.response
    finally:
        agent.close()
