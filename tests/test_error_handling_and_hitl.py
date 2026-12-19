"""Tests for error handling, Pydantic validation, backoff, blackboard, and HITL."""

from pathlib import Path

from toolmesh.agent.graph import ToolMeshAgent
from toolmesh.config import POSTMAN_COLLECTION_PATH, Settings
from toolmesh.observability.tracer import LocalTelemetryStore
from toolmesh.registry.store import ToolRegistry
from toolmesh.sandbox.db import SandboxDB
from toolmesh.sandbox.handlers import SandboxExecutor
from toolmesh.tools.executor import ArtifactStore, ResilientToolExecutor


def test_executor_validation_retry_idempotency_and_blackboard(tmp_path: Path) -> None:
    reg = ToolRegistry.from_postman(POSTMAN_COLLECTION_PATH, service="paypal")
    db = SandboxDB(tmp_path / "sb.db")
    tel = LocalTelemetryStore(tmp_path / "tel.db", tmp_path / "traces.jsonl")
    artifacts = ArtifactStore()
    exe = ResilientToolExecutor(SandboxExecutor(db), tel, artifacts=artifacts)

    # 1. Pydantic validation error catches missing required fields
    ok, res = exe.execute_spec(
        reg.get("create_draft_invoice"),  # type: ignore[arg-type]
        {"amount": "not_a_number"},
        request_id="req1",
        session_id="s1",
    )
    assert not ok
    assert res["error"] == "SCHEMA_VALIDATION_ERROR"

    # 2. Transient 429 fault triggers exponential backoff and succeeds on retry
    exe.inject_transient_faults("get_sales_summary", count=2)
    ok2, res2 = exe.execute_spec(
        reg.get("get_sales_summary"),  # type: ignore[arg-type]
        {"period": "last_month"},
        request_id="req2",
        session_id="s1",
        max_transient_retries=2,
    )
    assert ok2
    assert res2["gross_sales_usd"] == 14850.0

    # 3. Idempotency replay on financial write
    ok3, res3 = exe.execute_spec(
        reg.get("send_invoice"),  # type: ignore[arg-type]
        {"invoice_id": "INV-1004"},
        request_id="req3",
        session_id="s1",
        idempotency_key="idem-fixed-1",
    )
    assert ok3
    ok4, res4 = exe.execute_spec(
        reg.get("send_invoice"),  # type: ignore[arg-type]
        {"invoice_id": "INV-1004"},
        request_id="req3",
        session_id="s1",
        idempotency_key="idem-fixed-1",
    )
    assert ok4
    assert res4.get("idempotent_replay") is True

    # 4. Blackboard artifact offloading for large transaction lists
    ok5, res5 = exe.execute_spec(
        reg.get("list_transactions"),  # type: ignore[arg-type]
        {},
        request_id="req4",
        session_id="s1",
    )
    assert ok5
    assert res5.get("offloaded_to_blackboard") is True
    assert res5["transactions_total_count"] == 14
    assert len(res5["transactions_sample_first_3"]) == 3


def test_hitl_interrupt_and_ambiguity_guard(tmp_path: Path) -> None:
    settings = Settings(
        llm_provider="simulated",
        catalog_mode="paypal_55",
        hitl_strict=True,
        checkpoint_db_path=tmp_path / "ckpt.db",
        sandbox_db_path=tmp_path / "sb.db",
        telemetry_db_path=tmp_path / "tel.db",
        trace_jsonl_path=tmp_path / "traces.jsonl",
    )
    agent = ToolMeshAgent(settings=settings)
    try:
        # Missing recipient email should ask for clarification instead of hallucinating
        clarify = agent.run_turn("Send an invoice for $50", session_id="hitl-s1")
        assert clarify.status == "COMPLETED"
        assert "email" in clarify.response.lower()

        # Full invoice command pauses at HITL before send_invoice
        paused = agent.run_turn("Send an invoice for $50 to alice@example.com", session_id="hitl-s2")
        assert paused.status == "AWAITING_APPROVAL"
        assert paused.pending_hitl is not None
        assert paused.pending_hitl["calls"][0]["tool_id"] == "send_invoice"

        # Approve and resume execution
        resumed = agent.resume_hitl(session_id="hitl-s2", approved=True)
        assert resumed.status == "COMPLETED"
        assert "send_invoice" in resumed.tools_executed
        assert "alice@example.com" in resumed.response
    finally:
        agent.close()
