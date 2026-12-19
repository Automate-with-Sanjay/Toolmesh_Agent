"""Tests for stateful SQLite PayPal sandbox execution."""

from pathlib import Path

from toolmesh.config import POSTMAN_COLLECTION_PATH
from toolmesh.registry.store import ToolRegistry
from toolmesh.sandbox.db import SandboxDB
from toolmesh.sandbox.handlers import SandboxExecutor


def test_sandbox_invoice_sales_and_disputes(tmp_path: Path) -> None:
    reg = ToolRegistry.from_postman(POSTMAN_COLLECTION_PATH, service="paypal")
    db = SandboxDB(tmp_path / "sandbox.db")
    exe = SandboxExecutor(db)

    draft = exe.execute(
        reg.get("create_draft_invoice"),  # type: ignore[arg-type]
        {"recipient_email": "alice@example.com", "amount": 50.0, "currency": "USD"},
    )
    assert draft["status"] == "DRAFT"
    sent = exe.execute(reg.get("send_invoice"), {"invoice_id": draft["invoice_id"]})  # type: ignore[arg-type]
    assert sent["status"] == "SENT"

    sales = exe.execute(reg.get("get_sales_summary"), {"period": "last_month"})  # type: ignore[arg-type]
    assert sales["transaction_count"] == 12
    assert sales["gross_sales_usd"] == 14850.0

    disputes = exe.execute(reg.get("list_disputes"), {"customer_id": "user_123", "dispute_state": "OPEN"})  # type: ignore[arg-type]
    assert disputes["count"] == 1
    assert disputes["disputes"][0]["dispute_id"] == "PP-D-9001"
