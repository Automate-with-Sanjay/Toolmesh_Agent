# FinTech Governance, Security & Responsible AI Guardrails

## Financial Mutation Guardrails (HITL)
Every tool in ToolMesh is tagged with one of three risk tiers:
- `READ`: Non-mutating queries (`get_sales_summary`, `list_disputes`, `lookup_customer`). Executed autonomously.
- `WRITE_SAFE`: Reversible or draft mutations (`create_draft_invoice`, `provide_dispute_evidence`, `create_webhook`). Executed with audit logging.
- `WRITE_FINANCIAL`: Irreversible monetary or external customer billing actions (`send_invoice`, `create_batch_payout`, `refund_captured_payment`, `capture_order`, `accept_dispute_claim`). Requires explicit Human-in-the-Loop confirmation when `hitl_strict=True`.

## PII Redaction & Audit Trail
Sensitive tokens (card numbers, bearer secrets, SSNs) are masked before entering LLM trace logs. Every request receives a unique `request_id` persisted to SQLite telemetry so operators can query `"What's the status of my last request?"` via `system_search`.
