"""Builds the authentic 55-endpoint PayPal Postman v2.1 collection and 500-tool catalog."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from toolmesh.config import ENTERPRISE_CATALOG_PATH, POSTMAN_COLLECTION_PATH
from toolmesh.registry.scale_generator import generate_enterprise_catalog


def _ep(
    name: str,
    tool_id: str,
    method: str,
    path_parts: list[str],
    description: str,
    params: list[dict[str, Any]],
    risk_tier: str = "READ",
    dependencies: list[str] | None = None,
    tags: list[str] | None = None,
    examples: list[str] | None = None,
) -> dict[str, Any]:
    """Construct a valid Postman v2.1 item with optional x_toolmesh metadata."""
    query_items = []
    var_items = []
    body_obj: dict[str, Any] = {}

    for p in params:
        pname = p["name"]
        ex = p.get("example", f"sample_{pname}")
        if f":{pname}" in path_parts or f"{{{pname}}}" in "/".join(path_parts):
            var_items.append({"key": pname, "value": str(ex), "description": p.get("description", "")})
        elif method == "GET":
            query_items.append({"key": pname, "value": str(ex), "description": p.get("description", "")})
        else:
            body_obj[pname] = ex

    url_obj: dict[str, Any] = {
        "raw": "{{base_url}}/" + "/".join(path_parts),
        "host": ["{{base_url}}"],
        "path": path_parts,
    }
    if query_items:
        url_obj["query"] = query_items
    if var_items:
        url_obj["variable"] = var_items

    request_obj: dict[str, Any] = {
        "method": method,
        "header": [{"key": "Content-Type", "value": "application/json"}],
        "url": url_obj,
        "description": description,
    }
    if body_obj and method != "GET":
        request_obj["body"] = {"mode": "raw", "raw": json.dumps(body_obj, indent=2)}

    return {
        "name": name,
        "request": request_obj,
        "x_toolmesh": {
            "tool_id": tool_id,
            "description": description,
            "parameters": params,
            "risk_tier": risk_tier,
            "dependencies": dependencies or [],
            "tags": tags or [],
            "examples": examples or [],
        },
    }


def build_paypal_postman_collection() -> dict[str, Any]:
    """Return a 55-endpoint Postman Collection v2.1 covering 8 PayPal domains."""
    folders = [
        {
            "name": "Invoicing",
            "item": [
                _ep(
                    "Create Draft Invoice",
                    "create_draft_invoice",
                    "POST",
                    ["v2", "invoicing", "invoices"],
                    "Create a draft PayPal invoice for a recipient email with amount, currency, and memo before sending.",
                    [
                        {"name": "recipient_email", "type": "string", "required": True, "description": "Customer email address to bill", "example": "alice@example.com"},
                        {"name": "amount", "type": "number", "required": True, "description": "Invoice total amount", "example": 50.0},
                        {"name": "currency", "type": "string", "required": False, "default": "USD", "description": "3-letter ISO currency code", "example": "USD"},
                        {"name": "item_name", "type": "string", "required": False, "default": "Consulting Services", "description": "Line item title", "example": "Consulting Services"},
                        {"name": "note", "type": "string", "required": False, "description": "Optional note to recipient", "example": "Thank you for your business"},
                    ],
                    risk_tier="WRITE_SAFE",
                    tags=["invoice", "draft", "billing"],
                    examples=["Create an invoice for $50 to alice@example.com", "Draft a bill for a client"],
                ),
                _ep(
                    "Send Invoice",
                    "send_invoice",
                    "POST",
                    ["v2", "invoicing", "invoices", ":invoice_id", "send"],
                    "Send an existing draft PayPal invoice by invoice_id to notify the recipient for payment.",
                    [
                        {"name": "invoice_id", "type": "string", "required": True, "description": "Draft invoice ID (e.g. INV-1006)", "example": "INV-1006"},
                        {"name": "send_to_recipient", "type": "boolean", "required": False, "default": True, "description": "Email payment link to recipient", "example": True},
                        {"name": "subject", "type": "string", "required": False, "description": "Custom email subject", "example": "Invoice from Merchant"},
                    ],
                    risk_tier="WRITE_FINANCIAL",
                    dependencies=["create_draft_invoice"],
                    tags=["invoice", "send", "billing", "email"],
                    examples=["Send an invoice for $50 to alice@example.com", "Dispatch draft invoice INV-1006"],
                ),
                _ep(
                    "Send Invoice Reminder",
                    "send_invoice_reminder",
                    "POST",
                    ["v2", "invoicing", "invoices", ":invoice_id", "remind"],
                    "Send a payment reminder email for an unpaid sent invoice.",
                    [
                        {"name": "invoice_id", "type": "string", "required": True, "description": "Sent invoice ID", "example": "INV-1002"},
                        {"name": "subject", "type": "string", "required": False, "description": "Reminder subject line", "example": "Payment Reminder"},
                    ],
                    risk_tier="WRITE_SAFE",
                    dependencies=["list_invoices"],
                    tags=["invoice", "reminder", "follow_up"],
                    examples=["Remind customer about unpaid invoice INV-1002"],
                ),
                _ep(
                    "Get Invoice Details",
                    "get_invoice",
                    "GET",
                    ["v2", "invoicing", "invoices", ":invoice_id"],
                    "Retrieve full details, line items, and payment status for a specific PayPal invoice ID.",
                    [
                        {"name": "invoice_id", "type": "string", "required": True, "description": "PayPal invoice ID", "example": "INV-1001"},
                    ],
                    tags=["invoice", "lookup", "status"],
                    examples=["Check status of invoice INV-1001"],
                ),
                _ep(
                    "List Invoices",
                    "list_invoices",
                    "GET",
                    ["v2", "invoicing", "invoices"],
                    "List invoices filtered by status (DRAFT, SENT, PAID, CANCELLED) or recipient email.",
                    [
                        {"name": "status", "type": "string", "required": False, "enum": ["DRAFT", "SENT", "PAID", "CANCELLED"], "description": "Filter by invoice status"},
                        {"name": "recipient_email", "type": "string", "required": False, "description": "Filter by recipient email"},
                        {"name": "limit", "type": "integer", "required": False, "default": 20, "description": "Max results"},
                    ],
                    tags=["invoice", "list", "search"],
                    examples=["Show all unpaid sent invoices", "List invoices for alice@example.com"],
                ),
                _ep(
                    "Cancel Sent Invoice",
                    "cancel_sent_invoice",
                    "POST",
                    ["v2", "invoicing", "invoices", ":invoice_id", "cancel"],
                    "Cancel a sent unpaid PayPal invoice and notify the recipient.",
                    [
                        {"name": "invoice_id", "type": "string", "required": True, "description": "Invoice ID to cancel", "example": "INV-1002"},
                        {"name": "reason", "type": "string", "required": False, "description": "Cancellation reason", "example": "Duplicate invoice"},
                    ],
                    risk_tier="WRITE_FINANCIAL",
                    dependencies=["get_invoice"],
                    tags=["invoice", "cancel", "void"],
                    examples=["Cancel sent invoice INV-1002"],
                ),
                _ep(
                    "Record External Invoice Payment",
                    "record_invoice_payment",
                    "POST",
                    ["v2", "invoicing", "invoices", ":invoice_id", "payments"],
                    "Record an offline/manual payment (wire, check, cash) against an open PayPal invoice.",
                    [
                        {"name": "invoice_id", "type": "string", "required": True, "description": "Invoice ID"},
                        {"name": "amount", "type": "number", "required": True, "description": "Payment amount recorded"},
                        {"name": "method", "type": "string", "required": False, "default": "BANK_TRANSFER", "description": "Payment method"},
                    ],
                    risk_tier="WRITE_FINANCIAL",
                    dependencies=["get_invoice"],
                    tags=["invoice", "payment", "reconcile"],
                    examples=["Mark invoice INV-1002 as paid via bank transfer"],
                ),
                _ep(
                    "Generate Invoice QR Code",
                    "generate_invoice_qr",
                    "POST",
                    ["v2", "invoicing", "invoices", ":invoice_id", "generate-qr-code"],
                    "Generate a scannable payment QR code payload for an invoice.",
                    [
                        {"name": "invoice_id", "type": "string", "required": True, "description": "Target invoice ID"},
                        {"name": "width", "type": "integer", "required": False, "default": 300, "description": "QR width in pixels"},
                    ],
                    risk_tier="READ",
                    tags=["invoice", "qr", "checkout"],
                    examples=["Generate a QR code for invoice INV-1001"],
                ),
            ],
        },
        {
            "name": "Payments",
            "item": [
                _ep(
                    "Create Order",
                    "create_order",
                    "POST",
                    ["v2", "checkout", "orders"],
                    "Create a PayPal checkout order with intent CAPTURE or AUTHORIZE.",
                    [
                        {"name": "amount", "type": "number", "required": True, "description": "Order total amount"},
                        {"name": "currency", "type": "string", "required": False, "default": "USD", "description": "ISO currency code"},
                        {"name": "intent", "type": "string", "required": False, "enum": ["CAPTURE", "AUTHORIZE"], "default": "CAPTURE", "description": "Payment intent"},
                        {"name": "customer_id", "type": "string", "required": False, "description": "Associated customer ID"},
                    ],
                    risk_tier="WRITE_FINANCIAL",
                    tags=["payment", "order", "checkout"],
                    examples=["Create a $120 checkout order"],
                ),
                _ep(
                    "Capture Order Payment",
                    "capture_order",
                    "POST",
                    ["v2", "checkout", "orders", ":order_id", "capture"],
                    "Capture funds for an approved PayPal checkout order.",
                    [
                        {"name": "order_id", "type": "string", "required": True, "description": "Approved order ID"},
                    ],
                    risk_tier="WRITE_FINANCIAL",
                    dependencies=["get_order_details"],
                    tags=["payment", "capture", "settlement"],
                    examples=["Capture payment for order ORD-501"],
                ),
                _ep(
                    "Authorize Order Payment",
                    "authorize_order",
                    "POST",
                    ["v2", "checkout", "orders", ":order_id", "authorize"],
                    "Place a temporary payment authorization hold on an approved order.",
                    [
                        {"name": "order_id", "type": "string", "required": True, "description": "Order ID to authorize"},
                    ],
                    risk_tier="WRITE_FINANCIAL",
                    dependencies=["get_order_details"],
                    tags=["payment", "authorize", "hold"],
                    examples=["Authorize funds for order ORD-501"],
                ),
                _ep(
                    "Get Order Details",
                    "get_order_details",
                    "GET",
                    ["v2", "checkout", "orders", ":order_id"],
                    "Retrieve status, line items, and capture IDs for a PayPal order.",
                    [
                        {"name": "order_id", "type": "string", "required": True, "description": "PayPal order ID"},
                    ],
                    tags=["payment", "order", "lookup"],
                    examples=["Check details of order ORD-501"],
                ),
                _ep(
                    "Refund Captured Payment",
                    "refund_captured_payment",
                    "POST",
                    ["v2", "payments", "captures", ":capture_id", "refund"],
                    "Issue a full or partial refund for a captured PayPal payment.",
                    [
                        {"name": "capture_id", "type": "string", "required": True, "description": "Captured payment ID"},
                        {"name": "amount", "type": "number", "required": False, "description": "Partial refund amount (omit for full refund)"},
                        {"name": "reason", "type": "string", "required": False, "description": "Note to payer for refund"},
                    ],
                    risk_tier="WRITE_FINANCIAL",
                    dependencies=["get_capture_details"],
                    tags=["payment", "refund", "reversal"],
                    examples=["Refund $25 on capture CAP-2001"],
                ),
                _ep(
                    "Void Authorization",
                    "void_authorization",
                    "POST",
                    ["v2", "payments", "authorizations", ":authorization_id", "void"],
                    "Release an uncaptured payment authorization hold.",
                    [
                        {"name": "authorization_id", "type": "string", "required": True, "description": "Authorization ID"},
                    ],
                    risk_tier="WRITE_FINANCIAL",
                    tags=["payment", "void", "authorization"],
                    examples=["Void authorization AUTH-301"],
                ),
                _ep(
                    "Get Capture Details",
                    "get_capture_details",
                    "GET",
                    ["v2", "payments", "captures", ":capture_id"],
                    "Fetch capture status, fees, net amount, and refund eligibility.",
                    [
                        {"name": "capture_id", "type": "string", "required": True, "description": "Capture ID"},
                    ],
                    tags=["payment", "capture", "lookup"],
                    examples=["Inspect capture CAP-2001"],
                ),
                _ep(
                    "List Payment Vault Tokens",
                    "list_payment_tokens",
                    "GET",
                    ["v3", "vault", "payment-tokens"],
                    "List vaulted payment methods saved for a customer_id.",
                    [
                        {"name": "customer_id", "type": "string", "required": True, "description": "Customer ID"},
                    ],
                    tags=["payment", "vault", "token", "card"],
                    examples=["List saved cards for user_123"],
                ),
            ],
        },
        {
            "name": "Disputes",
            "item": [
                _ep(
                    "List Disputes",
                    "list_disputes",
                    "GET",
                    ["v1", "customer", "disputes"],
                    "List customer disputes filtered by dispute_state (OPEN, UNDER_REVIEW, RESOLVED), customer_id, or transaction_id.",
                    [
                        {"name": "customer_id", "type": "string", "required": False, "description": "Filter disputes by customer ID or handle (e.g. user_123)"},
                        {"name": "dispute_state", "type": "string", "required": False, "enum": ["OPEN", "WAITING_FOR_SELLER_RESPONSE", "UNDER_REVIEW", "RESOLVED"], "description": "Dispute lifecycle state"},
                        {"name": "limit", "type": "integer", "required": False, "default": 20, "description": "Max disputes to return"},
                    ],
                    tags=["dispute", "chargeback", "claim", "open"],
                    examples=["Is there a dispute open from user_123?", "Show all open PayPal disputes"],
                ),
                _ep(
                    "Get Dispute Details",
                    "get_dispute_details",
                    "GET",
                    ["v1", "customer", "disputes", ":dispute_id"],
                    "Retrieve complete claim details, reason, disputed amount, evidence deadlines, and messages for a dispute_id.",
                    [
                        {"name": "dispute_id", "type": "string", "required": True, "description": "Dispute ID (e.g. PP-D-9001)"},
                    ],
                    tags=["dispute", "details", "evidence"],
                    examples=["Get details for dispute PP-D-9001"],
                ),
                _ep(
                    "Send Dispute Message",
                    "send_dispute_message",
                    "POST",
                    ["v1", "customer", "disputes", ":dispute_id", "send-message"],
                    "Post a seller response message to the customer in an active dispute resolution thread.",
                    [
                        {"name": "dispute_id", "type": "string", "required": True, "description": "Dispute ID"},
                        {"name": "message", "type": "string", "required": True, "description": "Message text to send to buyer"},
                    ],
                    risk_tier="WRITE_SAFE",
                    dependencies=["get_dispute_details"],
                    tags=["dispute", "message", "communication"],
                    examples=["Reply to dispute PP-D-9001 with tracking info"],
                ),
                _ep(
                    "Accept Dispute Claim",
                    "accept_dispute_claim",
                    "POST",
                    ["v1", "customer", "disputes", ":dispute_id", "accept-claim"],
                    "Accept liability on a buyer dispute and issue an automatic refund to close the dispute.",
                    [
                        {"name": "dispute_id", "type": "string", "required": True, "description": "Dispute ID to accept"},
                        {"name": "note", "type": "string", "required": True, "description": "Reason/resolution note"},
                    ],
                    risk_tier="WRITE_FINANCIAL",
                    dependencies=["get_dispute_details"],
                    tags=["dispute", "accept", "refund", "close"],
                    examples=["Accept and refund dispute PP-D-9001"],
                ),
                _ep(
                    "Provide Dispute Evidence",
                    "provide_dispute_evidence",
                    "POST",
                    ["v1", "customer", "disputes", ":dispute_id", "provide-evidence"],
                    "Submit tracking numbers, delivery proof, or receipts to contest an open dispute.",
                    [
                        {"name": "dispute_id", "type": "string", "required": True, "description": "Dispute ID"},
                        {"name": "evidence_type", "type": "string", "required": True, "description": "e.g. PROOF_OF_FULFILLMENT, PROOF_OF_REFUND"},
                        {"name": "tracking_number", "type": "string", "required": False, "description": "Carrier tracking number"},
                        {"name": "notes", "type": "string", "required": False, "description": "Supporting statement"},
                    ],
                    risk_tier="WRITE_SAFE",
                    dependencies=["get_dispute_details"],
                    tags=["dispute", "evidence", "contest", "chargeback"],
                    examples=["Upload shipping proof for dispute PP-D-9001"],
                ),
                _ep(
                    "Escalate Dispute to Claim",
                    "escalate_dispute_to_claim",
                    "POST",
                    ["v1", "customer", "disputes", ":dispute_id", "escalate"],
                    "Escalate an inquiry-stage dispute to a formal PayPal claim for adjudication.",
                    [
                        {"name": "dispute_id", "type": "string", "required": True, "description": "Dispute ID"},
                        {"name": "note", "type": "string", "required": True, "description": "Escalation rationale"},
                    ],
                    risk_tier="WRITE_SAFE",
                    dependencies=["get_dispute_details"],
                    tags=["dispute", "escalate", "claim"],
                    examples=["Escalate dispute PP-D-9001 to PayPal review"],
                ),
                _ep(
                    "Appeal Resolved Dispute",
                    "appeal_dispute",
                    "POST",
                    ["v1", "customer", "disputes", ":dispute_id", "appeal"],
                    "Appeal a closed dispute outcome within 10 days with new supporting evidence.",
                    [
                        {"name": "dispute_id", "type": "string", "required": True, "description": "Closed dispute ID"},
                        {"name": "evidence_summary", "type": "string", "required": True, "description": "New evidence summary"},
                    ],
                    risk_tier="WRITE_SAFE",
                    dependencies=["get_dispute_details"],
                    tags=["dispute", "appeal"],
                    examples=["Appeal decision on dispute PP-D-9002"],
                ),
            ],
        },
        {
            "name": "Reporting",
            "item": [
                _ep(
                    "List Transactions",
                    "list_transactions",
                    "GET",
                    ["v1", "reporting", "transactions"],
                    "Retrieve itemized account transactions within a start_date and end_date window.",
                    [
                        {"name": "start_date", "type": "string", "required": False, "description": "Start date YYYY-MM-DD"},
                        {"name": "end_date", "type": "string", "required": False, "description": "End date YYYY-MM-DD"},
                        {"name": "transaction_status", "type": "string", "required": False, "enum": ["S", "P", "V", "D"], "description": "S=Success, P=Pending, V=Reversed, D=Denied"},
                        {"name": "customer_id", "type": "string", "required": False, "description": "Filter by customer ID"},
                    ],
                    tags=["reporting", "transactions", "ledger", "history"],
                    examples=["Show transactions from last month", "List recent transactions for user_123"],
                ),
                _ep(
                    "Get Sales Volume Summary",
                    "get_sales_summary",
                    "GET",
                    ["v1", "reporting", "sales-summary"],
                    "Compute aggregated gross sales volume, net revenue, fees, refund totals, and transaction count for a period (e.g. last_month, last_30_days, custom dates).",
                    [
                        {"name": "period", "type": "string", "required": False, "default": "last_month", "description": "Named window (last_month, this_month, last_30_days, ytd) or custom"},
                        {"name": "start_date", "type": "string", "required": False, "description": "Custom start date YYYY-MM-DD"},
                        {"name": "end_date", "type": "string", "required": False, "description": "Custom end date YYYY-MM-DD"},
                        {"name": "currency", "type": "string", "required": False, "default": "USD", "description": "Filter by currency"},
                    ],
                    tags=["reporting", "sales", "volume", "revenue", "analytics", "last month"],
                    examples=["What was my total sales volume last month?", "Summarize revenue for Q4"],
                ),
                _ep(
                    "Get Settlement Report",
                    "get_settlement_report",
                    "GET",
                    ["v1", "reporting", "settlements"],
                    "Fetch settled bank deposit batches and settlement timelines.",
                    [
                        {"name": "start_date", "type": "string", "required": False, "description": "Start date YYYY-MM-DD"},
                        {"name": "end_date", "type": "string", "required": False, "description": "End date YYYY-MM-DD"},
                    ],
                    tags=["reporting", "settlement", "bank", "deposit"],
                    examples=["Show bank settlements for this month"],
                ),
                _ep(
                    "Get Account Balance Snapshot",
                    "get_balance_snapshot",
                    "GET",
                    ["v1", "reporting", "balances"],
                    "Retrieve current available, pending, and reserved PayPal account balances by currency.",
                    [
                        {"name": "currency", "type": "string", "required": False, "default": "USD", "description": "Currency filter"},
                    ],
                    tags=["reporting", "balance", "treasury", "cash"],
                    examples=["What is my current PayPal balance?"],
                ),
                _ep(
                    "Export Reconciliation Report",
                    "export_reconciliation_csv",
                    "POST",
                    ["v1", "reporting", "reconciliation", "export"],
                    "Generate an accounting reconciliation export artifact for a date range.",
                    [
                        {"name": "start_date", "type": "string", "required": True, "description": "Start date YYYY-MM-DD"},
                        {"name": "end_date", "type": "string", "required": True, "description": "End date YYYY-MM-DD"},
                    ],
                    tags=["reporting", "export", "csv", "accounting"],
                    examples=["Export last month reconciliation CSV"],
                ),
                _ep(
                    "Get Fee Breakdown",
                    "get_fee_breakdown",
                    "GET",
                    ["v1", "reporting", "fees"],
                    "Analyze PayPal processing fees, cross-border fees, and chargeback fees for a period.",
                    [
                        {"name": "period", "type": "string", "required": False, "default": "last_month", "description": "Period window"},
                    ],
                    tags=["reporting", "fees", "cost"],
                    examples=["How much did I pay in PayPal fees last month?"],
                ),
            ],
        },
        {
            "name": "Payouts",
            "item": [
                _ep(
                    "Create Batch Payout",
                    "create_batch_payout",
                    "POST",
                    ["v1", "payments", "payouts"],
                    "Send a batch payout disbursement to one or more recipient emails or PayPal IDs.",
                    [
                        {"name": "recipient_email", "type": "string", "required": True, "description": "Payee email address"},
                        {"name": "amount", "type": "number", "required": True, "description": "Payout amount"},
                        {"name": "currency", "type": "string", "required": False, "default": "USD", "description": "Currency"},
                        {"name": "note", "type": "string", "required": False, "description": "Payout memo"},
                    ],
                    risk_tier="WRITE_FINANCIAL",
                    dependencies=["validate_payout_recipient"],
                    tags=["payout", "disbursement", "send_money"],
                    examples=["Send a $200 payout to contractor@vendor.io"],
                ),
                _ep(
                    "Get Payout Batch Status",
                    "get_payout_batch_status",
                    "GET",
                    ["v1", "payments", "payouts", ":payout_batch_id"],
                    "Check status and item counts of a submitted payout batch.",
                    [
                        {"name": "payout_batch_id", "type": "string", "required": True, "description": "Payout batch ID"},
                    ],
                    tags=["payout", "status", "batch"],
                    examples=["Check payout batch PAYOUT-701 status"],
                ),
                _ep(
                    "Get Payout Item Details",
                    "get_payout_item_details",
                    "GET",
                    ["v1", "payments", "payouts-item", ":payout_item_id"],
                    "Retrieve individual payout item settlement status and fees.",
                    [
                        {"name": "payout_item_id", "type": "string", "required": True, "description": "Payout item ID"},
                    ],
                    tags=["payout", "item", "lookup"],
                    examples=["Inspect payout item PI-11"],
                ),
                _ep(
                    "Cancel Unclaimed Payout",
                    "cancel_unclaimed_payout",
                    "POST",
                    ["v1", "payments", "payouts-item", ":payout_item_id", "cancel"],
                    "Cancel an unclaimed payout item and return funds to account balance.",
                    [
                        {"name": "payout_item_id", "type": "string", "required": True, "description": "Unclaimed payout item ID"},
                    ],
                    risk_tier="WRITE_FINANCIAL",
                    dependencies=["get_payout_item_details"],
                    tags=["payout", "cancel", "reclaim"],
                    examples=["Cancel unclaimed payout PI-11"],
                ),
                _ep(
                    "Validate Payout Recipient",
                    "validate_payout_recipient",
                    "POST",
                    ["v1", "payments", "payouts", "validate-recipient"],
                    "Verify that a recipient email or PayPal ID is eligible to receive payouts.",
                    [
                        {"name": "recipient_email", "type": "string", "required": True, "description": "Recipient email to verify"},
                    ],
                    tags=["payout", "validate", "compliance"],
                    examples=["Check if contractor@vendor.io can receive payouts"],
                ),
            ],
        },
        {
            "name": "Subscriptions",
            "item": [
                _ep(
                    "Create Billing Plan",
                    "create_billing_plan",
                    "POST",
                    ["v1", "billing", "plans"],
                    "Create a recurring subscription billing plan with interval and price.",
                    [
                        {"name": "name", "type": "string", "required": True, "description": "Plan display name"},
                        {"name": "amount", "type": "number", "required": True, "description": "Recurring cycle amount"},
                        {"name": "interval", "type": "string", "required": False, "enum": ["MONTH", "YEAR", "WEEK"], "default": "MONTH", "description": "Billing frequency"},
                    ],
                    risk_tier="WRITE_SAFE",
                    tags=["subscription", "plan", "recurring"],
                    examples=["Create a $29/month SaaS billing plan"],
                ),
                _ep(
                    "Activate Billing Plan",
                    "activate_plan",
                    "POST",
                    ["v1", "billing", "plans", ":plan_id", "activate"],
                    "Activate a created billing plan so customers can subscribe.",
                    [
                        {"name": "plan_id", "type": "string", "required": True, "description": "Billing plan ID"},
                    ],
                    risk_tier="WRITE_SAFE",
                    tags=["subscription", "plan", "activate"],
                    examples=["Activate plan P-100"],
                ),
                _ep(
                    "Create Subscription",
                    "create_subscription",
                    "POST",
                    ["v1", "billing", "subscriptions"],
                    "Enroll a subscriber email into an active recurring billing plan.",
                    [
                        {"name": "plan_id", "type": "string", "required": True, "description": "Active plan ID"},
                        {"name": "subscriber_email", "type": "string", "required": True, "description": "Subscriber email"},
                    ],
                    risk_tier="WRITE_FINANCIAL",
                    tags=["subscription", "enroll", "recurring"],
                    examples=["Subscribe alice@example.com to plan P-100"],
                ),
                _ep(
                    "Get Subscription Details",
                    "get_subscription",
                    "GET",
                    ["v1", "billing", "subscriptions", ":subscription_id"],
                    "Get status, next billing date, and cycle history for a subscription.",
                    [
                        {"name": "subscription_id", "type": "string", "required": True, "description": "Subscription ID"},
                    ],
                    tags=["subscription", "lookup", "status"],
                    examples=["Check status of subscription SUB-401"],
                ),
                _ep(
                    "Cancel Subscription",
                    "cancel_subscription",
                    "POST",
                    ["v1", "billing", "subscriptions", ":subscription_id", "cancel"],
                    "Permanently cancel an active recurring subscription.",
                    [
                        {"name": "subscription_id", "type": "string", "required": True, "description": "Subscription ID"},
                        {"name": "reason", "type": "string", "required": False, "description": "Cancellation reason"},
                    ],
                    risk_tier="WRITE_SAFE",
                    dependencies=["get_subscription"],
                    tags=["subscription", "cancel", "churn"],
                    examples=["Cancel subscription SUB-401"],
                ),
                _ep(
                    "Suspend Subscription",
                    "suspend_subscription",
                    "POST",
                    ["v1", "billing", "subscriptions", ":subscription_id", "suspend"],
                    "Temporarily pause billing on an active subscription.",
                    [
                        {"name": "subscription_id", "type": "string", "required": True, "description": "Subscription ID"},
                        {"name": "reason", "type": "string", "required": False, "description": "Pause reason"},
                    ],
                    risk_tier="WRITE_SAFE",
                    tags=["subscription", "pause", "suspend"],
                    examples=["Pause subscription SUB-401"],
                ),
                _ep(
                    "List Subscription Transactions",
                    "list_subscription_transactions",
                    "GET",
                    ["v1", "billing", "subscriptions", ":subscription_id", "transactions"],
                    "List recurring payment attempts for a subscription ID.",
                    [
                        {"name": "subscription_id", "type": "string", "required": True, "description": "Subscription ID"},
                    ],
                    tags=["subscription", "transactions", "history"],
                    examples=["Show billing history for SUB-401"],
                ),
            ],
        },
        {
            "name": "Customers",
            "item": [
                _ep(
                    "Lookup Customer Profile",
                    "lookup_customer",
                    "GET",
                    ["v1", "identity", "customers", "search"],
                    "Find a customer profile, email, account tier, and KYC status by customer_id (e.g. user_123), email, or name.",
                    [
                        {"name": "query", "type": "string", "required": True, "description": "Customer ID (e.g. user_123), email, or name"},
                    ],
                    tags=["customer", "user", "identity", "lookup", "email"],
                    examples=["Look up user_123 profile", "Find email for customer Alex Rivera"],
                ),
                _ep(
                    "Create Customer Profile",
                    "create_customer_profile",
                    "POST",
                    ["v1", "identity", "customers"],
                    "Register a new customer record with name and email.",
                    [
                        {"name": "name", "type": "string", "required": True, "description": "Full customer name"},
                        {"name": "email", "type": "string", "required": True, "description": "Customer email"},
                        {"name": "company", "type": "string", "required": False, "description": "Company name"},
                    ],
                    risk_tier="WRITE_SAFE",
                    tags=["customer", "create", "onboarding"],
                    examples=["Create customer record for Bob Lee"],
                ),
                _ep(
                    "Get Customer Risk Score",
                    "get_customer_risk_score",
                    "GET",
                    ["v1", "risk", "customers", ":customer_id", "score"],
                    "Return fraud risk score, chargeback ratio, and risk tier for a customer_id.",
                    [
                        {"name": "customer_id", "type": "string", "required": True, "description": "Customer ID"},
                    ],
                    tags=["customer", "risk", "fraud", "chargeback"],
                    examples=["Check fraud risk score for user_123"],
                ),
                _ep(
                    "List Customer Payment Methods",
                    "list_customer_payment_methods",
                    "GET",
                    ["v1", "identity", "customers", ":customer_id", "payment-methods"],
                    "List active funding instruments (card, ACH, PayPal wallet) linked to a customer.",
                    [
                        {"name": "customer_id", "type": "string", "required": True, "description": "Customer ID"},
                    ],
                    tags=["customer", "payment_methods", "wallet"],
                    examples=["Show payment methods for user_123"],
                ),
                _ep(
                    "Update Customer Contact",
                    "update_customer_contact",
                    "PATCH",
                    ["v1", "identity", "customers", ":customer_id"],
                    "Update customer email, phone, or billing address.",
                    [
                        {"name": "customer_id", "type": "string", "required": True, "description": "Customer ID"},
                        {"name": "email", "type": "string", "required": False, "description": "New email"},
                        {"name": "phone", "type": "string", "required": False, "description": "New phone"},
                    ],
                    risk_tier="WRITE_SAFE",
                    tags=["customer", "update", "contact"],
                    examples=["Update email for user_123"],
                ),
                _ep(
                    "Verify Customer KYC",
                    "verify_customer_kyc",
                    "POST",
                    ["v1", "identity", "customers", ":customer_id", "kyc-verify"],
                    "Check or trigger Know-Your-Customer (KYC) verification status for a customer.",
                    [
                        {"name": "customer_id", "type": "string", "required": True, "description": "Customer ID"},
                    ],
                    tags=["customer", "kyc", "compliance", "verification"],
                    examples=["Verify KYC status for user_123"],
                ),
                _ep(
                    "Get Customer Activity Summary",
                    "get_customer_activity_summary",
                    "GET",
                    ["v1", "identity", "customers", ":customer_id", "summary"],
                    "Return combined lifetime spend, open invoices, and dispute count for a customer_id.",
                    [
                        {"name": "customer_id", "type": "string", "required": True, "description": "Customer ID (e.g. user_123)"},
                    ],
                    tags=["customer", "summary", "activity", "ltv"],
                    examples=["Give me a full activity summary for user_123"],
                ),
            ],
        },
        {
            "name": "Webhooks & Catalog",
            "item": [
                _ep(
                    "List Webhooks",
                    "list_webhooks",
                    "GET",
                    ["v1", "notifications", "webhooks"],
                    "List configured PayPal webhook endpoints and subscribed event types.",
                    [],
                    tags=["webhook", "notifications", "events"],
                    examples=["List all active PayPal webhooks"],
                ),
                _ep(
                    "Create Webhook",
                    "create_webhook",
                    "POST",
                    ["v1", "notifications", "webhooks"],
                    "Register a new HTTPS webhook listener for PayPal event notifications.",
                    [
                        {"name": "url", "type": "string", "required": True, "description": "HTTPS listener URL"},
                        {"name": "event_types", "type": "array", "required": True, "description": "List of PayPal event names"},
                    ],
                    risk_tier="WRITE_SAFE",
                    tags=["webhook", "create", "listener"],
                    examples=["Subscribe https://api.acme.io/pp to INVOICING.INVOICE.PAID"],
                ),
                _ep(
                    "Verify Webhook Signature",
                    "verify_webhook_signature",
                    "POST",
                    ["v1", "notifications", "verify-webhook-signature"],
                    "Cryptographically verify an incoming PayPal webhook transmission signature.",
                    [
                        {"name": "webhook_id", "type": "string", "required": True, "description": "Webhook ID"},
                        {"name": "transmission_id", "type": "string", "required": True, "description": "Transmission header ID"},
                    ],
                    tags=["webhook", "security", "signature"],
                    examples=["Verify webhook transmission TX-991"],
                ),
                _ep(
                    "List Webhook Events",
                    "list_webhook_events",
                    "GET",
                    ["v1", "notifications", "webhooks-events"],
                    "Inspect recent webhook delivery logs and retry statuses.",
                    [
                        {"name": "event_type", "type": "string", "required": False, "description": "Filter by event type"},
                        {"name": "limit", "type": "integer", "required": False, "default": 15, "description": "Max events"},
                    ],
                    tags=["webhook", "events", "delivery", "debug"],
                    examples=["Show recent failed webhook deliveries"],
                ),
                _ep(
                    "Create Catalog Product",
                    "create_catalog_product",
                    "POST",
                    ["v1", "catalogs", "products"],
                    "Create a product entry in the PayPal merchant catalog for subscriptions or invoicing.",
                    [
                        {"name": "name", "type": "string", "required": True, "description": "Product name"},
                        {"name": "product_type", "type": "string", "required": False, "enum": ["PHYSICAL", "DIGITAL", "SERVICE"], "default": "SERVICE", "description": "Product category"},
                    ],
                    risk_tier="WRITE_SAFE",
                    tags=["catalog", "product", "sku"],
                    examples=["Add Enterprise Advisory product to catalog"],
                ),
                _ep(
                    "List Catalog Products",
                    "list_catalog_products",
                    "GET",
                    ["v1", "catalogs", "products"],
                    "List merchant products registered in the PayPal catalog.",
                    [
                        {"name": "limit", "type": "integer", "required": False, "default": 20, "description": "Max products"},
                    ],
                    tags=["catalog", "product", "list"],
                    examples=["List products in my PayPal catalog"],
                ),
                _ep(
                    "Get PayPal API Health Status",
                    "get_api_health_status",
                    "GET",
                    ["v1", "status", "health"],
                    "Check operational health and latency of PayPal gateway endpoints.",
                    [],
                    tags=["health", "status", "gateway"],
                    examples=["Are PayPal invoicing APIs healthy right now?"],
                ),
            ],
        },
    ]

    return {
        "info": {
            "_postman_id": "7f3f2c4a-8c2e-4f0b-9d1a-paypal55toolmesh",
            "name": "PayPal Enterprise API Collection (55 Endpoints)",
            "description": "Curated 55-endpoint PayPal REST API Postman v2.1 collection covering Invoicing, Payments, Disputes, Reporting, Payouts, Subscriptions, Customers, and Webhooks/Catalog.",
            "schema": "https://schema.getpostman.com/json/collection/v2.1.0/collection.json",
        },
        "item": folders,
    }


def main() -> None:
    POSTMAN_COLLECTION_PATH.parent.mkdir(parents=True, exist_ok=True)
    collection = build_paypal_postman_collection()
    POSTMAN_COLLECTION_PATH.write_text(json.dumps(collection, indent=2), encoding="utf-8")

    catalog_500 = generate_enterprise_catalog(
        postman_path=POSTMAN_COLLECTION_PATH,
        target_total=500,
        output_path=ENTERPRISE_CATALOG_PATH,
    )
    paypal_count = sum(1 for t in catalog_500 if t.service == "paypal")
    print(f"Generated PayPal Postman collection ({paypal_count} endpoints) -> {POSTMAN_COLLECTION_PATH}")
    print(f"Generated Enterprise catalog ({len(catalog_500)} total tools) -> {ENTERPRISE_CATALOG_PATH}")


if __name__ == "__main__":
    main()
