"""Executable sandbox handlers for all 55 PayPal APIs and 445 enterprise mock APIs."""

from __future__ import annotations

import json
import uuid
from datetime import date, timedelta
from typing import Any

from toolmesh.registry.models import ToolSpec
from .db import SandboxDB, _last_month_dates


class SandboxExecutor:
    """Executes validated PayPal and multi-service tool calls against SandboxDB."""

    def __init__(self, db: SandboxDB) -> None:
        self.db = db

    def execute(self, spec: ToolSpec, args: dict[str, Any]) -> dict[str, Any]:
        """Dispatch to dedicated PayPal handler if available, else structured enterprise mock."""
        handler = getattr(self, f"_handle_{spec.tool_id}", None)
        if handler is not None:
            return handler(args)
        return self._handle_generic(spec, args)

    # ---- Invoicing ----
    def _handle_create_draft_invoice(self, args: dict[str, Any]) -> dict[str, Any]:
        inv_id = self.db.next_id("INV", "invoices", "invoice_id")
        today_str = date.today().isoformat()
        currency = args.get("currency") or "USD"
        item_name = args.get("item_name") or "Services Rendered"
        note = args.get("note") or ""
        self.db.execute(
            "INSERT INTO invoices VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (inv_id, args["recipient_email"], float(args["amount"]), currency, item_name, note, "DRAFT", today_str),
        )
        return {
            "invoice_id": inv_id,
            "status": "DRAFT",
            "recipient_email": args["recipient_email"],
            "amount": float(args["amount"]),
            "currency": currency,
            "item_name": item_name,
        }

    def _handle_send_invoice(self, args: dict[str, Any]) -> dict[str, Any]:
        inv_id = args["invoice_id"]
        rows = self.db.query_all("SELECT * FROM invoices WHERE invoice_id = ?", (inv_id,))
        if not rows:
            return {"error": f"Invoice {inv_id} not found", "status_code": 404}
        self.db.execute("UPDATE invoices SET status = 'SENT' WHERE invoice_id = ?", (inv_id,))
        row = rows[0]
        return {
            "invoice_id": inv_id,
            "status": "SENT",
            "recipient_email": row["recipient_email"],
            "amount": row["amount"],
            "currency": row["currency"],
            "payment_link": f"https://www.sandbox.paypal.com/invoice/p/#{inv_id}",
        }

    def _handle_send_invoice_reminder(self, args: dict[str, Any]) -> dict[str, Any]:
        inv_id = args["invoice_id"]
        rows = self.db.query_all("SELECT * FROM invoices WHERE invoice_id = ?", (inv_id,))
        if not rows:
            return {"error": f"Invoice {inv_id} not found", "status_code": 404}
        return {"invoice_id": inv_id, "reminder_sent": True, "recipient_email": rows[0]["recipient_email"]}

    def _handle_get_invoice(self, args: dict[str, Any]) -> dict[str, Any]:
        rows = self.db.query_all("SELECT * FROM invoices WHERE invoice_id = ?", (args["invoice_id"],))
        if not rows:
            return {"error": f"Invoice {args['invoice_id']} not found", "status_code": 404}
        return rows[0]

    def _handle_list_invoices(self, args: dict[str, Any]) -> dict[str, Any]:
        sql = "SELECT * FROM invoices WHERE 1=1"
        params: list[Any] = []
        if args.get("status"):
            sql += " AND status = ?"
            params.append(args["status"])
        if args.get("recipient_email"):
            sql += " AND recipient_email = ?"
            params.append(args["recipient_email"])
        limit = int(args.get("limit") or 20)
        sql += f" ORDER BY created_at DESC LIMIT {limit}"
        rows = self.db.query_all(sql, tuple(params))
        return {"count": len(rows), "invoices": rows}

    def _handle_cancel_sent_invoice(self, args: dict[str, Any]) -> dict[str, Any]:
        inv_id = args["invoice_id"]
        rows = self.db.query_all("SELECT * FROM invoices WHERE invoice_id = ?", (inv_id,))
        if not rows:
            return {"error": f"Invoice {inv_id} not found", "status_code": 404}
        self.db.execute("UPDATE invoices SET status = 'CANCELLED' WHERE invoice_id = ?", (inv_id,))
        return {"invoice_id": inv_id, "status": "CANCELLED", "reason": args.get("reason", "Cancelled by merchant")}

    def _handle_record_invoice_payment(self, args: dict[str, Any]) -> dict[str, Any]:
        inv_id = args["invoice_id"]
        self.db.execute("UPDATE invoices SET status = 'PAID' WHERE invoice_id = ?", (inv_id,))
        return {"invoice_id": inv_id, "status": "PAID", "recorded_amount": float(args["amount"]), "method": args.get("method", "BANK_TRANSFER")}

    def _handle_generate_invoice_qr(self, args: dict[str, Any]) -> dict[str, Any]:
        return {"invoice_id": args["invoice_id"], "qr_base64_preview": f"data:image/png;base64,QR_{args['invoice_id']}"}

    # ---- Payments ----
    def _handle_create_order(self, args: dict[str, Any]) -> dict[str, Any]:
        ord_id = self.db.next_id("ORD", "orders", "order_id")
        self.db.execute(
            "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?)",
            (ord_id, args.get("customer_id"), float(args["amount"]), args.get("currency", "USD"), args.get("intent", "CAPTURE"), "CREATED", None),
        )
        return {"order_id": ord_id, "status": "CREATED", "amount": float(args["amount"]), "intent": args.get("intent", "CAPTURE")}

    def _handle_capture_order(self, args: dict[str, Any]) -> dict[str, Any]:
        ord_id = args["order_id"]
        rows = self.db.query_all("SELECT * FROM orders WHERE order_id = ?", (ord_id,))
        if not rows:
            return {"error": f"Order {ord_id} not found", "status_code": 404}
        cap_id = f"CAP-{uuid.uuid4().hex[:6].upper()}"
        self.db.execute("UPDATE orders SET status = 'COMPLETED', capture_id = ? WHERE order_id = ?", (cap_id, ord_id))
        return {"order_id": ord_id, "capture_id": cap_id, "status": "COMPLETED", "amount": rows[0]["amount"]}

    def _handle_authorize_order(self, args: dict[str, Any]) -> dict[str, Any]:
        ord_id = args["order_id"]
        auth_id = f"AUTH-{uuid.uuid4().hex[:6].upper()}"
        self.db.execute("UPDATE orders SET status = 'AUTHORIZED' WHERE order_id = ?", (ord_id,))
        return {"order_id": ord_id, "authorization_id": auth_id, "status": "AUTHORIZED"}

    def _handle_get_order_details(self, args: dict[str, Any]) -> dict[str, Any]:
        rows = self.db.query_all("SELECT * FROM orders WHERE order_id = ?", (args["order_id"],))
        return rows[0] if rows else {"error": f"Order {args['order_id']} not found", "status_code": 404}

    def _handle_refund_captured_payment(self, args: dict[str, Any]) -> dict[str, Any]:
        return {
            "refund_id": f"REF-{uuid.uuid4().hex[:6].upper()}",
            "capture_id": args["capture_id"],
            "amount_refunded": args.get("amount") or "FULL",
            "status": "COMPLETED",
            "reason": args.get("reason", "Merchant issued refund"),
        }

    def _handle_void_authorization(self, args: dict[str, Any]) -> dict[str, Any]:
        return {"authorization_id": args["authorization_id"], "status": "VOIDED"}

    def _handle_get_capture_details(self, args: dict[str, Any]) -> dict[str, Any]:
        return {"capture_id": args["capture_id"], "status": "COMPLETED", "amount": 450.00, "currency": "USD", "refundable": True}

    def _handle_list_payment_tokens(self, args: dict[str, Any]) -> dict[str, Any]:
        return {
            "customer_id": args["customer_id"],
            "tokens": [{"token_id": "TOK-VISA-4242", "brand": "VISA", "last4": "4242", "default": True}],
        }

    # ---- Disputes ----
    def _handle_list_disputes(self, args: dict[str, Any]) -> dict[str, Any]:
        sql = "SELECT dispute_id, customer_id, transaction_id, amount, currency, dispute_state, reason, created_date FROM disputes WHERE 1=1"
        params: list[Any] = []
        if args.get("customer_id"):
            sql += " AND LOWER(customer_id) = LOWER(?)"
            params.append(args["customer_id"])
        if args.get("dispute_state"):
            sql += " AND dispute_state = ?"
            params.append(args["dispute_state"])
        limit = int(args.get("limit") or 20)
        sql += f" LIMIT {limit}"
        rows = self.db.query_all(sql, tuple(params))
        return {"count": len(rows), "disputes": rows}

    def _handle_get_dispute_details(self, args: dict[str, Any]) -> dict[str, Any]:
        rows = self.db.query_all("SELECT * FROM disputes WHERE dispute_id = ?", (args["dispute_id"],))
        if not rows:
            return {"error": f"Dispute {args['dispute_id']} not found", "status_code": 404}
        return rows[0]

    def _handle_send_dispute_message(self, args: dict[str, Any]) -> dict[str, Any]:
        return {"dispute_id": args["dispute_id"], "status": "MESSAGE_SENT", "message": args["message"]}

    def _handle_accept_dispute_claim(self, args: dict[str, Any]) -> dict[str, Any]:
        did = args["dispute_id"]
        self.db.execute("UPDATE disputes SET dispute_state = 'RESOLVED' WHERE dispute_id = ?", (did,))
        return {"dispute_id": did, "dispute_state": "RESOLVED", "outcome": "RESOLVED_BUYER_FAVOUR", "note": args["note"]}

    def _handle_provide_dispute_evidence(self, args: dict[str, Any]) -> dict[str, Any]:
        did = args["dispute_id"]
        self.db.execute("UPDATE disputes SET dispute_state = 'UNDER_REVIEW' WHERE dispute_id = ?", (did,))
        return {
            "dispute_id": did,
            "dispute_state": "UNDER_REVIEW",
            "evidence_type": args["evidence_type"],
            "tracking_number": args.get("tracking_number"),
        }

    def _handle_escalate_dispute_to_claim(self, args: dict[str, Any]) -> dict[str, Any]:
        self.db.execute("UPDATE disputes SET dispute_state = 'UNDER_REVIEW' WHERE dispute_id = ?", (args["dispute_id"],))
        return {"dispute_id": args["dispute_id"], "dispute_state": "UNDER_REVIEW", "escalated": True}

    def _handle_appeal_dispute(self, args: dict[str, Any]) -> dict[str, Any]:
        return {"dispute_id": args["dispute_id"], "appeal_status": "SUBMITTED", "evidence_summary": args["evidence_summary"]}

    # ---- Reporting ----
    def _handle_list_transactions(self, args: dict[str, Any]) -> dict[str, Any]:
        sql = "SELECT * FROM transactions WHERE 1=1"
        params: list[Any] = []
        if args.get("start_date"):
            sql += " AND created_date >= ?"
            params.append(args["start_date"])
        if args.get("end_date"):
            sql += " AND created_date <= ?"
            params.append(args["end_date"])
        if args.get("transaction_status"):
            sql += " AND status = ?"
            params.append(args["transaction_status"])
        if args.get("customer_id"):
            sql += " AND LOWER(customer_id) = LOWER(?)"
            params.append(args["customer_id"])
        sql += " ORDER BY created_date DESC"
        rows = self.db.query_all(sql, tuple(params))
        return {"count": len(rows), "transactions": rows}

    def _handle_get_sales_summary(self, args: dict[str, Any]) -> dict[str, Any]:
        period = (args.get("period") or "last_month").lower()
        first_prev, last_prev, _ = _last_month_dates()
        today = date.today()
        if args.get("start_date") and args.get("end_date"):
            start_d, end_d = args["start_date"], args["end_date"]
            label = f"{start_d} to {end_d}"
        elif period == "this_month":
            start_d, end_d = today.replace(day=1).isoformat(), today.isoformat()
            label = f"This Month ({start_d[:7]})"
        elif period == "last_30_days":
            start_d, end_d = (today - timedelta(days=30)).isoformat(), today.isoformat()
            label = "Last 30 Days"
        elif period == "last_year":
            prev_year = today.year - 1
            start_d, end_d = f"{prev_year}-01-01", f"{prev_year}-12-31"
            label = f"Last Year ({prev_year})"
        elif period == "ytd":
            start_d, end_d = f"{today.year}-01-01", today.isoformat()
            label = f"Year-to-Date ({today.year})"
        else:
            start_d, end_d = first_prev, last_prev
            label = f"Last Month ({first_prev[:7]})"

        rows = self.db.query_all(
            "SELECT amount, fee FROM transactions WHERE status = 'S' AND created_date >= ? AND created_date <= ?",
            (start_d, end_d),
        )
        gross = round(sum(r["amount"] for r in rows), 2)
        fees = round(sum(r["fee"] for r in rows), 2)
        return {
            "period": period,
            "period_label": label,
            "start_date": start_d,
            "end_date": end_d,
            "currency": args.get("currency", "USD"),
            "transaction_count": len(rows),
            "gross_sales_usd": gross,
            "total_fees_usd": fees,
            "net_revenue_usd": round(gross - fees, 2),
        }

    def _handle_get_settlement_report(self, args: dict[str, Any]) -> dict[str, Any]:
        return {
            "settlements": [
                {"batch_id": "SET-8801", "settled_date": date.today().isoformat(), "amount_usd": 4250.00, "bank_last4": "6789"}
            ]
        }

    def _handle_get_balance_snapshot(self, args: dict[str, Any]) -> dict[str, Any]:
        return {"currency": args.get("currency", "USD"), "available_usd": 18420.55, "pending_usd": 1450.00, "reserved_usd": 149.00}

    def _handle_export_reconciliation_csv(self, args: dict[str, Any]) -> dict[str, Any]:
        return {
            "export_id": f"EXP-{uuid.uuid4().hex[:6].upper()}",
            "start_date": args["start_date"],
            "end_date": args["end_date"],
            "status": "READY",
            "download_url": "sandbox://exports/reconciliation.csv",
        }

    def _handle_get_fee_breakdown(self, args: dict[str, Any]) -> dict[str, Any]:
        summary = self._handle_get_sales_summary(args)
        return {
            "period_label": summary["period_label"],
            "total_fees_usd": summary["total_fees_usd"],
            "standard_processing_usd": round(summary["total_fees_usd"] * 0.92, 2),
            "cross_border_usd": round(summary["total_fees_usd"] * 0.08, 2),
        }

    # ---- Payouts ----
    def _handle_create_batch_payout(self, args: dict[str, Any]) -> dict[str, Any]:
        batch_id = f"PAYOUT-{uuid.uuid4().hex[:5].upper()}"
        item_id = f"PI-{uuid.uuid4().hex[:5].upper()}"
        self.db.execute(
            "INSERT INTO payouts VALUES (?, ?, ?, ?, ?, ?)",
            (batch_id, item_id, args["recipient_email"], float(args["amount"]), args.get("currency", "USD"), "SUCCESS"),
        )
        return {"payout_batch_id": batch_id, "payout_item_id": item_id, "recipient_email": args["recipient_email"], "amount": float(args["amount"]), "status": "SUCCESS"}

    def _handle_get_payout_batch_status(self, args: dict[str, Any]) -> dict[str, Any]:
        rows = self.db.query_all("SELECT * FROM payouts WHERE payout_batch_id = ?", (args["payout_batch_id"],))
        return rows[0] if rows else {"error": f"Batch {args['payout_batch_id']} not found", "status_code": 404}

    def _handle_get_payout_item_details(self, args: dict[str, Any]) -> dict[str, Any]:
        rows = self.db.query_all("SELECT * FROM payouts WHERE payout_item_id = ?", (args["payout_item_id"],))
        return rows[0] if rows else {"error": f"Payout item {args['payout_item_id']} not found", "status_code": 404}

    def _handle_cancel_unclaimed_payout(self, args: dict[str, Any]) -> dict[str, Any]:
        self.db.execute("UPDATE payouts SET status = 'RETURNED' WHERE payout_item_id = ?", (args["payout_item_id"],))
        return {"payout_item_id": args["payout_item_id"], "status": "RETURNED"}

    def _handle_validate_payout_recipient(self, args: dict[str, Any]) -> dict[str, Any]:
        return {"recipient_email": args["recipient_email"], "eligible": True, "account_status": "VERIFIED"}

    # ---- Subscriptions ----
    def _handle_create_billing_plan(self, args: dict[str, Any]) -> dict[str, Any]:
        return {"plan_id": f"P-{uuid.uuid4().hex[:5].upper()}", "name": args["name"], "amount": float(args["amount"]), "interval": args.get("interval", "MONTH"), "status": "CREATED"}

    def _handle_activate_plan(self, args: dict[str, Any]) -> dict[str, Any]:
        return {"plan_id": args["plan_id"], "status": "ACTIVE"}

    def _handle_create_subscription(self, args: dict[str, Any]) -> dict[str, Any]:
        sub_id = f"SUB-{uuid.uuid4().hex[:5].upper()}"
        self.db.execute(
            "INSERT INTO subscriptions VALUES (?, ?, ?, ?, ?, ?)",
            (sub_id, args["plan_id"], args["subscriber_email"], 299.0, "MONTH", "ACTIVE"),
        )
        return {"subscription_id": sub_id, "plan_id": args["plan_id"], "subscriber_email": args["subscriber_email"], "status": "ACTIVE"}

    def _handle_get_subscription(self, args: dict[str, Any]) -> dict[str, Any]:
        rows = self.db.query_all("SELECT * FROM subscriptions WHERE subscription_id = ?", (args["subscription_id"],))
        return rows[0] if rows else {"error": f"Subscription {args['subscription_id']} not found", "status_code": 404}

    def _handle_cancel_subscription(self, args: dict[str, Any]) -> dict[str, Any]:
        self.db.execute("UPDATE subscriptions SET status = 'CANCELLED' WHERE subscription_id = ?", (args["subscription_id"],))
        return {"subscription_id": args["subscription_id"], "status": "CANCELLED"}

    def _handle_suspend_subscription(self, args: dict[str, Any]) -> dict[str, Any]:
        self.db.execute("UPDATE subscriptions SET status = 'SUSPENDED' WHERE subscription_id = ?", (args["subscription_id"],))
        return {"subscription_id": args["subscription_id"], "status": "SUSPENDED"}

    def _handle_list_subscription_transactions(self, args: dict[str, Any]) -> dict[str, Any]:
        return {"subscription_id": args["subscription_id"], "transactions": [{"amount": 299.0, "status": "COMPLETED", "date": date.today().isoformat()}]}

    # ---- Customers ----
    def _handle_lookup_customer(self, args: dict[str, Any]) -> dict[str, Any]:
        q = f"%{args['query']}%"
        rows = self.db.query_all(
            "SELECT * FROM customers WHERE LOWER(customer_id) LIKE LOWER(?) OR LOWER(email) LIKE LOWER(?) OR LOWER(name) LIKE LOWER(?)",
            (q, q, q),
        )
        return {"count": len(rows), "customers": rows}

    def _handle_create_customer_profile(self, args: dict[str, Any]) -> dict[str, Any]:
        cid = self.db.next_id("cust", "customers", "customer_id")
        self.db.execute(
            "INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?, ?)",
            (cid, args["name"], args["email"], args.get("company", ""), "VERIFIED", 0.1, ""),
        )
        return {"customer_id": cid, "name": args["name"], "email": args["email"], "status": "CREATED"}

    def _handle_get_customer_risk_score(self, args: dict[str, Any]) -> dict[str, Any]:
        rows = self.db.query_all("SELECT customer_id, risk_score, kyc_status FROM customers WHERE customer_id = ?", (args["customer_id"],))
        return rows[0] if rows else {"error": f"Customer {args['customer_id']} not found", "status_code": 404}

    def _handle_list_customer_payment_methods(self, args: dict[str, Any]) -> dict[str, Any]:
        return {"customer_id": args["customer_id"], "methods": [{"type": "PAYPAL_WALLET", "verified": True}, {"type": "ACH_BANK", "last4": "8812"}]}

    def _handle_update_customer_contact(self, args: dict[str, Any]) -> dict[str, Any]:
        if args.get("email"):
            self.db.execute("UPDATE customers SET email = ? WHERE customer_id = ?", (args["email"], args["customer_id"]))
        return {"customer_id": args["customer_id"], "updated": True}

    def _handle_verify_customer_kyc(self, args: dict[str, Any]) -> dict[str, Any]:
        rows = self.db.query_all("SELECT customer_id, kyc_status FROM customers WHERE customer_id = ?", (args["customer_id"],))
        return rows[0] if rows else {"customer_id": args["customer_id"], "kyc_status": "NOT_FOUND"}

    def _handle_get_customer_activity_summary(self, args: dict[str, Any]) -> dict[str, Any]:
        cid = args["customer_id"]
        cust = self.db.query_all("SELECT * FROM customers WHERE LOWER(customer_id) = LOWER(?)", (cid,))
        txns = self.db.query_all("SELECT * FROM transactions WHERE LOWER(customer_id) = LOWER(?)", (cid,))
        disps = self.db.query_all("SELECT * FROM disputes WHERE LOWER(customer_id) = LOWER(?)", (cid,))
        return {
            "customer": cust[0] if cust else {"customer_id": cid},
            "transaction_count": len(txns),
            "total_spend_usd": round(sum(t["amount"] for t in txns), 2),
            "open_disputes": sum(1 for d in disps if d["dispute_state"] == "OPEN"),
            "disputes": disps,
        }

    # ---- Webhooks & Catalog ----
    def _handle_list_webhooks(self, args: dict[str, Any]) -> dict[str, Any]:
        rows = self.db.query_all("SELECT * FROM webhooks")
        return {"webhooks": rows}

    def _handle_create_webhook(self, args: dict[str, Any]) -> dict[str, Any]:
        wid = self.db.next_id("WH", "webhooks", "webhook_id")
        self.db.execute(
            "INSERT INTO webhooks VALUES (?, ?, ?, ?)",
            (wid, args["url"], json.dumps(args.get("event_types", [])), "ACTIVE"),
        )
        return {"webhook_id": wid, "url": args["url"], "status": "ACTIVE"}

    def _handle_verify_webhook_signature(self, args: dict[str, Any]) -> dict[str, Any]:
        return {"webhook_id": args["webhook_id"], "transmission_id": args["transmission_id"], "verification_status": "SUCCESS"}

    def _handle_list_webhook_events(self, args: dict[str, Any]) -> dict[str, Any]:
        return {"events": [{"event_id": "EVT-101", "event_type": "INVOICING.INVOICE.PAID", "delivery_status": "SUCCESS"}]}

    def _handle_create_catalog_product(self, args: dict[str, Any]) -> dict[str, Any]:
        pid = self.db.next_id("PROD", "catalog_products", "product_id")
        self.db.execute("INSERT INTO catalog_products VALUES (?, ?, ?)", (pid, args["name"], args.get("product_type", "SERVICE")))
        return {"product_id": pid, "name": args["name"], "product_type": args.get("product_type", "SERVICE")}

    def _handle_list_catalog_products(self, args: dict[str, Any]) -> dict[str, Any]:
        return {"products": self.db.query_all("SELECT * FROM catalog_products")}

    def _handle_get_api_health_status(self, args: dict[str, Any]) -> dict[str, Any]:
        return {"gateway": "paypal-sandbox", "status": "OPERATIONAL", "p95_latency_ms": 42}

    # ---- Generic Enterprise Multi-Service Mock ----
    def _handle_generic(self, spec: ToolSpec, args: dict[str, Any]) -> dict[str, Any]:
        return {
            "service": spec.service,
            "domain": spec.domain,
            "tool_id": spec.tool_id,
            "endpoint": f"{spec.http_method} {spec.endpoint}",
            "status": "EXECUTED_SANDBOX",
            "args_received": args,
            "mock_record_id": f"{spec.service[:3].upper()}-{uuid.uuid4().hex[:6].upper()}",
        }
