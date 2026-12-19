"""SQLite-backed stateful sandbox for PayPal APIs and enterprise mock entities."""

from __future__ import annotations

import json
import sqlite3
from datetime import date, timedelta
from pathlib import Path
from typing import Any


def _last_month_dates() -> tuple[str, str, list[str]]:
    today = date.today()
    first_this_month = today.replace(day=1)
    last_prev_month = first_this_month - timedelta(days=1)
    first_prev_month = last_prev_month.replace(day=1)
    days_prev = last_prev_month.day
    sample_dates = [
        first_prev_month.replace(day=min(d, days_prev)).isoformat()
        for d in (2, 4, 7, 10, 12, 15, 18, 20, 22, 25, 27, 28)
    ]
    return first_prev_month.isoformat(), last_prev_month.isoformat(), sample_dates


class SandboxDB:
    """Persistent SQLite database simulating PayPal merchant state."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._seed_if_empty()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS customers (
                    customer_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL,
                    company TEXT,
                    kyc_status TEXT DEFAULT 'VERIFIED',
                    risk_score REAL DEFAULT 0.12,
                    phone TEXT
                );

                CREATE TABLE IF NOT EXISTS invoices (
                    invoice_id TEXT PRIMARY KEY,
                    recipient_email TEXT NOT NULL,
                    amount REAL NOT NULL,
                    currency TEXT DEFAULT 'USD',
                    item_name TEXT,
                    note TEXT,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS transactions (
                    transaction_id TEXT PRIMARY KEY,
                    customer_id TEXT NOT NULL,
                    amount REAL NOT NULL,
                    fee REAL NOT NULL,
                    currency TEXT DEFAULT 'USD',
                    status TEXT NOT NULL,
                    txn_type TEXT NOT NULL,
                    created_date TEXT NOT NULL,
                    description TEXT
                );

                CREATE TABLE IF NOT EXISTS disputes (
                    dispute_id TEXT PRIMARY KEY,
                    customer_id TEXT NOT NULL,
                    transaction_id TEXT NOT NULL,
                    amount REAL NOT NULL,
                    currency TEXT DEFAULT 'USD',
                    dispute_state TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    created_date TEXT NOT NULL,
                    evidence_json TEXT DEFAULT '[]',
                    messages_json TEXT DEFAULT '[]'
                );

                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY,
                    customer_id TEXT,
                    amount REAL NOT NULL,
                    currency TEXT DEFAULT 'USD',
                    intent TEXT NOT NULL,
                    status TEXT NOT NULL,
                    capture_id TEXT
                );

                CREATE TABLE IF NOT EXISTS payouts (
                    payout_batch_id TEXT PRIMARY KEY,
                    payout_item_id TEXT NOT NULL,
                    recipient_email TEXT NOT NULL,
                    amount REAL NOT NULL,
                    currency TEXT DEFAULT 'USD',
                    status TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS subscriptions (
                    subscription_id TEXT PRIMARY KEY,
                    plan_id TEXT NOT NULL,
                    subscriber_email TEXT NOT NULL,
                    amount REAL NOT NULL,
                    interval TEXT NOT NULL,
                    status TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS webhooks (
                    webhook_id TEXT PRIMARY KEY,
                    url TEXT NOT NULL,
                    event_types_json TEXT NOT NULL,
                    status TEXT DEFAULT 'ACTIVE'
                );

                CREATE TABLE IF NOT EXISTS catalog_products (
                    product_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    product_type TEXT NOT NULL
                );
                """
            )

    def _seed_if_empty(self) -> None:
        with self._conn() as conn:
            count = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
            if count > 0:
                return

            _, _, prev_dates = _last_month_dates()
            today_str = date.today().isoformat()

            conn.executemany(
                "INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    ("user_123", "Alex Rivera", "alex.rivera@acme.io", "Acme Capital", "VERIFIED", 0.41, "+1-415-555-0123"),
                    ("cust_456", "Priya Sharma", "priya.sharma@finvault.com", "FinVault LLC", "VERIFIED", 0.08, "+1-212-555-0145"),
                    ("cust_789", "Marcus Chen", "marcus.chen@northstar.vc", "Northstar VC", "VERIFIED", 0.14, "+1-650-555-0199"),
                    ("cust_901", "Elena Rostova", "elena@quantbridge.ai", "QuantBridge", "PENDING_DOCS", 0.27, "+44-20-7946-0911"),
                ],
            )

            conn.executemany(
                "INSERT INTO invoices VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    ("INV-1001", "priya.sharma@finvault.com", 1250.00, "USD", "Prism Data Feed Q4", "Net 15", "PAID", prev_dates[1]),
                    ("INV-1002", "marcus.chen@northstar.vc", 480.00, "USD", "Advisory Retainer", "Due on receipt", "SENT", prev_dates[5]),
                    ("INV-1003", "alex.rivera@acme.io", 149.00, "USD", "API Tier Upgrade", "Monthly add-on", "PAID", prev_dates[8]),
                    ("INV-1004", "elena@quantbridge.ai", 320.00, "USD", "Analytics Seat", "Draft review", "DRAFT", today_str),
                    ("INV-1005", "priya.sharma@finvault.com", 890.00, "USD", "Custom Integration", "Paid via ACH", "PAID", today_str),
                ],
            )

            # 12 transactions last month totaling $14,850.00 gross (11 S + 1 reversed/excluded or all 12 S)
            # Let's make 12 completed ("S") transactions last month summing to exact $14,850.00!
            last_month_txns = [
                ("TXN-5001", "cust_456", 2400.00, 72.25, "USD", "S", "PAYMENT", prev_dates[0], "Enterprise license"),
                ("TXN-5002", "cust_789", 1850.00, 55.80, "USD", "S", "PAYMENT", prev_dates[1], "Quarterly analytics"),
                ("TXN-5003", "user_123", 149.00, 4.95, "USD", "S", "PAYMENT", prev_dates[2], "API Tier Upgrade"),
                ("TXN-5004", "cust_456", 1250.00, 37.87, "USD", "S", "INVOICE", prev_dates[3], "Prism Data Feed"),
                ("TXN-5005", "cust_901", 980.00, 29.79, "USD", "S", "PAYMENT", prev_dates[4], "Model API credits"),
                ("TXN-5006", "cust_789", 1620.00, 48.93, "USD", "S", "PAYMENT", prev_dates[5], "LP Portal Pack"),
                ("TXN-5007", "cust_456", 2100.00, 63.28, "USD", "S", "PAYMENT", prev_dates[6], "Risk Engine Sync"),
                ("TXN-5008", "user_123", 451.00, 13.97, "USD", "S", "PAYMENT", prev_dates[7], "Historical tick dump"),
                ("TXN-5009", "cust_901", 1150.00, 34.88, "USD", "S", "PAYMENT", prev_dates[8], "Data pipeline add-on"),
                ("TXN-5010", "cust_789", 800.00, 24.41, "USD", "S", "PAYMENT", prev_dates[9], "Advisory session"),
                ("TXN-5011", "cust_456", 1300.00, 39.36, "USD", "S", "PAYMENT", prev_dates[10], "Portfolio connector"),
                ("TXN-5012", "cust_901", 800.00, 24.41, "USD", "S", "PAYMENT", prev_dates[11], "Seat expansion"),
                # Current month transactions
                ("TXN-5101", "cust_456", 890.00, 27.10, "USD", "S", "INVOICE", today_str, "Custom Integration"),
                ("TXN-5102", "cust_789", 1450.00, 43.85, "USD", "S", "PAYMENT", today_str, "December renewal"),
            ]
            conn.executemany("INSERT INTO transactions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", last_month_txns)

            conn.executemany(
                "INSERT INTO disputes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        "PP-D-9001",
                        "user_123",
                        "TXN-5003",
                        149.00,
                        "USD",
                        "OPEN",
                        "MERCHANDISE_OR_SERVICE_NOT_RECEIVED",
                        today_str,
                        "[]",
                        json.dumps([{"sender": "BUYER", "message": "Did not receive API key activation email."}]),
                    ),
                    (
                        "PP-D-9002",
                        "cust_901",
                        "TXN-5005",
                        980.00,
                        "USD",
                        "RESOLVED",
                        "UNAUTHORIZED_TRANSACTION",
                        prev_dates[6],
                        json.dumps([{"type": "PROOF_OF_FULFILLMENT", "tracking": "DELIVERED-VERIFIED"}]),
                        "[]",
                    ),
                ],
            )

            conn.executemany(
                "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    ("ORD-501", "cust_456", 450.00, "USD", "CAPTURE", "APPROVED", "CAP-2001"),
                    ("ORD-502", "cust_789", 199.00, "USD", "AUTHORIZE", "CREATED", None),
                ],
            )

            conn.executemany(
                "INSERT INTO payouts VALUES (?, ?, ?, ?, ?, ?)",
                [
                    ("PAYOUT-701", "PI-11", "contractor@vendor.io", 350.00, "USD", "UNCLAIMED"),
                ],
            )

            conn.executemany(
                "INSERT INTO subscriptions VALUES (?, ?, ?, ?, ?, ?)",
                [
                    ("SUB-401", "P-100", "priya.sharma@finvault.com", 299.00, "MONTH", "ACTIVE"),
                ],
            )

            conn.executemany(
                "INSERT INTO webhooks VALUES (?, ?, ?, ?)",
                [
                    ("WH-01", "https://api.acme.io/webhooks/paypal", json.dumps(["INVOICING.INVOICE.PAID", "CUSTOMER.DISPUTE.CREATED"]), "ACTIVE"),
                ],
            )

            conn.executemany(
                "INSERT INTO catalog_products VALUES (?, ?, ?)",
                [
                    ("PROD-01", "Datazoic Prism Enterprise", "SERVICE"),
                    ("PROD-02", "PayPal API Telemetry Connector", "DIGITAL"),
                ],
            )

    def next_id(self, prefix: str, table: str, col: str) -> str:
        with self._conn() as conn:
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            return f"{prefix}-{1001 + count}"

    def query_all(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        with self._conn() as conn:
            conn.execute(sql, params)
            conn.commit()
