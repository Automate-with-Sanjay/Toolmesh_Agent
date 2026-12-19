"""Structured local telemetry (SQLite + JSONL) and LangSmith tracing integration."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from toolmesh.config import Settings


def configure_langsmith(settings: Settings) -> bool:
    """Configure LangSmith environment variables if tracing is enabled and an API key is present."""
    tracing_enabled = settings.langsmith_tracing or settings.langchain_tracing_v2
    api_key = (settings.langsmith_api_key or settings.langchain_api_key or "").strip()
    if not tracing_enabled or not api_key:
        return False

    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = api_key

    if settings.langsmith_endpoint:
        os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint.strip()

    agent_id = (settings.langsmith_agent_id or "").strip()
    agent_env = (settings.langsmith_agent_environment or "").strip()
    if agent_id and agent_env:
        # LangSmith requires either agent addressing OR project naming, never both.
        os.environ["LANGSMITH_AGENT_ID"] = agent_id
        os.environ["LANGSMITH_AGENT_ENVIRONMENT"] = agent_env
        os.environ.pop("LANGSMITH_PROJECT", None)
        os.environ.pop("LANGCHAIN_PROJECT", None)
    else:
        project = (settings.langsmith_project or settings.langchain_project or "toolmesh-agent").strip()
        os.environ["LANGSMITH_PROJECT"] = project
        os.environ.pop("LANGSMITH_AGENT_ID", None)
        os.environ.pop("LANGSMITH_AGENT_ENVIRONMENT", None)

    return True


class LocalTelemetryStore:
    """Persists request traces and tool execution audit logs for System Search & UI."""

    def __init__(self, db_path: Path | str, jsonl_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.jsonl_path = Path(jsonl_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS request_audit_logs (
                    request_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    user_query TEXT NOT NULL,
                    catalog_mode TEXT NOT NULL,
                    total_tools INTEGER NOT NULL,
                    predicted_domains_json TEXT NOT NULL,
                    hydrated_tools_json TEXT NOT NULL,
                    tools_executed_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    prompt_tokens_est INTEGER NOT NULL,
                    flat_tokens_est INTEGER NOT NULL,
                    response_preview TEXT,
                    error_message TEXT
                );

                CREATE TABLE IF NOT EXISTS tool_execution_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    risk_tier TEXT NOT NULL,
                    args_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    idempotency_key TEXT,
                    error_message TEXT
                );
                """
            )

    def log_request(
        self,
        *,
        request_id: str,
        session_id: str,
        user_query: str,
        catalog_mode: str,
        total_tools: int,
        predicted_domains: list[str],
        hydrated_tools: list[str],
        tools_executed: list[str],
        status: str,
        latency_ms: float,
        prompt_tokens_est: int,
        flat_tokens_est: int,
        response_preview: str = "",
        error_message: str | None = None,
    ) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO request_audit_logs
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    session_id,
                    ts,
                    user_query,
                    catalog_mode,
                    total_tools,
                    json.dumps(predicted_domains),
                    json.dumps(hydrated_tools),
                    json.dumps(tools_executed),
                    status,
                    round(latency_ms, 2),
                    prompt_tokens_est,
                    flat_tokens_est,
                    response_preview[:300],
                    error_message,
                ),
            )
            conn.commit()

        record = {
            "event": "request_completed",
            "timestamp": ts,
            "request_id": request_id,
            "session_id": session_id,
            "user_query": user_query,
            "catalog_mode": catalog_mode,
            "total_tools": total_tools,
            "predicted_domains": predicted_domains,
            "hydrated_tools": hydrated_tools,
            "tools_executed": tools_executed,
            "status": status,
            "latency_ms": round(latency_ms, 2),
            "prompt_tokens_est": prompt_tokens_est,
            "flat_tokens_est": flat_tokens_est,
            "error_message": error_message,
        }
        with self.jsonl_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(record) + "\n")

    def log_tool_call(
        self,
        *,
        request_id: str,
        session_id: str,
        tool_name: str,
        risk_tier: str,
        args: dict[str, Any],
        status: str,
        latency_ms: float,
        idempotency_key: str | None = None,
        error_message: str | None = None,
    ) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO tool_execution_logs
                (request_id, session_id, timestamp, tool_name, risk_tier, args_json, status, latency_ms, idempotency_key, error_message)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    session_id,
                    ts,
                    tool_name,
                    risk_tier,
                    json.dumps(args),
                    status,
                    round(latency_ms, 2),
                    idempotency_key,
                    error_message,
                ),
            )
            conn.commit()

    def query_requests(
        self,
        request_id: str | None = None,
        session_id: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM request_audit_logs WHERE 1=1"
        params: list[Any] = []
        if request_id and request_id.lower() != "last":
            sql += " AND request_id = ?"
            params.append(request_id)
        if session_id:
            sql += " AND session_id = ?"
            params.append(session_id)
        sql += f" ORDER BY timestamp DESC LIMIT {int(limit)}"

        with self._conn() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()

        results: list[dict[str, Any]] = []
        for r in rows:
            results.append(
                {
                    "request_id": r["request_id"],
                    "session_id": r["session_id"],
                    "timestamp": r["timestamp"],
                    "user_query": r["user_query"],
                    "catalog_mode": r["catalog_mode"],
                    "total_tools": r["total_tools"],
                    "predicted_domains": json.loads(r["predicted_domains_json"]),
                    "hydrated_tools": json.loads(r["hydrated_tools_json"]),
                    "tools_executed": json.loads(r["tools_executed_json"]),
                    "status": r["status"],
                    "latency_ms": r["latency_ms"],
                    "prompt_tokens_est": r["prompt_tokens_est"],
                    "flat_tokens_est": r["flat_tokens_est"],
                    "response_preview": r["response_preview"],
                    "error_message": r["error_message"],
                }
            )
        return results

    def query_tool_logs(self, request_id: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        sql = "SELECT * FROM tool_execution_logs WHERE 1=1"
        params: list[Any] = []
        if request_id:
            sql += " AND request_id = ?"
            params.append(request_id)
        sql += f" ORDER BY id DESC LIMIT {int(limit)}"
        with self._conn() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [dict(r) for r in rows]
