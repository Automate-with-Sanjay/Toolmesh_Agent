"""Resilient tool execution with Pydantic validation, circuit breakers, idempotency, and blackboard offloading."""

from __future__ import annotations

import json
import time
import uuid
from collections import defaultdict
from typing import Any

from pydantic import ValidationError

from toolmesh.observability.tracer import LocalTelemetryStore
from toolmesh.registry.models import ToolSpec
from toolmesh.sandbox.handlers import SandboxExecutor


class ArtifactStore:
    """Blackboard storage for large tool payloads so raw JSON doesn't bloat LLM context."""

    def __init__(self) -> None:
        self._store: dict[str, dict[str, Any]] = {}

    def put(self, tool_id: str, payload: dict[str, Any]) -> str:
        art_id = f"art_{uuid.uuid4().hex[:8]}"
        self._store[art_id] = {"tool_id": tool_id, "payload": payload}
        return art_id

    def get(self, art_id: str) -> dict[str, Any] | None:
        return self._store.get(art_id)

    def summarize_if_large(
        self,
        tool_id: str,
        payload: dict[str, Any],
        char_threshold: int = 2200,
        row_threshold: int = 10,
    ) -> dict[str, Any]:
        serialized = json.dumps(payload)
        large_list_key = None
        for k, v in payload.items():
            if isinstance(v, list) and len(v) > row_threshold:
                large_list_key = k
                break

        if len(serialized) <= char_threshold and large_list_key is None:
            return payload

        art_id = self.put(tool_id, payload)
        summary: dict[str, Any] = {
            "offloaded_to_blackboard": True,
            "artifact_id": art_id,
            "total_chars": len(serialized),
        }
        for k, v in payload.items():
            if isinstance(v, list):
                summary[f"{k}_total_count"] = len(v)
                summary[f"{k}_sample_first_3"] = v[:3]
            else:
                summary[k] = v
        return summary


class CircuitBreaker:
    """Simple per-service circuit breaker to isolate degraded downstream APIs."""

    def __init__(self, failure_threshold: int = 3, recovery_seconds: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_seconds = recovery_seconds
        self._failures: dict[str, int] = defaultdict(int)
        self._opened_at: dict[str, float] = {}

    def allow(self, service: str) -> bool:
        opened = self._opened_at.get(service)
        if opened is None:
            return True
        if time.monotonic() - opened >= self.recovery_seconds:
            del self._opened_at[service]
            self._failures[service] = 0
            return True
        return False

    def record_success(self, service: str) -> None:
        self._failures[service] = 0
        self._opened_at.pop(service, None)

    def record_failure(self, service: str) -> None:
        self._failures[service] += 1
        if self._failures[service] >= self.failure_threshold:
            self._opened_at[service] = time.monotonic()


class ResilientToolExecutor:
    """Wraps SandboxExecutor with schema validation, backoff retries, idempotency, and audit logging."""

    def __init__(
        self,
        sandbox: SandboxExecutor,
        telemetry: LocalTelemetryStore,
        artifacts: ArtifactStore | None = None,
    ) -> None:
        self.sandbox = sandbox
        self.telemetry = telemetry
        self.artifacts = artifacts or ArtifactStore()
        self.circuit_breaker = CircuitBreaker()
        self._idempotency_cache: dict[str, dict[str, Any]] = {}
        self._transient_fault_Budget: dict[str, int] = {}

    def inject_transient_faults(self, tool_id: str, count: int) -> None:
        """Test hook to simulate transient 429/503 responses and verify exponential backoff."""
        self._transient_fault_Budget[tool_id] = count

    def execute_spec(
        self,
        spec: ToolSpec,
        raw_args: dict[str, Any],
        *,
        request_id: str,
        session_id: str,
        idempotency_key: str | None = None,
        max_transient_retries: int = 2,
    ) -> tuple[bool, dict[str, Any]]:
        """Validate args via Pydantic, enforce circuit breaker/idempotency, and execute."""
        t0 = time.perf_counter()

        # 1. Pre-execution Pydantic schema validation
        args_model = spec.build_args_model()
        try:
            validated = args_model.model_validate(raw_args)
            clean_args = validated.model_dump(exclude_none=True)
        except ValidationError as exc:
            latency = (time.perf_counter() - t0) * 1000.0
            err_msg = "; ".join(
                f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}" for e in exc.errors()
            )
            self.telemetry.log_tool_call(
                request_id=request_id,
                session_id=session_id,
                tool_name=spec.tool_id,
                risk_tier=spec.risk_tier,
                args=raw_args,
                status="VALIDATION_ERROR",
                latency_ms=latency,
                error_message=err_msg,
            )
            return False, {
                "error": "SCHEMA_VALIDATION_ERROR",
                "tool_id": spec.tool_id,
                "details": err_msg,
                "hint": "Fix the invalid or missing parameters and retry.",
            }

        # 2. Idempotency check for mutating calls
        idem_key = idempotency_key
        if spec.risk_tier != "READ" and idem_key and idem_key in self._idempotency_cache:
            cached = dict(self._idempotency_cache[idem_key])
            cached["idempotent_replay"] = True
            return True, cached

        # 3. Circuit breaker check
        if not self.circuit_breaker.allow(spec.service):
            latency = (time.perf_counter() - t0) * 1000.0
            err = f"Circuit breaker OPEN for service '{spec.service}'. Retry later."
            self.telemetry.log_tool_call(
                request_id=request_id,
                session_id=session_id,
                tool_name=spec.tool_id,
                risk_tier=spec.risk_tier,
                args=clean_args,
                status="CIRCUIT_OPEN",
                latency_ms=latency,
                error_message=err,
            )
            return False, {"error": "CIRCUIT_OPEN", "message": err}

        # 4. Execution with transient exponential backoff
        attempt = 0
        while True:
            try:
                if self._transient_fault_Budget.get(spec.tool_id, 0) > 0:
                    self._transient_fault_Budget[spec.tool_id] -= 1
                    raise ConnectionError("429 RATE_LIMIT_REACHED: Simulated transient throttling")

                raw_result = self.sandbox.execute(spec, clean_args)
                self.circuit_breaker.record_success(spec.service)
                break
            except Exception as exc:
                attempt += 1
                if attempt > max_transient_retries:
                    self.circuit_breaker.record_failure(spec.service)
                    latency = (time.perf_counter() - t0) * 1000.0
                    self.telemetry.log_tool_call(
                        request_id=request_id,
                        session_id=session_id,
                        tool_name=spec.tool_id,
                        risk_tier=spec.risk_tier,
                        args=clean_args,
                        status="TRANSIENT_FAILURE",
                        latency_ms=latency,
                        error_message=str(exc),
                    )
                    return False, {"error": "API_EXECUTION_FAILED", "message": str(exc)}
                time.sleep(0.05 * (2 ** (attempt - 1)))

        # 5. Cache idempotency & offload large payloads to Blackboard
        if spec.risk_tier != "READ" and idem_key:
            self._idempotency_cache[idem_key] = raw_result

        bounded_result = self.artifacts.summarize_if_large(spec.tool_id, raw_result)
        latency = (time.perf_counter() - t0) * 1000.0
        status = "ERROR" if isinstance(raw_result, dict) and raw_result.get("error") else "SUCCESS"

        self.telemetry.log_tool_call(
            request_id=request_id,
            session_id=session_id,
            tool_name=spec.tool_id,
            risk_tier=spec.risk_tier,
            args=clean_args,
            status=status,
            latency_ms=latency,
            idempotency_key=idem_key,
            error_message=raw_result.get("error") if isinstance(raw_result, dict) else None,
        )
        return status == "SUCCESS", bounded_result
