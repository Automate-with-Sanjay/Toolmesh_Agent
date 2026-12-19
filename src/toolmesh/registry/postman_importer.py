"""Postman Collection v2.1 importer that converts REST endpoints into ToolSpec entries."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .models import ParamField, ParamType, RiskTier, ToolSpec

_SAFE_ID_RE = re.compile(r"[^a-zA-Z0-9_]+")

_FINANCIAL_WRITE_HINTS = (
    "send_invoice",
    "capture",
    "refund",
    "payout",
    "pay",
    "cancel_sent",
    "accept_dispute",
    "create_subscription",
    "charge",
)


def _slugify(value: str) -> str:
    cleaned = _SAFE_ID_RE.sub("_", value.strip().lower()).strip("_")
    return re.sub(r"_+", "_", cleaned) or "unnamed_tool"


def _infer_param_type(val: Any) -> ParamType:
    if isinstance(val, bool):
        return "boolean"
    if isinstance(val, int):
        return "integer"
    if isinstance(val, float):
        return "number"
    if isinstance(val, list):
        return "array"
    if isinstance(val, dict):
        return "object"
    return "string"


def _infer_risk_tier(method: str, tool_id: str, meta: dict[str, Any]) -> RiskTier:
    explicit = meta.get("risk_tier")
    if explicit in ("READ", "WRITE_SAFE", "WRITE_FINANCIAL"):
        return explicit  # type: ignore[return-value]
    if method == "GET":
        return "READ"
    if any(hint in tool_id for hint in _FINANCIAL_WRITE_HINTS):
        return "WRITE_FINANCIAL"
    return "WRITE_SAFE"


def _extract_parameters(request: dict[str, Any], meta: dict[str, Any]) -> list[ParamField]:
    """Extract parameters from Postman path variables, query params, JSON body, or metadata."""
    explicit_params = meta.get("parameters")
    if isinstance(explicit_params, list):
        return [ParamField.model_validate(p) for p in explicit_params]

    params: dict[str, ParamField] = {}
    url = request.get("url", {})
    if isinstance(url, dict):
        for var in url.get("variable", []) or []:
            key = var.get("key")
            if key:
                params[key] = ParamField(
                    name=_slugify(key),
                    type="string",
                    required=True,
                    description=var.get("description") or f"Path parameter {key}",
                    example=var.get("value"),
                )
        for q in url.get("query", []) or []:
            key = q.get("key")
            if key and not q.get("disabled"):
                params[key] = ParamField(
                    name=_slugify(key),
                    type=_infer_param_type(q.get("value", "")),
                    required=False,
                    description=q.get("description") or f"Query parameter {key}",
                    example=q.get("value"),
                )

    body = request.get("body", {})
    if isinstance(body, dict) and body.get("mode") == "raw" and body.get("raw"):
        try:
            raw_json = json.loads(body["raw"])
            if isinstance(raw_json, dict):
                for k, v in raw_json.items():
                    slug_k = _slugify(k)
                    if slug_k not in params:
                        params[slug_k] = ParamField(
                            name=slug_k,
                            type=_infer_param_type(v),
                            required=True,
                            description=f"JSON body field '{k}'",
                            example=v,
                        )
        except json.JSONDecodeError:
            pass

    return list(params.values())


def parse_postman_collection(
    collection_path: Path | str,
    service: str = "paypal",
) -> list[ToolSpec]:
    """Parse a Postman Collection v2.1 JSON file into ToolSpec objects."""
    path = Path(collection_path)
    data = json.loads(path.read_text(encoding="utf-8"))

    tools: list[ToolSpec] = []
    seen_ids: set[str] = set()

    def walk(items: list[dict[str, Any]], folder_chain: list[str]) -> None:
        for item in items:
            if "item" in item and isinstance(item["item"], list):
                folder_name = _slugify(item.get("name", "general"))
                walk(item["item"], [*folder_chain, folder_name])
                continue

            req = item.get("request")
            if not isinstance(req, dict):
                continue

            meta = item.get("x_toolmesh", {}) or {}
            domain_suffix = folder_chain[-1] if folder_chain else "general"
            domain = meta.get("domain") or f"{service}.{domain_suffix}"

            raw_id = meta.get("tool_id") or _slugify(item.get("name", "endpoint"))
            tool_id = raw_id
            idx = 2
            while tool_id in seen_ids:
                tool_id = f"{raw_id}_{idx}"
                idx += 1
            seen_ids.add(tool_id)

            method = str(req.get("method", "GET")).upper()
            if method not in ("GET", "POST", "PUT", "PATCH", "DELETE"):
                method = "GET"

            url = req.get("url", {})
            if isinstance(url, dict):
                path_parts = url.get("path") or []
                endpoint = "/" + "/".join(str(p) for p in path_parts)
                if endpoint == "/":
                    endpoint = url.get("raw", "/")
            else:
                endpoint = str(url)

            description = (
                meta.get("description")
                or req.get("description")
                or item.get("description")
                or f"{method} {endpoint} ({item.get('name', tool_id)})"
            )

            spec = ToolSpec(
                tool_id=tool_id,
                display_name=item.get("name", tool_id),
                service=service,
                domain=domain,
                http_method=method,  # type: ignore[arg-type]
                endpoint=endpoint,
                description=description.strip(),
                parameters=_extract_parameters(req, meta),
                risk_tier=_infer_risk_tier(method, tool_id, meta),
                latency_tier=meta.get("latency_tier", "fast"),
                dependencies=list(meta.get("dependencies", [])),
                tags=list(meta.get("tags", [service, domain_suffix, method.lower()])),
                examples=list(meta.get("examples", [])),
            )
            tools.append(spec)

    walk(data.get("item", []), [])
    return tools
