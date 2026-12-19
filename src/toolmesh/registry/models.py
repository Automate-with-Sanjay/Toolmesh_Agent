"""Pydantic data models for ToolMesh's hierarchical tool registry."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field, create_model

RiskTier = Literal["READ", "WRITE_SAFE", "WRITE_FINANCIAL"]
ParamType = Literal["string", "number", "integer", "boolean", "array", "object"]

_TYPE_MAP: dict[str, Any] = {
    "string": str,
    "number": float,
    "integer": int,
    "boolean": bool,
    "array": list[Any],
    "object": dict[str, Any],
}


class ParamField(BaseModel):
    """Schema specification for a single tool parameter."""

    name: str
    type: ParamType = "string"
    required: bool = False
    description: str = ""
    enum: list[str] | None = None
    default: Any = None
    example: Any = None


class ToolSpec(BaseModel):
    """Canonical specification for any API tool in ToolMesh."""

    tool_id: str = Field(..., pattern=r"^[a-zA-Z0-9_]+$")
    display_name: str
    service: str
    domain: str
    http_method: Literal["GET", "POST", "PUT", "PATCH", "DELETE"] = "GET"
    endpoint: str
    description: str
    parameters: list[ParamField] = Field(default_factory=list)
    risk_tier: RiskTier = "READ"
    latency_tier: Literal["fast", "medium", "slow"] = "fast"
    dependencies: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    examples: list[str] = Field(default_factory=list)

    def to_retrieval_card(self) -> str:
        """Build an enriched text representation for hybrid dense+sparse indexing."""
        param_desc = ", ".join(
            f"{p.name} ({p.type}{'*' if p.required else ''}): {p.description}"
            for p in self.parameters
        )
        examples_str = " | ".join(self.examples)
        tags_str = ", ".join(self.tags)
        return (
            f"Tool: {self.tool_id} | Title: {self.display_name} | "
            f"Service: {self.service} | Domain: {self.domain} | "
            f"Method: {self.http_method} {self.endpoint} | Risk: {self.risk_tier} | "
            f"Description: {self.description} | Parameters: [{param_desc}] | "
            f"Tags: [{tags_str}] | Examples: [{examples_str}]"
        )

    def build_args_model(self) -> type[BaseModel]:
        """Dynamically generate a Pydantic v2 BaseModel for strict parameter validation."""
        fields: dict[str, tuple[Any, Any]] = {}
        for param in self.parameters:
            py_type: Any = _TYPE_MAP.get(param.type, str)
            if param.enum:
                py_type = Literal[tuple(param.enum)]  # type: ignore[valid-type]
            if param.required:
                fields[param.name] = (
                    py_type,
                    Field(..., description=param.description or param.name),
                )
            else:
                fields[param.name] = (
                    py_type | None,
                    Field(default=param.default, description=param.description or param.name),
                )
        return create_model(f"{self.tool_id}_Args", **fields)

    def estimated_schema_tokens(self) -> int:
        """Approximate token footprint if bound directly to an LLM prompt."""
        base = 70 + len(self.description) // 4
        per_param = sum(24 + len(p.description) // 4 for p in self.parameters)
        return base + per_param


class DomainSummary(BaseModel):
    """Domain-level descriptor used by Stage 1 Hierarchical Domain Routing."""

    domain: str
    service: str
    description: str
    tool_count: int = 0
    sample_actions: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)

    def to_router_card(self) -> str:
        """Text card indexed by DomainRouter."""
        return (
            f"Domain: {self.domain} | Service: {self.service} | "
            f"Description: {self.description} | "
            f"Sample Actions: {', '.join(self.sample_actions)} | "
            f"Keywords: {', '.join(self.keywords)}"
        )
