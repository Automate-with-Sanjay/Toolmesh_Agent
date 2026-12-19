"""In-memory ToolRegistry with domain indexing, dependency lookups, and stats."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from .models import DomainSummary, ToolSpec
from .postman_importer import parse_postman_collection
from .scale_generator import generate_enterprise_catalog


class ToolRegistry:
    """Central catalog of ToolSpec definitions with fast domain and ID lookups."""

    def __init__(self, tools: Iterable[ToolSpec]) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self._by_domain: dict[str, list[ToolSpec]] = defaultdict(list)
        self._domain_summaries: dict[str, DomainSummary] = {}

        for spec in tools:
            if spec.tool_id in self._tools:
                raise ValueError(f"Duplicate tool_id in registry: {spec.tool_id}")
            self._tools[spec.tool_id] = spec
            self._by_domain[spec.domain].append(spec)

        self._build_domain_summaries()

    def _build_domain_summaries(self) -> None:
        for domain, items in self._by_domain.items():
            service = items[0].service
            sample_actions = [t.display_name for t in items[:6]]
            keywords: list[str] = []
            seen_kw: set[str] = set()
            for t in items:
                for kw in [t.service, domain.split(".")[-1], *t.tags]:
                    low = kw.lower()
                    if low not in seen_kw:
                        seen_kw.add(low)
                        keywords.append(low)
            desc = (
                f"{service.replace('_', ' ').title()} {domain.split('.')[-1].replace('_', ' ')} "
                f"operations including {', '.join(t.tool_id for t in items[:4])}."
            )
            self._domain_summaries[domain] = DomainSummary(
                domain=domain,
                service=service,
                description=desc,
                tool_count=len(items),
                sample_actions=sample_actions,
                keywords=keywords[:25],
            )

    @classmethod
    def from_postman(cls, postman_path: Path | str, service: str = "paypal") -> "ToolRegistry":
        tools = parse_postman_collection(postman_path, service=service)
        return cls(tools)

    @classmethod
    def from_json_catalog(cls, catalog_path: Path | str) -> "ToolRegistry":
        raw = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
        tools = [ToolSpec.model_validate(item) for item in raw]
        return cls(tools)

    @classmethod
    def from_mode(
        cls,
        mode: str,
        postman_path: Path,
        enterprise_path: Path,
    ) -> "ToolRegistry":
        if mode == "paypal_55":
            return cls.from_postman(postman_path, service="paypal")
        if mode == "enterprise_500":
            if enterprise_path.exists():
                return cls.from_json_catalog(enterprise_path)
            tools = generate_enterprise_catalog(
                postman_path=postman_path,
                target_total=500,
                output_path=enterprise_path,
            )
            return cls(tools)
        raise ValueError(f"Unknown catalog mode: {mode}")

    def __len__(self) -> int:
        return len(self._tools)

    def get(self, tool_id: str) -> ToolSpec | None:
        return self._tools.get(tool_id)

    def all_tools(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def domains(self) -> list[str]:
        return sorted(self._by_domain.keys())

    def domain_summaries(self) -> list[DomainSummary]:
        return [self._domain_summaries[d] for d in self.domains()]

    def tools_in_domain(self, domain: str) -> list[ToolSpec]:
        return list(self._by_domain.get(domain, []))

    def expand_dependencies(self, tool_ids: list[str], max_total: int) -> list[ToolSpec]:
        """Include prerequisite tools for top candidates while preserving primary rank order."""
        # Collect dependencies of the top-2 ranked hits first so we reserve slots for them
        required_deps: list[str] = []
        for tid in tool_ids[:2]:
            spec = self._tools.get(tid)
            if spec:
                for dep in spec.dependencies:
                    if dep in self._tools and dep not in required_deps:
                        required_deps.append(dep)

        ordered: list[str] = []
        seen: set[str] = set()
        reserved = min(len(required_deps), max(0, max_total - 1))

        # 1. Preserve top-ranked tools first, leaving room for required dependencies
        for tid in tool_ids:
            if tid in self._tools and tid not in seen:
                if len(ordered) < max_total - reserved or tid in required_deps:
                    seen.add(tid)
                    ordered.append(tid)

        # 2. Append any missing prerequisite dependencies
        for dep in required_deps:
            if dep not in seen and len(ordered) < max_total:
                seen.add(dep)
                ordered.append(dep)

        # 3. Backfill any remaining slots from original ranked candidates
        for tid in tool_ids:
            if tid in self._tools and tid not in seen and len(ordered) < max_total:
                seen.add(tid)
                ordered.append(tid)

        return [self._tools[tid] for tid in ordered]

    def search_capabilities(self, query: str, limit: int = 12) -> list[ToolSpec]:
        """Lexical capability search used by System Search Tool."""
        terms = [t.strip().lower() for t in query.split() if len(t.strip()) > 1]
        scored: list[tuple[int, ToolSpec]] = []
        for spec in self._tools.values():
            haystack = (
                f"{spec.tool_id} {spec.display_name} {spec.domain} "
                f"{spec.description} {' '.join(spec.tags)}"
            ).lower()
            if not terms:
                scored.append((1, spec))
                continue
            score = sum(3 if term in spec.tool_id else 2 if term in spec.domain else 1 for term in terms if term in haystack)
            if score > 0:
                scored.append((score, spec))
        scored.sort(key=lambda pair: (-pair[0], pair[1].tool_id))
        return [spec for _, spec in scored[:limit]]

    def total_flat_prompt_tokens(self) -> int:
        """Estimated schema tokens if all tools were bound directly."""
        return sum(t.estimated_schema_tokens() for t in self._tools.values())

    def stats(self) -> dict:
        services: dict[str, int] = defaultdict(int)
        risks: dict[str, int] = defaultdict(int)
        for t in self._tools.values():
            services[t.service] += 1
            risks[t.risk_tier] += 1
        return {
            "total_tools": len(self._tools),
            "domain_count": len(self._by_domain),
            "services": dict(services),
            "risk_tiers": dict(risks),
            "estimated_flat_prompt_tokens": self.total_flat_prompt_tokens(),
        }
