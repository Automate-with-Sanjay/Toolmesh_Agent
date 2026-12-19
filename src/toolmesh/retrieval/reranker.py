"""Lightweight lexical + intent reranker for Stage 2 tool candidates."""

from __future__ import annotations

from typing import TYPE_CHECKING

from toolmesh.llm.factory import tokenize_for_search

if TYPE_CHECKING:
    from .hybrid_retriever import ScoredTool


_ACTION_VERBS = {
    "send",
    "create",
    "draft",
    "list",
    "get",
    "lookup",
    "search",
    "refund",
    "cancel",
    "void",
    "capture",
    "authorize",
    "export",
    "escalate",
    "appeal",
    "verify",
    "validate",
    "update",
    "activate",
    "suspend",
    "record",
    "generate",
}


def rerank_candidates(
    query: str,
    candidates: list["ScoredTool"],
    default_service: str = "paypal",
) -> list["ScoredTool"]:
    """Apply fine-grained verb alignment, exact phrase, and service tie-break reranking."""
    q_tokens = set(tokenize_for_search(query))
    q_low = query.lower()
    q_verbs = q_tokens & _ACTION_VERBS

    explicit_services = {c.spec.service for c in candidates if c.spec.service.replace("_", " ") in q_low or c.spec.service in q_low}

    reranked: list["ScoredTool"] = []
    for cand in candidates:
        spec = cand.spec
        tool_tokens = set(tokenize_for_search(f"{spec.tool_id} {spec.display_name}"))
        tag_tokens = set(tokenize_for_search(" ".join(spec.tags)))

        # Verb match bonus
        verb_bonus = 0.012 * len(q_verbs & tool_tokens)

        # Exact example/phrase match bonus
        phrase_bonus = 0.0
        for ex in spec.examples:
            ex_tokens = set(tokenize_for_search(ex))
            overlap = len(q_tokens & ex_tokens)
            if overlap >= 3:
                phrase_bonus = max(phrase_bonus, 0.008 * min(overlap, 6))

        # Tag alignment
        tag_bonus = 0.004 * len(q_tokens & tag_tokens)

        # Service preference when user hasn't specified a competing platform
        svc_bonus = 0.0
        if spec.service in explicit_services:
            svc_bonus = 0.020
        elif not explicit_services and spec.service == default_service:
            svc_bonus = 0.008

        final = cand.rrf_score + verb_bonus + phrase_bonus + tag_bonus + svc_bonus
        reranked.append(
            cand.model_copy(
                update={
                    "final_score": round(final, 6),
                }
            )
        )

    reranked.sort(key=lambda c: c.final_score, reverse=True)
    return reranked
