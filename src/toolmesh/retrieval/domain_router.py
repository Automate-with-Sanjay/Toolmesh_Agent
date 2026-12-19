"""Stage 1 Hierarchical Domain Router using FAISS + BM25 + service priors."""

from __future__ import annotations

import faiss
import numpy as np
from langchain_core.embeddings import Embeddings
from pydantic import BaseModel
from rank_bm25 import BM25Okapi

from toolmesh.llm.factory import tokenize_for_search
from toolmesh.registry.models import DomainSummary
from toolmesh.registry.store import ToolRegistry


class DomainPrediction(BaseModel):
    """Ranked domain prediction returned by Stage 1 router."""

    domain: str
    service: str
    score: float
    matched_terms: list[str]


class DomainRouter:
    """Routes natural-language queries to the top-M relevant tool domains."""

    def __init__(
        self,
        registry: ToolRegistry,
        embeddings: Embeddings,
        default_service: str = "paypal",
    ) -> None:
        self.registry = registry
        self.embeddings = embeddings
        self.default_service = default_service
        self._summaries: list[DomainSummary] = registry.domain_summaries()

        cards = [s.to_router_card() for s in self._summaries]
        vecs = np.array(self.embeddings.embed_documents(cards), dtype=np.float32)
        faiss.normalize_L2(vecs)
        self._dim = vecs.shape[1]
        self._index = faiss.IndexFlatIP(self._dim)
        if len(vecs) > 0:
            self._index.add(vecs)

        tokenized = [tokenize_for_search(c) for c in cards]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None
        self._card_tokens = [set(toks) for toks in tokenized]

    def route(self, query: str, top_m: int = 3) -> list[DomainPrediction]:
        """Return top-M candidate domains ordered by hybrid score."""
        if not self._summaries:
            return []

        q_vec = np.array([self.embeddings.embed_query(query)], dtype=np.float32)
        faiss.normalize_L2(q_vec)
        k_search = len(self._summaries)
        dense_scores_raw, dense_indices = self._index.search(q_vec, k_search)

        dense_map: dict[int, float] = {}
        for rank_idx, doc_idx in enumerate(dense_indices[0]):
            if doc_idx >= 0:
                dense_map[int(doc_idx)] = float(dense_scores_raw[0][rank_idx])

        q_tokens = tokenize_for_search(query)
        q_tok_set = set(q_tokens)
        bm25_scores = (
            self._bm25.get_scores(q_tokens) if (self._bm25 is not None and q_tokens) else np.zeros(len(self._summaries))
        )
        max_bm25 = float(np.max(bm25_scores)) if len(bm25_scores) and float(np.max(bm25_scores)) > 0 else 1.0

        q_low = query.lower()
        all_services = {s.service for s in self._summaries}
        explicit_services = {svc for svc in all_services if svc.replace("_", " ") in q_low or svc in q_low}

        predictions: list[DomainPrediction] = []
        for idx, summary in enumerate(self._summaries):
            d_score = max(0.0, dense_map.get(idx, 0.0))
            s_score = float(bm25_scores[idx]) / max_bm25

            # Service boost if user explicitly named a service, else slight primary-workspace prior
            svc_boost = 0.0
            if summary.service in explicit_services:
                svc_boost = 0.35
            elif not explicit_services and summary.service == self.default_service:
                svc_boost = 0.08

            # Keyword overlap boost on domain suffix (e.g., "invoicing", "disputes", "reporting")
            domain_suffix = summary.domain.split(".")[-1]
            suffix_tokens = set(tokenize_for_search(domain_suffix))
            matched = sorted(q_tok_set & self._card_tokens[idx])
            overlap_boost = 0.12 if (q_tok_set & suffix_tokens) else 0.0

            combined = 0.45 * d_score + 0.45 * s_score + svc_boost + overlap_boost
            predictions.append(
                DomainPrediction(
                    domain=summary.domain,
                    service=summary.service,
                    score=round(combined, 4),
                    matched_terms=matched[:8],
                )
            )

        predictions.sort(key=lambda p: p.score, reverse=True)
        return predictions[:top_m]
