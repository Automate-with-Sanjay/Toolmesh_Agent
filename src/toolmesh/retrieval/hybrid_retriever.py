"""Stage 2 Hybrid Dense (FAISS) + Sparse (BM25) + RRF Tool Retriever with Dependency Expansion."""

from __future__ import annotations

import time
import faiss
import numpy as np
from langchain_core.embeddings import Embeddings
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from toolmesh.llm.factory import tokenize_for_search
from toolmesh.registry.models import ToolSpec
from toolmesh.registry.store import ToolRegistry
from .domain_router import DomainPrediction, DomainRouter
from .reranker import rerank_candidates


class ScoredTool(BaseModel):
    """Tool candidate annotated with per-stage retrieval scores."""

    spec: ToolSpec
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    final_score: float = 0.0
    domain_matched: bool = False
    added_as_dependency: bool = False


class RetrievalResult(BaseModel):
    """Complete output of the 3-stage ToolMesh retrieval funnel."""

    query: str
    total_catalog_tools: int
    predicted_domains: list[DomainPrediction] = Field(default_factory=list)
    candidates: list[ScoredTool] = Field(default_factory=list)
    hydrated_tools: list[ToolSpec] = Field(default_factory=list)
    latency_ms: float = 0.0
    flat_prompt_tokens: int = 0
    hydrated_prompt_tokens: int = 0


class HybridToolRetriever:
    """Indexes N tools in FAISS + BM25 and retrieves Top-K with O(1) prompt footprint."""

    def __init__(
        self,
        registry: ToolRegistry,
        embeddings: Embeddings,
        rrf_k: int = 60,
        default_service: str = "paypal",
    ) -> None:
        self.registry = registry
        self.embeddings = embeddings
        self.rrf_k = rrf_k
        self.default_service = default_service

        self._specs: list[ToolSpec] = registry.all_tools()
        self._id_to_idx: dict[str, int] = {t.tool_id: i for i, t in enumerate(self._specs)}

        cards = [t.to_retrieval_card() for t in self._specs]
        vecs = np.array(self.embeddings.embed_documents(cards), dtype=np.float32)
        faiss.normalize_L2(vecs)
        self._dim = vecs.shape[1]
        self._faiss = faiss.IndexFlatIP(self._dim)
        if len(vecs) > 0:
            self._faiss.add(vecs)

        tokenized = [tokenize_for_search(c) for c in cards]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None
        self.domain_router = DomainRouter(registry, embeddings, default_service=default_service)

    def retrieve(
        self,
        query: str,
        top_k: int = 6,
        top_m_domains: int = 3,
        domain_override: str | None = None,
        use_domain_filter: bool = True,
    ) -> RetrievalResult:
        """Execute Stage 1 Domain Routing -> Stage 2 Hybrid RRF -> Rerank -> Dependency Expansion."""
        t0 = time.perf_counter()
        n_tools = len(self._specs)
        if n_tools == 0:
            return RetrievalResult(query=query, total_catalog_tools=0)

        # Stage 1: Domain routing
        if domain_override:
            predicted = [
                DomainPrediction(
                    domain=domain_override,
                    service=domain_override.split(".")[0],
                    score=1.0,
                    matched_terms=[],
                )
            ]
        else:
            predicted = self.domain_router.route(query, top_m=top_m_domains)
        allowed_domains = {p.domain for p in predicted}

        # Stage 2a: Dense FAISS search (fetch top pool)
        pool_size = min(n_tools, max(30, top_k * 6))
        q_vec = np.array([self.embeddings.embed_query(query)], dtype=np.float32)
        faiss.normalize_L2(q_vec)
        d_scores, d_indices = self._faiss.search(q_vec, pool_size)

        dense_rank: dict[int, int] = {}
        dense_score_map: dict[int, float] = {}
        for rank, idx in enumerate(d_indices[0], start=1):
            if idx >= 0:
                dense_rank[int(idx)] = rank
                dense_score_map[int(idx)] = float(d_scores[0][rank - 1])

        # Stage 2b: Sparse BM25 search
        q_tokens = tokenize_for_search(query)
        bm25_raw = (
            self._bm25.get_scores(q_tokens)
            if (self._bm25 is not None and q_tokens)
            else np.zeros(n_tools, dtype=np.float32)
        )
        bm25_order = np.argsort(-bm25_raw)[:pool_size]
        sparse_rank: dict[int, int] = {int(idx): rank for rank, idx in enumerate(bm25_order, start=1) if bm25_raw[idx] > 0}

        # Stage 2c: RRF Fusion across union of dense + sparse + predicted-domain tools
        candidate_indices = set(dense_rank.keys()) | set(sparse_rank.keys())
        if use_domain_filter:
            for dom in allowed_domains:
                for spec in self.registry.tools_in_domain(dom):
                    candidate_indices.add(self._id_to_idx[spec.tool_id])

        scored: list[ScoredTool] = []
        for idx in candidate_indices:
            spec = self._specs[idx]
            in_domain = spec.domain in allowed_domains
            r_d = dense_rank.get(idx)
            r_s = sparse_rank.get(idx)

            rrf = 0.0
            if r_d is not None:
                rrf += 0.55 / (self.rrf_k + r_d)
            if r_s is not None:
                rrf += 0.45 / (self.rrf_k + r_s)
            if use_domain_filter and in_domain:
                rrf += 0.015

            scored.append(
                ScoredTool(
                    spec=spec,
                    dense_score=round(dense_score_map.get(idx, 0.0), 4),
                    bm25_score=round(float(bm25_raw[idx]), 4),
                    rrf_score=round(rrf, 6),
                    final_score=round(rrf, 6),
                    domain_matched=in_domain,
                )
            )

        # Stage 2d: Rerank
        reranked = rerank_candidates(query, scored, default_service=self.default_service)

        # Stage 3: Dependency expansion within top_k budget
        top_seed_ids = [c.spec.tool_id for c in reranked[:top_k]]
        hydrated = self.registry.expand_dependencies(top_seed_ids, max_total=top_k)
        hydrated_ids = {t.tool_id for t in hydrated}
        seed_set = set(top_seed_ids[: len(hydrated)])

        final_candidates: list[ScoredTool] = []
        cand_map = {c.spec.tool_id: c for c in reranked}
        for spec in hydrated:
            if spec.tool_id in cand_map:
                c = cand_map[spec.tool_id]
                final_candidates.append(
                    c.model_copy(update={"added_as_dependency": spec.tool_id not in seed_set})
                )
            else:
                final_candidates.append(
                    ScoredTool(spec=spec, added_as_dependency=True, domain_matched=spec.domain in allowed_domains)
                )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        flat_tokens = self.registry.total_flat_prompt_tokens()
        hydrated_tokens = sum(t.estimated_schema_tokens() for t in hydrated)

        return RetrievalResult(
            query=query,
            total_catalog_tools=n_tools,
            predicted_domains=predicted,
            candidates=final_candidates,
            hydrated_tools=hydrated,
            latency_ms=latency_ms,
            flat_prompt_tokens=flat_tokens,
            hydrated_prompt_tokens=hydrated_tokens,
        )

    def retrieve_dense_only(self, query: str, top_k: int = 6) -> RetrievalResult:
        """Ablation helper: pure dense vector retrieval without BM25 or domain routing."""
        t0 = time.perf_counter()
        n_tools = len(self._specs)
        q_vec = np.array([self.embeddings.embed_query(query)], dtype=np.float32)
        faiss.normalize_L2(q_vec)
        d_scores, d_indices = self._faiss.search(q_vec, min(top_k, n_tools))

        cands: list[ScoredTool] = []
        hydrated: list[ToolSpec] = []
        for rank, idx in enumerate(d_indices[0]):
            if idx < 0:
                continue
            spec = self._specs[int(idx)]
            hydrated.append(spec)
            cands.append(
                ScoredTool(
                    spec=spec,
                    dense_score=round(float(d_scores[0][rank]), 4),
                    final_score=round(float(d_scores[0][rank]), 4),
                )
            )
        return RetrievalResult(
            query=query,
            total_catalog_tools=n_tools,
            candidates=cands,
            hydrated_tools=hydrated,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            flat_prompt_tokens=self.registry.total_flat_prompt_tokens(),
            hydrated_prompt_tokens=sum(t.estimated_schema_tokens() for t in hydrated),
        )
