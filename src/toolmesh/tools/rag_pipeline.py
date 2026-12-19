"""Hybrid FAISS + BM25 Knowledge Base RAG Pipeline for product docs and policies."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from langchain_core.embeddings import Embeddings
from pydantic import BaseModel
from rank_bm25 import BM25Okapi

from toolmesh.llm.factory import tokenize_for_search


class KBChunk(BaseModel):
    """Single indexed knowledge base section."""

    chunk_id: str
    doc_title: str
    section: str
    source_file: str
    content: str


class KnowledgeBaseRAG:
    """Indexes markdown knowledge base files into FAISS + BM25 with RRF retrieval."""

    def __init__(self, kb_dir: Path | str, embeddings: Embeddings, rrf_k: int = 60) -> None:
        self.kb_dir = Path(kb_dir)
        self.embeddings = embeddings
        self.rrf_k = rrf_k
        self.chunks: list[KBChunk] = self._load_chunks()

        docs = [f"{c.doc_title} | {c.section} | {c.content}" for c in self.chunks]
        if docs:
            vecs = np.array(self.embeddings.embed_documents(docs), dtype=np.float32)
            faiss.normalize_L2(vecs)
            self._index = faiss.IndexFlatIP(vecs.shape[1])
            self._index.add(vecs)
            tokenized = [tokenize_for_search(d) for d in docs]
            self._bm25 = BM25Okapi(tokenized)
        else:
            self._index = None
            self._bm25 = None

    def _load_chunks(self) -> list[KBChunk]:
        chunks: list[KBChunk] = []
        if not self.kb_dir.exists():
            return chunks

        for md_path in sorted(self.kb_dir.glob("*.md")):
            raw = md_path.read_text(encoding="utf-8")
            lines = raw.splitlines()
            doc_title = md_path.stem.replace("_", " ").title()
            for ln in lines:
                if ln.startswith("# "):
                    doc_title = ln[2:].strip()
                    break

            sections = re.split(r"(?m)^##\s+", raw)
            for idx, sec in enumerate(sections):
                text = sec.strip()
                if not text:
                    continue
                sec_lines = text.splitlines()
                if idx == 0 and text.startswith("# "):
                    section_name = "Overview"
                    body = "\n".join(sec_lines[1:]).strip()
                else:
                    section_name = sec_lines[0].strip()
                    body = "\n".join(sec_lines[1:]).strip()
                if not body:
                    body = text
                chunks.append(
                    KBChunk(
                        chunk_id=f"{md_path.stem}#{idx}",
                        doc_title=doc_title,
                        section=section_name,
                        source_file=md_path.name,
                        content=body,
                    )
                )
        return chunks

    def search(self, query: str, top_k: int = 4) -> dict[str, Any]:
        """Search documentation chunks and return ranked excerpts with citations."""
        if not self.chunks or self._index is None:
            return {"query": query, "results": [], "total_chunks": 0}

        k = min(top_k, len(self.chunks))
        q_vec = np.array([self.embeddings.embed_query(query)], dtype=np.float32)
        faiss.normalize_L2(q_vec)
        d_scores, d_indices = self._index.search(q_vec, len(self.chunks))

        dense_rank: dict[int, int] = {}
        dense_score: dict[int, float] = {}
        for rank, idx in enumerate(d_indices[0], start=1):
            if idx >= 0:
                dense_rank[int(idx)] = rank
                dense_score[int(idx)] = float(d_scores[0][rank - 1])

        q_tokens = tokenize_for_search(query)
        bm25_raw = (
            self._bm25.get_scores(q_tokens)
            if (self._bm25 is not None and q_tokens)
            else np.zeros(len(self.chunks))
        )
        bm25_order = np.argsort(-bm25_raw)
        sparse_rank: dict[int, int] = {int(idx): r for r, idx in enumerate(bm25_order, start=1) if bm25_raw[idx] > 0}

        fused: list[tuple[float, int]] = []
        for idx in range(len(self.chunks)):
            score = 0.0
            if idx in dense_rank:
                score += 0.55 / (self.rrf_k + dense_rank[idx])
            if idx in sparse_rank:
                score += 0.45 / (self.rrf_k + sparse_rank[idx])
            fused.append((score, idx))

        fused.sort(key=lambda pair: pair[0], reverse=True)
        results: list[dict[str, Any]] = []
        for score, idx in fused[:k]:
            chunk = self.chunks[idx]
            results.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "doc_title": chunk.doc_title,
                    "section": chunk.section,
                    "source_file": chunk.source_file,
                    "score": round(score * 100.0, 2),
                    "dense_similarity": round(dense_score.get(idx, 0.0), 4),
                    "excerpt": chunk.content,
                }
            )

        return {
            "query": query,
            "total_chunks_indexed": len(self.chunks),
            "results": results,
        }
