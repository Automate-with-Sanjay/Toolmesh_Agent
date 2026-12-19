"""LLM and embedding provider factory (Gemini -> Ollama -> Simulated fallback)."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any

import httpx
import numpy as np
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from toolmesh.config import Settings
from toolmesh.llm.simulated import SimulatedToolCallingLLM

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_for_search(text: str) -> list[str]:
    """Split snake_case, camelCase, and punctuation into clean lowercase tokens."""
    expanded = re.sub(r"([a-z])([A-Z])", r"\1 \2", text.replace("_", " ").replace("-", " "))
    return _TOKEN_RE.findall(expanded.lower())


class LocalHashEmbeddings(Embeddings):
    """Fast, zero-download deterministic dense embeddings via multi-scale hashed n-grams.

    Projects word tokens, bigrams, stems (first 5 chars), and char 4-grams into
    L2-normalized 512-dimensional float32 vectors suitable for FAISS IndexFlatIP.
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize_for_search(text)
        if not tokens:
            return vec.tolist()

        features: list[tuple[str, float]] = []
        for i, tok in enumerate(tokens):
            features.append((f"w:{tok}", 2.0))
            if len(tok) >= 5:
                features.append((f"stem:{tok[:5]}", 1.2))
            if i + 1 < len(tokens):
                features.append((f"bi:{tok}_{tokens[i + 1]}", 1.5))
            if len(tok) >= 4:
                for j in range(len(tok) - 3):
                    features.append((f"c4:{tok[j:j + 4]}", 0.5))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            h = int.from_bytes(digest, "little")
            idx = h % self.dim
            sign = 1.0 if ((h >> 63) & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = float(math.sqrt(float(np.dot(vec, vec))))
        if norm > 0.0:
            vec /= norm
        return vec.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


def _ollama_is_reachable(base_url: str, timeout: float = 1.2) -> bool:
    try:
        resp = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout)
        return resp.status_code == 200
    except Exception:
        return False


def get_embeddings(settings: Settings, use_remote: bool = False) -> Embeddings:
    """Return remote Gemini embeddings if explicitly enabled and keyed, else LocalHashEmbeddings."""
    if use_remote and settings.google_api_key:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model=settings.gemini_embedding_model,
            google_api_key=settings.google_api_key,
        )
    return LocalHashEmbeddings(dim=512)


def get_llm(settings: Settings, provider_override: str | None = None) -> tuple[BaseChatModel, str]:
    """Instantiate the configured LLM with graceful Gemini -> Ollama -> Simulated resolution."""
    choice = (provider_override or settings.llm_provider).lower()

    if choice == "gemini":
        if not settings.google_api_key:
            raise RuntimeError("GOOGLE_API_KEY is not set for provider='gemini'.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        llm = ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.google_api_key,
            temperature=0.0,
        )
        return llm, f"gemini:{settings.gemini_model}"

    if choice == "ollama":
        if not _ollama_is_reachable(settings.ollama_base_url):
            raise RuntimeError(
                f"Ollama daemon not reachable at {settings.ollama_base_url}. "
                "Start Ollama or switch provider to 'gemini' or 'simulated'."
            )
        from langchain_ollama import ChatOllama

        llm = ChatOllama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=0.0,
        )
        return llm, f"ollama:{settings.ollama_model}"

    if choice == "simulated":
        return SimulatedToolCallingLLM(), "simulated:deterministic"

    # Auto mode: Gemini -> Ollama -> Simulated
    if settings.google_api_key:
        from langchain_google_genai import ChatGoogleGenerativeAI

        llm = ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.google_api_key,
            temperature=0.0,
        )
        return llm, f"gemini:{settings.gemini_model}"

    if _ollama_is_reachable(settings.ollama_base_url):
        from langchain_ollama import ChatOllama

        llm = ChatOllama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=0.0,
        )
        return llm, f"ollama:{settings.ollama_model}"

    return SimulatedToolCallingLLM(), "simulated:deterministic"
