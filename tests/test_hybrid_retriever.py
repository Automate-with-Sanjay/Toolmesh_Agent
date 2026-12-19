"""Tests for Hierarchical Domain Routing and Hybrid FAISS+BM25 Retrieval."""

from toolmesh.config import ENTERPRISE_CATALOG_PATH, POSTMAN_COLLECTION_PATH
from toolmesh.llm.factory import LocalHashEmbeddings
from toolmesh.registry.store import ToolRegistry
from toolmesh.retrieval.hybrid_retriever import HybridToolRetriever


def test_hybrid_retriever_paypal_55_and_dependency_expansion() -> None:
    reg = ToolRegistry.from_postman(POSTMAN_COLLECTION_PATH, service="paypal")
    retriever = HybridToolRetriever(reg, LocalHashEmbeddings())

    res = retriever.retrieve("Send an invoice for $50 to alice@example.com", top_k=6)
    hydrated_ids = [t.tool_id for t in res.hydrated_tools]
    assert "send_invoice" in hydrated_ids
    assert "create_draft_invoice" in hydrated_ids
    assert res.hydrated_prompt_tokens < res.flat_prompt_tokens

    sales_res = retriever.retrieve("What was my total sales volume last month?", top_k=6)
    assert "get_sales_summary" in [t.tool_id for t in sales_res.hydrated_tools]

    disp_res = retriever.retrieve("Is there a dispute open from user_123?", top_k=6)
    assert "list_disputes" in [t.tool_id for t in disp_res.hydrated_tools]


def test_hybrid_retriever_maintains_constant_budget_at_500_tools() -> None:
    reg = ToolRegistry.from_mode("enterprise_500", POSTMAN_COLLECTION_PATH, ENTERPRISE_CATALOG_PATH)
    retriever = HybridToolRetriever(reg, LocalHashEmbeddings())

    res = retriever.retrieve("Is there a dispute open from user_123?", top_k=6)
    assert len(res.hydrated_tools) == 6
    assert "list_disputes" in [t.tool_id for t in res.hydrated_tools]
    # Prompt schema token reduction should exceed 95% at 500 tools
    reduction = (res.flat_prompt_tokens - res.hydrated_prompt_tokens) / res.flat_prompt_tokens
    assert reduction > 0.95

    # Cross-service discrimination test
    prism_res = retriever.retrieve("Compute Datazoic Prism portfolio exposure alpha signal", top_k=6)
    assert any(t.service == "datazoic_prism" for t in prism_res.hydrated_tools)
