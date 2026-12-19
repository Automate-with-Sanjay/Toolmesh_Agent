"""Empirical benchmark harness comparing Flat Binding vs Dense-Only RAG vs ToolMesh across 55/500/1000 tools."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from toolmesh.config import POSTMAN_COLLECTION_PATH
from toolmesh.llm.factory import LocalHashEmbeddings
from toolmesh.registry.scale_generator import generate_enterprise_catalog
from toolmesh.registry.store import ToolRegistry
from toolmesh.retrieval.hybrid_retriever import HybridToolRetriever

BENCH_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCH_DIR / "results"


def _evaluate_scale(n_tools: int, dataset: list[dict[str, Any]], top_k: int = 6) -> dict[str, Any]:
    tools = generate_enterprise_catalog(POSTMAN_COLLECTION_PATH, target_total=n_tools)
    registry = ToolRegistry(tools)
    embeddings = LocalHashEmbeddings()
    retriever = HybridToolRetriever(registry=registry, embeddings=embeddings)

    # Warmup pass to eliminate first-query JIT/cache jitter
    for warm_q in ("Send an invoice for $50 to alice@example.com", "What was my total sales volume last month?"):
        retriever.retrieve(warm_q, top_k=top_k)
        retriever.retrieve_dense_only(warm_q, top_k=top_k)

    applicable = [row for row in dataset if row["min_scale"] <= n_tools]
    flat_tokens = registry.total_flat_prompt_tokens()

    dense_hits = 0
    dense_top1 = 0
    dense_chain = 0
    toolmesh_hits = 0
    toolmesh_top1 = 0
    toolmesh_chain = 0
    dense_latencies: list[float] = []
    toolmesh_latencies: list[float] = []
    toolmesh_tokens: list[int] = []

    for case in applicable:
        q = case["query"]
        expected = set(case["expected_tools"])
        is_multi = case.get("category") == "multi_step_paypal" and len(expected) > 1

        # 1. Dense-only baseline
        d_res = retriever.retrieve_dense_only(q, top_k=top_k)
        d_ids = [t.tool_id for t in d_res.hydrated_tools]
        d_set = set(d_ids)
        if expected & d_set:
            dense_hits += 1
        if d_ids and d_ids[0] in expected:
            dense_top1 += 1
        if (expected <= d_set) if is_multi else bool(expected & d_set):
            dense_chain += 1
        dense_latencies.append(d_res.latency_ms)

        # 2. Full ToolMesh 3-stage pipeline
        tm_res = retriever.retrieve(q, top_k=top_k, top_m_domains=3)
        tm_ids = [t.tool_id for t in tm_res.hydrated_tools]
        tm_set = set(tm_ids)
        if expected & tm_set:
            toolmesh_hits += 1
        if tm_ids and tm_ids[0] in expected:
            toolmesh_top1 += 1
        if (expected <= tm_set) if is_multi else bool(expected & tm_set):
            toolmesh_chain += 1
        toolmesh_latencies.append(tm_res.latency_ms)
        toolmesh_tokens.append(tm_res.hydrated_prompt_tokens)

    total_q = len(applicable)
    avg_hyd_tok = round(sum(toolmesh_tokens) / max(1, total_q), 1)
    token_reduction_pct = round(((flat_tokens - avg_hyd_tok) / flat_tokens) * 100.0, 2)

    return {
        "n_tools": n_tools,
        "num_queries": total_q,
        "top_k": top_k,
        "flat_prompt_tokens": flat_tokens,
        "toolmesh_hydrated_tokens_avg": avg_hyd_tok,
        "token_reduction_pct": token_reduction_pct,
        "dense_only_recall_at_k": round(dense_hits / max(1, total_q) * 100.0, 2),
        "toolmesh_recall_at_k": round(toolmesh_hits / max(1, total_q) * 100.0, 2),
        "dense_only_top1_precision": round(dense_top1 / max(1, total_q) * 100.0, 2),
        "toolmesh_top1_precision": round(toolmesh_top1 / max(1, total_q) * 100.0, 2),
        "dense_chain_recall": round(dense_chain / max(1, total_q) * 100.0, 2),
        "toolmesh_chain_recall": round(toolmesh_chain / max(1, total_q) * 100.0, 2),
        "dense_latency_ms_avg": round(sum(dense_latencies) / max(1, total_q), 2),
        "toolmesh_latency_ms_avg": round(sum(toolmesh_latencies) / max(1, total_q), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ToolMesh scalability benchmarks.")
    parser.add_argument("--scales", nargs="+", type=int, default=[55, 500, 1000])
    parser.add_argument("--top-k", type=int, default=6)
    args = parser.parse_args()

    dataset = json.loads((BENCH_DIR / "eval_dataset.json").read_text(encoding="utf-8"))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    summary = [_evaluate_scale(n, dataset, top_k=args.top_k) for n in args.scales]
    out_path = RESULTS_DIR / "benchmark_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Saved benchmark results -> {out_path}")
    for row in summary:
        print(
            f"[N={row['n_tools']:>4}] Flat={row['flat_prompt_tokens']:>6} tok | "
            f"ToolMesh={row['toolmesh_hydrated_tokens_avg']:>6} tok (-{row['token_reduction_pct']}%) | "
            f"Top1: Dense={row['dense_only_top1_precision']}% vs ToolMesh={row['toolmesh_top1_precision']}% | "
            f"ChainRecall: Dense={row['dense_chain_recall']}% vs ToolMesh={row['toolmesh_chain_recall']}% | "
            f"Latency={row['toolmesh_latency_ms_avg']} ms"
        )


if __name__ == "__main__":
    main()
