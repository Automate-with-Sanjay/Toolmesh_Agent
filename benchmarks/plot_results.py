"""Generates publication-grade Matplotlib charts from benchmark_summary.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCH_DIR / "results"


def generate_charts() -> list[Path]:
    summary_path = RESULTS_DIR / "benchmark_summary.json"
    data = json.loads(summary_path.read_text(encoding="utf-8"))

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.8,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
        }
    )

    scales = [str(r["n_tools"]) for r in data]
    x = np.arange(len(scales))
    saved: list[Path] = []

    # 1. Token Scaling Chart (O(N) vs O(1))
    fig, ax = plt.subplots(figsize=(7.2, 4.3), dpi=220)
    flat_toks = [r["flat_prompt_tokens"] for r in data]
    tm_toks = [r["toolmesh_hydrated_tokens_avg"] for r in data]

    w = 0.36
    b1 = ax.bar(x - w / 2, flat_toks, width=w, color="#ef4444", label="Flat bind_tools(all_N) — O(N)")
    b2 = ax.bar(x + w / 2, tm_toks, width=w, color="#0ea5e9", label="ToolMesh JIT Hydration (K=6) — O(1)")

    ax.set_yscale("log")
    ax.set_ylim(400, 600_000)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s} Tools" for s in scales], fontsize=10)
    ax.set_ylabel("Schema Tokens per Turn (Log Scale)", fontsize=10)
    ax.set_title("Prompt Schema Token Footprint: Flat Binding vs. ToolMesh O(1) Budget", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.6)
    ax.legend(frameon=True, facecolor="white", loc="upper left", fontsize=8.8)

    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h * 1.15, f"{int(h):,}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#b91c1c")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h * 1.15, f"{int(h):,}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0369a1")

    fig.tight_layout()
    p1 = RESULTS_DIR / "token_scaling.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1)

    # 2. Top-1 Precision & Full-Chain Recall Comparison
    fig, ax = plt.subplots(figsize=(7.2, 4.3), dpi=220)
    dense_top1 = [r["dense_only_top1_precision"] for r in data]
    tm_top1 = [r["toolmesh_top1_precision"] for r in data]
    dense_chain = [r["dense_chain_recall"] for r in data]
    tm_chain = [r["toolmesh_chain_recall"] for r in data]

    w4 = 0.2
    bars = [
        ax.bar(x - 1.5 * w4, dense_top1, width=w4, color="#94a3b8", label="Dense-Only Top-1 Precision"),
        ax.bar(x - 0.5 * w4, tm_top1, width=w4, color="#3b82f6", label="ToolMesh Top-1 Precision"),
        ax.bar(x + 0.5 * w4, dense_chain, width=w4, color="#cbd5e1", label="Dense-Only Chain Recall@6"),
        ax.bar(x + 1.5 * w4, tm_chain, width=w4, color="#10b981", label="ToolMesh Chain Recall@6"),
    ]

    ax.set_ylim(0, 125)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s} Tools" for s in scales], fontsize=10)
    ax.set_ylabel("Accuracy / Recall (%)", fontsize=10)
    ax.set_title("Tool Ranking Precision & Multi-Step Chain Recall (55 -> 1,000 Tools)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.6)
    ax.legend(frameon=True, facecolor="white", loc="upper right", ncol=2, fontsize=8.0)

    for grp in bars:
        for bar in grp:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    fig.tight_layout()
    p2 = RESULTS_DIR / "accuracy_recall_comparison.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(p2)

    # 3. Retrieval Latency
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=220)
    tm_lat = [r["toolmesh_latency_ms_avg"] for r in data]
    dense_lat = [r["dense_latency_ms_avg"] for r in data]

    ax.plot(x, tm_lat, marker="o", linewidth=2.4, color="#6366f1", label="ToolMesh 3-Stage Funnel (ms)")
    ax.plot(x, dense_lat, marker="s", linewidth=2.0, linestyle="--", color="#64748b", label="Dense-Only FAISS (ms)")
    ax.set_ylim(0, max(max(tm_lat) * 1.35, 25))
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s} Tools" for s in scales], fontsize=10)
    ax.set_ylabel("Mean Retrieval Latency (ms)", fontsize=10)
    ax.set_title("Steady-State Tool Discovery Latency (55 to 1,000 Tools)", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.6)
    ax.legend(frameon=True, facecolor="white", loc="upper left")

    for xi, yi in zip(x, tm_lat):
        ax.text(xi, yi + 0.8, f"{yi:.1f} ms", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#4338ca")

    fig.tight_layout()
    p3 = RESULTS_DIR / "latency_breakdown.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(p3)

    return saved


if __name__ == "__main__":
    paths = generate_charts()
    print("Generated charts:", [str(p) for p in paths])
