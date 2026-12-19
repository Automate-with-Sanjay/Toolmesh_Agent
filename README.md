# ToolMesh: Scalable Agentic Architecture for 50–500+ Tools

**ToolMesh** is a production-grade LangGraph agentic architecture built to solve tool-selection degradation when scaling from **55 PayPal Postman APIs** to **500–1,000+ multi-service enterprise tools**.

Rather than binding all $N$ tool schemas directly into the LLM prompt ($O(N)$ token bloat and attention collapse), ToolMesh keeps the active planner budget constant ($O(1)$, **3 pinned meta-tools + Top-$K$ JIT-hydrated domain tools**) via a **3-Stage Retrieval Funnel**:

1. **Stage 1 — Hierarchical Domain Router**: Classifies queries into top-$M$ service/domain namespaces (`paypal.invoicing`, `paypal.disputes`, `paypal.reporting`, `stripe.*`, `salesforce_crm.*`, `datazoic_prism.*`, etc.).
2. **Stage 2 — Hybrid Dense (FAISS) + Sparse (BM25) + RRF + Reranking**: Combines semantic intent matching with exact API/entity keyword precision and expands prerequisite dependency edges (`create_draft_invoice` $\to$ `send_invoice`).
3. **Stage 3 — JIT Schema Hydration & Stateful LangGraph Execution**: Compiles Pydantic v2 schemas only for Top-$K$ tools, enforces **Human-in-the-Loop (HITL)** confirmation on `WRITE_FINANCIAL` mutations, offloads large JSON responses to a **Blackboard ArtifactStore**, and persists checkpoints & audit traces in SQLite + LangSmith.

---

## First-Class Mandatory Features
- **`rag_pipeline_search`**: Hybrid FAISS + BM25 knowledge base tool querying curated PayPal & FinTech guides (invoicing lifecycle, dispute SLAs, error recovery, compliance) with structured citations.
- **`system_search`**: Introspection tool querying the live tool registry (`"What tools are available for managing invoices?"`), request audit logs (`"What's the status of my last request?"`), and system health.
- **`discover_tools`**: Dynamic escape hatch allowing mid-trajectory schema hydration across unforeseen domains.

---

## Quickstart

### 1. Install
```bash
uv venv .venv
.venv\Scripts\activate      # Windows (or source .venv/bin/activate on macOS/Linux)
uv pip install -e ".[dev]"
```

### 2. Configure LLM Provider (Optional)
Copy `.env.example` to `.env`:
- **Primary**: Set `GOOGLE_API_KEY` for Google Gemini (`gemini-2.5-flash`).
- **Local Fallback**: Run Ollama (`TOOLMESH_OLLAMA_MODEL=llama3.2`).
- **Zero-Key Mode**: With no key or daemon running, ToolMesh automatically uses `SimulatedToolCallingLLM` so all CLI commands, tests, and UI demos run deterministically out of the box.

### 3. Run CLI, Workbench UI, Tests, and Benchmarks
```bash
# Run end-to-end demo across 500 tools
toolmesh demo --catalog enterprise_500

# Ask a single natural-language query
toolmesh ask "What was my total sales volume last month?"

# Launch Streamlit Interactive Workbench
streamlit run app.py

# Run full pytest suite
pytest -v tests/

# Run scalability benchmarks (55 vs 500 vs 1,000 tools) and generate charts
python benchmarks/run_benchmarks.py --scales 55 500 1000
python benchmarks/plot_results.py
```

---

## Project Layout
- `src/toolmesh/registry/` — Postman v2.1 parser, 500-tool catalog generator, `ToolRegistry`
- `src/toolmesh/retrieval/` — `DomainRouter`, `HybridToolRetriever` (FAISS + BM25 + RRF), `reranker`
- `src/toolmesh/sandbox/` — Stateful SQLite PayPal + multi-service execution sandbox
- `src/toolmesh/tools/` — `rag_pipeline_search`, `system_search`, `discover_tools`, `ResilientToolExecutor`
- `src/toolmesh/agent/` — LangGraph `StateGraph`, `SqliteSaver` checkpointer, HITL policy gate
- `src/toolmesh/observability/` — Local SQLite/JSONL telemetry + LangSmith configuration
- `benchmarks/` — Quantitative ablation & scaling harness + Matplotlib plots
