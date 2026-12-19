"""Streamlit Interactive Workbench for ToolMesh (55-500+ Tool Scalable Agent)."""

from __future__ import annotations

import uuid

import pandas as pd
import streamlit as st

from toolmesh.agent.graph import ToolMeshAgent

st.set_page_config(
    page_title="ToolMesh | Scalable 500+ Tool Agentic Workbench",
    page_icon="🕸️",
    layout="wide",
)

st.title("🕸️ ToolMesh: Scalable Agentic Architecture Workbench")
st.caption("LangGraph + Hierarchical Domain Router + Hybrid FAISS/BM25 RRF + JIT Schema Hydration + HITL Guardrails")

with st.sidebar:
    st.header("Configuration")
    catalog_mode = st.selectbox(
        "Tool Catalog Scale",
        options=["paypal_55", "enterprise_500"],
        index=1,
        format_func=lambda x: "55 PayPal Postman APIs" if x == "paypal_55" else "500 Multi-Service Enterprise APIs",
    )
    provider_choice = st.selectbox(
        "LLM Provider",
        options=["auto", "gemini", "ollama", "simulated"],
        index=0,
    )
    hitl_strict = st.toggle("HITL Financial Safety Gate", value=True)

    st.divider()
    st.subheader("Quick Assignment Prompts")
    sample_prompts = [
        "Send an invoice for $50 to alice@example.com",
        "What was my total sales volume last month?",
        "Is there a dispute open from user_123?",
        "What tools are available for managing invoices?",
        "What is the PayPal dispute SLA and seller protection policy?",
        "What's the status of my last request?",
    ]
    clicked_prompt = None
    for p in sample_prompts:
        if st.button(p, use_container_width=True):
            clicked_prompt = p

    if st.button("Reset Session", type="secondary", use_container_width=True):
        st.session_state.clear()
        st.rerun()


@st.cache_resource
def _load_agent(cat: str, prov: str, strict: bool) -> ToolMeshAgent:
    return ToolMeshAgent(catalog_mode=cat, provider_override=prov, hitl_strict=strict)


try:
    agent = _load_agent(catalog_mode, provider_choice, hitl_strict)
except Exception as exc:
    st.error(f"Provider initialization error: {exc}. Falling back to 'simulated' mode.")
    agent = _load_agent(catalog_mode, "simulated", hitl_strict)

if "session_id" not in st.session_state:
    st.session_state["session_id"] = f"ui-{uuid.uuid4().hex[:8]}"
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []
if "last_turn" not in st.session_state:
    st.session_state["last_turn"] = None

def _format_active_llm(provider: str) -> str:
    prefix = provider.split(":", 1)[0].strip().lower()
    return {
        "gemini": "Gemini",
        "ollama": "Ollama",
        "simulated": "Simulated",
    }.get(prefix, provider.title())


stats = agent.registry.stats()
is_simulated = agent.active_provider.startswith("simulated")
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Indexed Tools", f"{stats['total_tools']}")
m2.metric("Domains", f"{stats['domain_count']}")
m3.metric("Flat Prompt Footprint", f"~{stats['estimated_flat_prompt_tokens']:,} tok")
m4.metric("Active LLM", _format_active_llm(agent.active_provider))
m5.metric("LLM Requests", "No LLM Request" if is_simulated else f"{agent.llm_request_count}")

chat_col, insp_col = st.columns([1.2, 1.0], gap="large")

with chat_col:
    st.subheader("Conversational Agent")
    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    last_turn = st.session_state.get("last_turn")
    if last_turn and last_turn.status == "AWAITING_APPROVAL" and last_turn.pending_hitl:
        st.warning("Human-in-the-Loop Financial Confirmation Required")
        st.json(last_turn.pending_hitl)
        c_ok, c_no = st.columns(2)
        if c_ok.button("Approve & Execute", type="primary", use_container_width=True):
            resumed = agent.resume_hitl(st.session_state["session_id"], approved=True)
            st.session_state["last_turn"] = resumed
            st.session_state["chat_history"].append({"role": "assistant", "content": resumed.response})
            st.rerun()
        if c_no.button("Reject Action", use_container_width=True):
            resumed = agent.resume_hitl(st.session_state["session_id"], approved=False)
            st.session_state["last_turn"] = resumed
            st.session_state["chat_history"].append({"role": "assistant", "content": resumed.response})
            st.rerun()

    user_input = st.chat_input("Ask ToolMesh to run PayPal/Enterprise APIs, RAG docs, or System Search...")
    effective_query = clicked_prompt or user_input
    if effective_query:
        st.session_state["chat_history"].append({"role": "user", "content": effective_query})
        turn = agent.run_turn(effective_query, session_id=st.session_state["session_id"])
        st.session_state["last_turn"] = turn
        if turn.status != "AWAITING_APPROVAL":
            st.session_state["chat_history"].append({"role": "assistant", "content": turn.response})
        st.rerun()

with insp_col:
    st.subheader("Retrieval Funnel & Observability")
    last_turn = st.session_state.get("last_turn")
    if last_turn:
        dbg = last_turn.retrieval_debug
        flat_t = dbg.get("flat_prompt_tokens", 0)
        hyd_t = dbg.get("hydrated_prompt_tokens", 0)
        pct = ((flat_t - hyd_t) / flat_t * 100.0) if flat_t > 0 else 0.0

        k1, k2, k3 = st.columns(3)
        k1.metric("Retrieval Latency", f"{dbg.get('latency_ms', 0):.1f} ms")
        k2.metric("Hydrated Tools", f"{len(last_turn.active_tool_ids)} / {dbg.get('total_catalog_tools', 0)}")
        k3.metric("Schema Token Savings", f"-{pct:.1f}%", f"{hyd_t} vs {flat_t}")

        st.markdown("**Stage 1: Predicted Domains**")
        if last_turn.predicted_domains:
            st.dataframe(pd.DataFrame(last_turn.predicted_domains), use_container_width=True, hide_index=True)

        st.markdown("**Stage 2 & 3: Top-K JIT Hydrated Tools**")
        cands = dbg.get("hydrated_candidates", [])
        if cands:
            st.dataframe(pd.DataFrame(cands), use_container_width=True, hide_index=True)

        st.markdown(f"**Tools Executed:** `{last_turn.tools_executed}`")
    else:
        st.info("Send a message or click a Quick Assignment Prompt to inspect the 500-to-6 retrieval funnel.")

    st.divider()
    st.markdown("**Recent Request Audit Logs (SQLite Telemetry)**")
    recent_logs = agent.telemetry.query_requests(limit=5)
    if recent_logs:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "request_id": r["request_id"],
                        "status": r["status"],
                        "tools": ", ".join(r["tools_executed"]),
                        "latency_ms": r["latency_ms"],
                        "query": r["user_query"][:40],
                    }
                    for r in recent_logs
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
