"""Deterministic tool-calling LLM adapter for offline testing, CI, and zero-key demos."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, Callable, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field

_EMAIL_RE = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
_AMOUNT_RE = re.compile(
    r"(?:\$\s*(\d+(?:\.\d{1,2})?)|\b(?:of|for|amount)\s+\$?(\d+(?:\.\d{1,2})?)\b|\b(\d+(?:\.\d{1,2})?)\s*(?:usd|dollars?)\b)",
    re.IGNORECASE,
)


def _extract_amount(text: str) -> float | None:
    m = _AMOUNT_RE.search(text)
    if not m:
        return None
    val = next((g for g in m.groups() if g is not None), None)
    return float(val) if val is not None else None
_USER_ID_RE = re.compile(r"\b(user_\d+|cust_\d+)\b", re.IGNORECASE)
_INVOICE_ID_RE = re.compile(r"\b(INV-\d+)\b", re.IGNORECASE)
_DISPUTE_ID_RE = re.compile(r"\b(PP-D-\d+)\b", re.IGNORECASE)
_ORDER_ID_RE = re.compile(r"\b(ORD-\d+)\b", re.IGNORECASE)
_CAPTURE_ID_RE = re.compile(r"\b(CAP-\d+)\b", re.IGNORECASE)


class SimulatedToolCallingLLM(BaseChatModel):
    """Rule-assisted, deterministic BaseChatModel that obeys LangChain bind_tools().

    Allows full end-to-end execution of the LangGraph agent (tool routing,
    multi-step tool chaining, HITL interrupts, reflection retries, RAG, and
    System Search) without requiring external API keys or model downloads.
    """

    bound_tool_names: list[str] = Field(default_factory=list)
    model_name: str = "simulated-toolmesh-v1"

    @property
    def _llm_type(self) -> str:
        return "simulated-tool-calling"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> "SimulatedToolCallingLLM":
        names: list[str] = []
        for t in tools:
            if isinstance(t, BaseTool):
                names.append(t.name)
            elif isinstance(t, dict):
                fn = t.get("function", {})
                names.append(fn.get("name") or t.get("name", ""))
            else:
                oai = convert_to_openai_tool(t)
                names.append(oai["function"]["name"])
        return SimulatedToolCallingLLM(bound_tool_names=names)

    def _last_human_text(self, messages: list[BaseMessage]) -> str:
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                return str(msg.content)
        return ""

    def _tool_history_since_last_human(self, messages: list[BaseMessage]) -> list[ToolMessage]:
        trail: list[ToolMessage] = []
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                break
            if isinstance(msg, ToolMessage):
                trail.append(msg)
        trail.reverse()
        return trail

    def _make_tool_call(self, name: str, args: dict[str, Any]) -> AIMessage:
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": f"call_{uuid.uuid4().hex[:10]}",
                    "name": name,
                    "args": args,
                    "type": "tool_call",
                }
            ],
            usage_metadata={"input_tokens": 420, "output_tokens": 45, "total_tokens": 465},
        )

    def _synthesize_from_tools(self, query: str, tool_msgs: list[ToolMessage]) -> AIMessage:
        parsed_blocks: list[dict[str, Any]] = []
        for tm in tool_msgs:
            try:
                data = json.loads(str(tm.content))
            except Exception:
                data = {"raw": str(tm.content)}
            parsed_blocks.append({"tool": tm.name, "output": data})

        lines: list[str] = []
        for block in parsed_blocks:
            tool = block["tool"]
            out = block["output"]
            if isinstance(out, dict) and out.get("error"):
                lines.append(f"- **{tool}** encountered an issue: `{out.get('error')}`")
                continue

            if tool == "send_invoice" and isinstance(out, dict):
                lines.append(
                    f"Invoice **{out.get('invoice_id')}** for **${out.get('amount', 0):.2f} {out.get('currency', 'USD')}** "
                    f"has been sent to **{out.get('recipient_email')}** (status: `{out.get('status')}`)."
                )
            elif tool == "get_sales_summary" and isinstance(out, dict):
                lines.append(
                    f"For **{out.get('period_label', out.get('period'))}**: total gross sales volume was "
                    f"**${out.get('gross_sales_usd', 0):,.2f}** across **{out.get('transaction_count', 0)}** transactions "
                    f"(fees: **${out.get('total_fees_usd', 0):,.2f}**, net revenue: **${out.get('net_revenue_usd', 0):,.2f}**)."
                )
            elif tool == "list_disputes" and isinstance(out, dict):
                disputes = out.get("disputes", [])
                if not disputes:
                    lines.append("No matching disputes were found.")
                else:
                    lines.append(f"Found **{len(disputes)}** dispute(s):")
                    for d in disputes:
                        lines.append(
                            f"- **{d.get('dispute_id')}** | Customer: `{d.get('customer_id')}` | "
                            f"State: `{d.get('dispute_state')}` | Amount: **${d.get('amount', 0):.2f}** | "
                            f"Reason: {d.get('reason')}"
                        )
            elif tool == "system_search" and isinstance(out, dict):
                if "tools" in out:
                    tools = out["tools"]
                    lines.append(
                        f"Found **{len(tools)}** matching tool(s) in the catalog (total indexed: {out.get('total_indexed', len(tools))}):"
                    )
                    for t in tools[:10]:
                        lines.append(f"- `{t['tool_id']}` ({t['domain']}, {t['risk_tier']}): {t['description']}")
                elif "requests" in out:
                    reqs = out["requests"]
                    if not reqs:
                        lines.append("No prior request logs found in telemetry.")
                    else:
                        latest = reqs[0]
                        lines.append(
                            f"Latest request `{latest.get('request_id')}` (`{latest.get('status')}`): "
                            f"Query: \"{latest.get('user_query')}\" | "
                            f"Tools: {', '.join(latest.get('tools_executed', [])) or 'none'} | "
                            f"Latency: {latest.get('latency_ms', 0):.1f} ms."
                        )
                else:
                    lines.append(json.dumps(out, indent=2))
            elif tool == "rag_pipeline_search" and isinstance(out, dict):
                chunks = out.get("results", [])
                if not chunks:
                    lines.append("No relevant documentation sections were found in the knowledge base.")
                else:
                    lines.append("Based on the ToolMesh Knowledge Base:")
                    for c in chunks[:3]:
                        lines.append(
                            f"- **[{c.get('doc_title')} — {c.get('section')}]** (score {c.get('score', 0):.2f}): "
                            f"{c.get('excerpt', '').strip()}"
                        )
            else:
                lines.append(f"**{tool}** result:\n```json\n{json.dumps(out, indent=2)[:1200]}\n```")

        content = "\n".join(lines) if lines else f"Completed query: {query}"
        return AIMessage(
            content=content,
            usage_metadata={"input_tokens": 680, "output_tokens": 110, "total_tokens": 790},
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        query = self._last_human_text(messages)
        q_low = query.lower()
        tool_msgs = self._tool_history_since_last_human(messages)
        avail = set(self.bound_tool_names)

        # If the last tool errored with validation error, try one clean self-correction or finish
        if tool_msgs:
            last_tm = tool_msgs[-1]
            try:
                last_payload = json.loads(str(last_tm.content))
            except Exception:
                last_payload = {}

            # Multi-step chain: discover_tools -> get_sales_summary
            if last_tm.name == "discover_tools" and "get_sales_summary" in avail:
                period = (
                    "last_year" if "last year" in q_low
                    else "ytd" if ("this year" in q_low or "ytd" in q_low)
                    else "last_month" if "last month" in q_low
                    else "this_month" if "this month" in q_low
                    else "last_30_days"
                )
                msg = self._make_tool_call("get_sales_summary", {"period": period, "currency": "USD"})
                return ChatResult(generations=[ChatGeneration(message=msg)])

            # Multi-step chain: create_draft_invoice -> send_invoice
            if last_tm.name == "create_draft_invoice" and isinstance(last_payload, dict) and last_payload.get("invoice_id"):
                if "send" in q_low and "send_invoice" in avail:
                    msg = self._make_tool_call(
                        "send_invoice",
                        {"invoice_id": last_payload["invoice_id"], "send_to_recipient": True},
                    )
                    return ChatResult(generations=[ChatGeneration(message=msg)])

            # Multi-step chain: lookup_customer -> list_disputes (if customer found and dispute asked)
            if last_tm.name == "lookup_customer" and "dispute" in q_low and "list_disputes" in avail:
                cust_id = None
                if isinstance(last_payload, dict) and last_payload.get("customers"):
                    cust_id = last_payload["customers"][0].get("customer_id")
                msg = self._make_tool_call("list_disputes", {"customer_id": cust_id or "user_123"})
                return ChatResult(generations=[ChatGeneration(message=msg)])

            msg = self._synthesize_from_tools(query, tool_msgs)
            return ChatResult(generations=[ChatGeneration(message=msg)])

        # Step 0: Pick initial tool call based on intent + bound tools
        # 1. System Search intents
        if (
            any(k in q_low for k in ("what tools", "which tools", "available tools", "capabilities", "tools for"))
            and "system_search" in avail
        ):
            topic = "invoice" if "invoice" in q_low else "dispute" if "dispute" in q_low else query
            msg = self._make_tool_call("system_search", {"mode": "capabilities", "query": topic, "limit": 10})
            return ChatResult(generations=[ChatGeneration(message=msg)])

        if (
            any(k in q_low for k in ("status of my last request", "last request", "audit log", "execution history"))
            and "system_search" in avail
        ):
            msg = self._make_tool_call("system_search", {"mode": "request_status", "query": "last", "limit": 5})
            return ChatResult(generations=[ChatGeneration(message=msg)])

        # 2. RAG knowledge base intents
        if (
            any(k in q_low for k in ("policy", "how does", "guide", "documentation", "docs", "sla", "webhook", "rate limit", "compliance", "kyc"))
            and "rag_pipeline_search" in avail
            and not any(k in q_low for k in ("send an invoice", "sales volume", "dispute open"))
        ):
            msg = self._make_tool_call("rag_pipeline_search", {"query": query, "top_k": 4})
            return ChatResult(generations=[ChatGeneration(message=msg)])

        # 3. Invoice workflow
        if "invoice" in q_low:
            inv_match = _INVOICE_ID_RE.search(query)
            email_match = _EMAIL_RE.search(query)
            amt_val = _extract_amount(query)
            if "send" in q_low:
                if inv_match and "send_invoice" in avail:
                    msg = self._make_tool_call("send_invoice", {"invoice_id": inv_match.group(1), "send_to_recipient": True})
                    return ChatResult(generations=[ChatGeneration(message=msg)])
                if not email_match:
                    msg = AIMessage(
                        content="To send the invoice, please provide the recipient's email address (e.g., `alice@example.com`)."
                    )
                    return ChatResult(generations=[ChatGeneration(message=msg)])
                if "create_draft_invoice" in avail:
                    amount = amt_val if amt_val is not None else 50.0
                    msg = self._make_tool_call(
                        "create_draft_invoice",
                        {
                            "recipient_email": email_match.group(0),
                            "amount": amount,
                            "currency": "USD",
                            "item_name": "Services Rendered",
                        },
                    )
                    return ChatResult(generations=[ChatGeneration(message=msg)])
            if ("list" in q_low or "show" in q_low or "unpaid" in q_low) and "list_invoices" in avail:
                msg = self._make_tool_call("list_invoices", {"limit": 10})
                return ChatResult(generations=[ChatGeneration(message=msg)])
            if inv_match and "get_invoice" in avail:
                msg = self._make_tool_call("get_invoice", {"invoice_id": inv_match.group(1)})
                return ChatResult(generations=[ChatGeneration(message=msg)])

        # 4. Sales volume / Reporting
        if any(k in q_low for k in ("sales volume", "total sales", "sales report", "revenue", "last month", "last year")):
            if "get_sales_summary" in avail:
                period = (
                    "last_year" if "last year" in q_low
                    else "ytd" if ("this year" in q_low or "ytd" in q_low)
                    else "last_month" if "last month" in q_low
                    else "this_month" if "this month" in q_low
                    else "last_30_days"
                )
                msg = self._make_tool_call("get_sales_summary", {"period": period, "currency": "USD"})
                return ChatResult(generations=[ChatGeneration(message=msg)])
            if "discover_tools" in avail:
                msg = self._make_tool_call("discover_tools", {"query": "sales volume summary report", "domain_hint": "paypal.reporting", "top_k": 4})
                return ChatResult(generations=[ChatGeneration(message=msg)])

        if "balance" in q_low and "get_balance_snapshot" in avail:
            msg = self._make_tool_call("get_balance_snapshot", {"currency": "USD"})
            return ChatResult(generations=[ChatGeneration(message=msg)])

        # 5. Disputes
        if "dispute" in q_low:
            disp_match = _DISPUTE_ID_RE.search(query)
            if disp_match and "get_dispute_details" in avail:
                msg = self._make_tool_call("get_dispute_details", {"dispute_id": disp_match.group(1)})
                return ChatResult(generations=[ChatGeneration(message=msg)])
            user_match = _USER_ID_RE.search(query)
            if "list_disputes" in avail:
                args: dict[str, Any] = {}
                if user_match:
                    args["customer_id"] = user_match.group(1)
                if "open" in q_low:
                    args["dispute_state"] = "OPEN"
                msg = self._make_tool_call("list_disputes", args)
                return ChatResult(generations=[ChatGeneration(message=msg)])

        # 6. Payouts / Refunds / Orders / Customers
        if "refund" in q_low and "refund_captured_payment" in avail:
            cap_match = _CAPTURE_ID_RE.search(query)
            amt_val = _extract_amount(query)
            args = {"capture_id": cap_match.group(1) if cap_match else "CAP-2001"}
            if amt_val is not None:
                args["amount"] = amt_val
            msg = self._make_tool_call("refund_captured_payment", args)
            return ChatResult(generations=[ChatGeneration(message=msg)])

        if "payout" in q_low and "create_batch_payout" in avail:
            email_match = _EMAIL_RE.search(query)
            amt_val = _extract_amount(query)
            if email_match and amt_val is not None:
                msg = self._make_tool_call(
                    "create_batch_payout",
                    {"recipient_email": email_match.group(0), "amount": amt_val},
                )
                return ChatResult(generations=[ChatGeneration(message=msg)])

        if "lookup" in q_low or "customer" in q_low or _USER_ID_RE.search(query):
            user_match = _USER_ID_RE.search(query)
            if user_match and "lookup_customer" in avail:
                msg = self._make_tool_call("lookup_customer", {"query": user_match.group(1)})
                return ChatResult(generations=[ChatGeneration(message=msg)])

        if _ORDER_ID_RE.search(query) and "get_order_details" in avail:
            msg = self._make_tool_call("get_order_details", {"order_id": _ORDER_ID_RE.search(query).group(1)})  # type: ignore[union-attr]
            return ChatResult(generations=[ChatGeneration(message=msg)])

        # 7. Safe fallback: never blindly invoke an arbitrary WRITE tool with empty args in simulated mode
        domain_tools = [t for t in self.bound_tool_names if t not in ("rag_pipeline_search", "system_search", "discover_tools")]
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(
                        content=(
                            "I am currently running in `simulated:deterministic` mode (no `GOOGLE_API_KEY` or local Ollama detected), "
                            f"and I could not safely map \"{query}\" to a single deterministic rule.\n\n"
                            f"Hydrated candidate tools for your query: `{domain_tools}`.\n"
                            "Add `GOOGLE_API_KEY` in `.env` (or start Ollama) for full natural-language reasoning across arbitrary requests."
                        )
                    )
                )
            ]
        )
