"""Tests for structured Gemini content extraction and LLM request counting."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool

from toolmesh.agent.graph import ToolMeshAgent
from toolmesh.agent.nodes import extract_text_content
from toolmesh.config import Settings


class _MockGeminiStyleLLM(BaseChatModel):
    """Minimal mock chat model returning Gemini-style list content blocks."""

    @property
    def _llm_type(self) -> str:
        return "mock-gemini"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> "_MockGeminiStyleLLM":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        has_tool_output = any(isinstance(m, ToolMessage) for m in messages)
        if not has_tool_output:
            msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "rag_pipeline_search",
                        "args": {"query": "dispute SLA", "top_k": 2},
                        "id": "call_mock_1",
                    }
                ],
            )
            return ChatResult(generations=[ChatGeneration(message=msg)])

        msg = AIMessage(
            content=[
                {"type": "thinking", "thinking": "Internal reasoning that should not appear."},
                {
                    "type": "text",
                    "text": "Sellers must respond within 10 calendar days.",
                    "extras": {"signature": "EqMBCqABsignature"},
                },
            ]
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])


def test_extract_text_content_handles_strings_and_blocks() -> None:
    assert extract_text_content("Plain text") == "Plain text"
    assert extract_text_content(None) == ""
    blocks = [
        {"type": "thinking", "thinking": "hidden"},
        {"type": "text", "text": "Line 1", "extras": {"signature": "abc"}},
        {"type": "text", "text": "Line 2"},
    ]
    assert extract_text_content(blocks) == "Line 1\nLine 2"


def test_simulated_mode_counts_no_llm_requests(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="simulated",
        catalog_mode="paypal_55",
        hitl_strict=False,
        checkpoint_db_path=tmp_path / "ckpt.db",
        sandbox_db_path=tmp_path / "sb.db",
        telemetry_db_path=tmp_path / "tel.db",
        trace_jsonl_path=tmp_path / "traces.jsonl",
    )
    agent = ToolMeshAgent(settings=settings)
    try:
        res = agent.run_turn("What was my total sales volume last month?", session_id="sim-count")
        assert res.status == "COMPLETED"
        assert res.llm_calls == 0
        assert agent.llm_request_count == 0
    finally:
        agent.close()


def test_live_llm_counts_requests_and_formats_structured_content(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="simulated",
        catalog_mode="paypal_55",
        hitl_strict=False,
        checkpoint_db_path=tmp_path / "ckpt.db",
        sandbox_db_path=tmp_path / "sb.db",
        telemetry_db_path=tmp_path / "tel.db",
        trace_jsonl_path=tmp_path / "traces.jsonl",
    )
    agent = ToolMeshAgent(settings=settings)
    try:
        # Swap in a non-simulated mock LLM to verify Gemini-style list content & request counting
        agent.active_provider = "gemini:gemini-2.5-flash"
        agent.nodes.llm = _MockGeminiStyleLLM()
        agent.nodes.is_simulated = False

        res = agent.run_turn("What is the PayPal dispute SLA?", session_id="live-count")
        assert res.status == "COMPLETED"
        assert res.response == "Sellers must respond within 10 calendar days."
        assert "signature" not in res.response
        # 1 call to decide rag_pipeline_search + 1 call to summarize result = 2 LLM requests
        assert res.llm_calls == 2
        assert agent.llm_request_count == 2
    finally:
        agent.close()
