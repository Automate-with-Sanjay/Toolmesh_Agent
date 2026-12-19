"""Tests for LangSmith configuration and env var precedence."""

from __future__ import annotations

import os

from pytest import MonkeyPatch

from toolmesh.config import Settings
from toolmesh.observability.tracer import configure_langsmith


def _clear_langsmith_env(monkeypatch: MonkeyPatch) -> None:
    for key in (
        "LANGSMITH_TRACING",
        "LANGSMITH_ENDPOINT",
        "LANGSMITH_API_KEY",
        "LANGSMITH_PROJECT",
        "LANGSMITH_AGENT_ID",
        "LANGSMITH_AGENT_ENVIRONMENT",
        "LANGCHAIN_TRACING_V2",
        "LANGCHAIN_API_KEY",
        "LANGCHAIN_PROJECT",
    ):
        monkeypatch.delenv(key, raising=False)


def test_configure_langsmith_with_agent_addressing(monkeypatch: MonkeyPatch) -> None:
    _clear_langsmith_env(monkeypatch)
    monkeypatch.setenv("LANGCHAIN_PROJECT", "stale-project")

    settings = Settings(
        _env_file=None,
        langsmith_tracing=True,
        langsmith_endpoint="https://aws.api.smith.langchain.com",
        langsmith_api_key="lsv2_test_key",
        langsmith_agent_id="toolmesh",
        langsmith_agent_environment="local",
    )

    assert configure_langsmith(settings) is True
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_ENDPOINT"] == "https://aws.api.smith.langchain.com"
    assert os.environ["LANGSMITH_API_KEY"] == "lsv2_test_key"
    assert os.environ["LANGSMITH_AGENT_ID"] == "toolmesh"
    assert os.environ["LANGSMITH_AGENT_ENVIRONMENT"] == "local"
    assert "LANGSMITH_PROJECT" not in os.environ
    assert "LANGCHAIN_PROJECT" not in os.environ


def test_configure_langsmith_legacy_project_fallback(monkeypatch: MonkeyPatch) -> None:
    _clear_langsmith_env(monkeypatch)
    settings = Settings(
        _env_file=None,
        langchain_tracing_v2=True,
        langchain_api_key="lsv2_legacy_key",
        langchain_project="custom-proj",
    )

    assert configure_langsmith(settings) is True
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_API_KEY"] == "lsv2_legacy_key"
    assert os.environ["LANGSMITH_PROJECT"] == "custom-proj"
    assert "LANGSMITH_AGENT_ID" not in os.environ
    assert "LANGSMITH_AGENT_ENVIRONMENT" not in os.environ


def test_configure_langsmith_disabled_without_key(monkeypatch: MonkeyPatch) -> None:
    _clear_langsmith_env(monkeypatch)
    settings = Settings(
        _env_file=None,
        langsmith_tracing=True,
        langsmith_api_key="",
    )
    assert configure_langsmith(settings) is False
    assert "LANGSMITH_TRACING" not in os.environ
