"""Central configuration for ToolMesh using Pydantic BaseSettings."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
POSTMAN_COLLECTION_PATH = DATA_DIR / "postman" / "paypal_api_collection.json"
ENTERPRISE_CATALOG_PATH = DATA_DIR / "catalog" / "enterprise_500_tools.json"
KNOWLEDGE_BASE_DIR = DATA_DIR / "knowledge_base"
RUNTIME_DIR = PROJECT_ROOT / ".toolmesh_cache"


class Settings(BaseSettings):
    """Runtime settings configurable via environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # Provider settings
    llm_provider: Literal["auto", "gemini", "ollama", "simulated"] = Field(
        default="auto", alias="TOOLMESH_LLM_PROVIDER"
    )
    google_api_key: str | None = Field(default=None, alias="GOOGLE_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-flash", alias="TOOLMESH_GEMINI_MODEL")
    gemini_embedding_model: str = Field(
        default="models/text-embedding-004", alias="TOOLMESH_GEMINI_EMBEDDING_MODEL"
    )
    ollama_base_url: str = Field(
        default="http://localhost:11434", alias="TOOLMESH_OLLAMA_BASE_URL"
    )
    ollama_model: str = Field(default="llama3.2", alias="TOOLMESH_OLLAMA_MODEL")

    # Catalog & retrieval tuning
    catalog_mode: Literal["paypal_55", "enterprise_500"] = Field(
        default="paypal_55", alias="TOOLMESH_CATALOG_MODE"
    )
    top_k_tools: int = Field(default=6, ge=1, le=20, alias="TOOLMESH_TOP_K_TOOLS")
    top_m_domains: int = Field(default=3, ge=1, le=10, alias="TOOLMESH_TOP_M_DOMAINS")
    rrf_k: int = Field(default=60, ge=1)
    max_retries: int = Field(default=2, ge=0, le=5)
    max_agent_steps: int = Field(default=10, ge=2, le=25)

    # Safety & Persistence
    hitl_strict: bool = Field(default=True, alias="TOOLMESH_HITL_STRICT")
    checkpoint_db_path: Path = Field(
        default=RUNTIME_DIR / "checkpoints.db", alias="TOOLMESH_CHECKPOINT_DB"
    )
    sandbox_db_path: Path = Field(
        default=RUNTIME_DIR / "sandbox.db", alias="TOOLMESH_SANDBOX_DB"
    )
    telemetry_db_path: Path = Field(
        default=RUNTIME_DIR / "telemetry.db", alias="TOOLMESH_TELEMETRY_DB"
    )
    trace_jsonl_path: Path = Field(
        default=PROJECT_ROOT / "logs" / "traces.jsonl", alias="TOOLMESH_TRACE_JSONL"
    )

    # LangSmith
    langsmith_tracing: bool = Field(default=False, alias="LANGSMITH_TRACING")
    langsmith_endpoint: str | None = Field(default=None, alias="LANGSMITH_ENDPOINT")
    langsmith_api_key: str | None = Field(default=None, alias="LANGSMITH_API_KEY")
    langsmith_project: str | None = Field(default=None, alias="LANGSMITH_PROJECT")
    langsmith_agent_id: str | None = Field(default=None, alias="LANGSMITH_AGENT_ID")
    langsmith_agent_environment: str | None = Field(
        default=None, alias="LANGSMITH_AGENT_ENVIRONMENT"
    )

    # Legacy LangChain v2 tracing aliases (optional fallback)
    langchain_tracing_v2: bool = Field(default=False, alias="LANGCHAIN_TRACING_V2")
    langchain_api_key: str | None = Field(default=None, alias="LANGCHAIN_API_KEY")
    langchain_project: str | None = Field(default=None, alias="LANGCHAIN_PROJECT")

    def ensure_runtime_dirs(self) -> None:
        """Create local runtime directories if missing."""
        RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
        self.trace_jsonl_path.parent.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """Return a configured Settings instance with initialized runtime dirs."""
    settings = Settings()
    settings.ensure_runtime_dirs()
    return settings
