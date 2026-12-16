"""Core configuration and LangSmith tracing setup for the Research Assistant."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
DEFAULT_GROQ_SUMMARY_MODEL = "openai/gpt-oss-20b"
DEFAULT_LANGSMITH_PROJECT = "capstone-research-assistant"


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables and `.env`."""

    groq_api_key: str
    groq_model: str = DEFAULT_GROQ_MODEL
    groq_summary_model: str = DEFAULT_GROQ_SUMMARY_MODEL
    tavily_api_key: str = ""
    langsmith_api_key: str = ""
    langsmith_project: str = DEFAULT_LANGSMITH_PROJECT
    tracing_enabled: bool = False
    max_model_calls: int = 5
    max_tool_calls: int = 3
    recursion_limit: int = 25

    @property
    def search_backend(self) -> str:
        """Human-readable name of the primary search backend."""
        return "Tavily (with DuckDuckGo fallback)" if self.tavily_api_key else "DuckDuckGo"

    def validate(self) -> None:
        """Raise ValueError with an actionable message if required keys are missing."""
        key = self.groq_api_key.strip()
        if not key or key == "your_groq_api_key_here":
            raise ValueError(
                "GROQ_API_KEY is missing. Add a valid key to your .env file "
                "(see .env.example) or export GROQ_API_KEY in your shell."
            )


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def load_settings(env_path: str | Path | None = None, *, override: bool = False) -> Settings:
    """Load `.env` and construct validated runtime Settings.

    Also synchronizes LangSmith/LangChain tracing environment variables so
    LangGraph runs automatically emit traces when a LangSmith API key is present.
    """
    load_dotenv(dotenv_path=env_path, override=override)

    groq_api_key = os.getenv("GROQ_API_KEY", "").strip()
    groq_model = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
    groq_summary_model = (
        os.getenv("GROQ_SUMMARY_MODEL", DEFAULT_GROQ_SUMMARY_MODEL).strip()
        or DEFAULT_GROQ_SUMMARY_MODEL
    )
    tavily_api_key = os.getenv("TAVILY_API_KEY", "").strip()

    langsmith_api_key = (
        os.getenv("LANGSMITH_API_KEY", "").strip()
        or os.getenv("LANGCHAIN_API_KEY", "").strip()
    )
    langsmith_project = (
        os.getenv("LANGSMITH_PROJECT", "").strip()
        or os.getenv("LANGCHAIN_PROJECT", "").strip()
        or DEFAULT_LANGSMITH_PROJECT
    )

    tracing_requested = _truthy(os.getenv("LANGSMITH_TRACING")) or _truthy(
        os.getenv("LANGCHAIN_TRACING_V2")
    )
    tracing_enabled = bool(tracing_requested and langsmith_api_key)

    if tracing_enabled:
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGSMITH_API_KEY"] = langsmith_api_key
        os.environ["LANGCHAIN_API_KEY"] = langsmith_api_key
        os.environ["LANGSMITH_PROJECT"] = langsmith_project
        os.environ["LANGCHAIN_PROJECT"] = langsmith_project

    return Settings(
        groq_api_key=groq_api_key,
        groq_model=groq_model,
        groq_summary_model=groq_summary_model,
        tavily_api_key=tavily_api_key,
        langsmith_api_key=langsmith_api_key,
        langsmith_project=langsmith_project,
        tracing_enabled=tracing_enabled,
    )
