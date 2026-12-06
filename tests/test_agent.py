"""Unit and failure-case tests for the Research Assistant pipeline."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from research_assistant.agent import extract_steps_and_sources, run_research
from research_assistant.config import Settings, load_settings


def test_run_research_empty_query_fails_gracefully() -> None:
    settings = Settings(groq_api_key="gsk_test_key")
    result = run_research("   ", settings=settings)

    assert not result.ok
    assert result.error == "Please enter a non-empty research question."


def test_run_research_missing_groq_key_fails_gracefully(monkeypatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    settings = Settings(groq_api_key="")

    result = run_research("What is LangGraph?", settings=settings)

    assert not result.ok
    assert result.error is not None
    assert "GROQ_API_KEY is missing" in result.error


def test_run_research_orchestrates_agent_and_extracts_verified_sources() -> None:
    class FakeAgent:
        def invoke(self, payload, config=None):
            assert payload["messages"][0]["content"] == "What is LangSmith?"
            assert config == {"recursion_limit": 40}
            return {
                "messages": [
                    HumanMessage(content="What is LangSmith?"),
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "call_1",
                                "name": "web_search",
                                "args": {"query": "LangSmith tracing overview"},
                            }
                        ],
                    ),
                    ToolMessage(
                        content=(
                            "Search Provider: duckduckgo\n\n"
                            "[1] Title: LangSmith Docs\n"
                            "URL: https://docs.smith.langchain.com/\n"
                            "Snippet: LangSmith provides tracing and evaluation for LLM apps.\n\n"
                            "[2] Title: LangSmith Docs Duplicate\n"
                            "URL: https://docs.smith.langchain.com/\n"
                            "Snippet: Duplicate URL should be deduplicated."
                        ),
                        tool_call_id="call_1",
                        name="web_search",
                    ),
                    AIMessage(
                        content=(
                            "## Summary\nLangSmith traces LLM runs [1].\n\n"
                            "## Key Findings\n- Supports step-by-step tracing [1].\n\n"
                            "## Evidence Gaps & Caveats\n- None identified.\n\n"
                            "## Sources\n- [1] LangSmith Docs — https://docs.smith.langchain.com/"
                        )
                    ),
                ]
            }

    settings = Settings(groq_api_key="gsk_test_key", tracing_enabled=True)
    result = run_research("What is LangSmith?", settings=settings, agent_override=FakeAgent())

    assert result.ok
    assert "LangSmith traces LLM runs [1]" in result.answer
    assert len(result.steps) == 1
    assert result.steps[0].tool_name == "web_search"
    assert len(result.sources) == 1
    assert result.sources[0]["url"] == "https://docs.smith.langchain.com/"


def test_run_research_handles_agent_exception_gracefully() -> None:
    class FailingAgent:
        def invoke(self, payload, config=None):
            raise ConnectionError("Groq API unreachable")

    settings = Settings(groq_api_key="gsk_test_key")
    result = run_research("Test error", settings=settings, agent_override=FailingAgent())

    assert not result.ok
    assert result.error is not None
    assert "Groq API unreachable" in result.error


def test_load_settings_enables_langsmith_when_key_and_flag_present(monkeypatch) -> None:
    for var in (
        "LANGSMITH_TRACING",
        "LANGCHAIN_TRACING_V2",
        "LANGSMITH_API_KEY",
        "LANGCHAIN_API_KEY",
        "LANGSMITH_PROJECT",
        "LANGCHAIN_PROJECT",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("GROQ_API_KEY", "gsk_123")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    monkeypatch.setenv("LANGCHAIN_API_KEY", "ls_123")
    monkeypatch.setenv("LANGCHAIN_PROJECT", "my-capstone")

    settings = load_settings(env_path="/nonexistent/.env")

    assert settings.tracing_enabled is True
    assert settings.langsmith_project == "my-capstone"
    assert settings.search_backend == "DuckDuckGo"


def test_extract_steps_and_sources_handles_fetch_webpage_output() -> None:
    messages = [
        AIMessage(
            content="",
            tool_calls=[{"id": "c1", "name": "fetch_webpage", "args": {"url": "https://a.example"}}],
        ),
        ToolMessage(
            content="Title: Page A\nURL: https://a.example\nExcerpt: Detailed facts.",
            tool_call_id="c1",
            name="fetch_webpage",
        ),
    ]
    steps, sources = extract_steps_and_sources(messages)
    assert len(steps) == 1
    assert len(sources) == 1
    assert sources[0]["title"] == "Page A"
    assert sources[0]["snippet"] == "Detailed facts."
