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
            assert config == {"recursion_limit": 25}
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


def test_run_research_passes_windowed_history_and_quoted_text() -> None:
    captured_messages = []

    class FakeMultiTurnAgent:
        def invoke(self, payload, config=None):
            captured_messages.extend(payload["messages"])
            return {"messages": [AIMessage(content="Clarified response [1].")]}

    history = [
        {"role": "user", "content": f"Turn {i}"} if i % 2 == 0 else {"role": "assistant", "content": "A" * 2000}
        for i in range(10)
    ]

    settings = Settings(groq_api_key="gsk_test_key")
    result = run_research(
        "Explain what this means",
        settings=settings,
        chat_history=history,
        quoted_text="bounded ReAct loop",
        agent_override=FakeMultiTurnAgent(),
    )

    assert result.ok
    assert result.answer == "Clarified response [1]."
    # 8 windowed history messages + 1 current turn = 9 messages
    assert len(captured_messages) == 9
    assert len(captured_messages[1]["content"]) == 1500
    assert 'Regarding this excerpt from our previous conversation:\n> "bounded ReAct loop"' in captured_messages[-1]["content"]
    assert "Question: Explain what this means" in captured_messages[-1]["content"]


def test_streamlit_app_renders_chat_history_and_sidebar(monkeypatch, tmp_path) -> None:
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    import research_assistant.storage as storage_mod

    monkeypatch.setattr(storage_mod, "DEFAULT_CHAT_DB_PATH", tmp_path / "ui_test.db")
    store = storage_mod.ChatStore(db_path=tmp_path / "ui_test.db")
    sess = store.create_session()
    store.add_message(sess.id, role="user", content="What is LangGraph?")
    store.add_message(sess.id, role="assistant", content="LangGraph orchestrates stateful agents.")

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(app_path).run()
    assert not at.exception, at.exception
    assert at.title[0].value == "Research Assistant"
    assert any("What is LangGraph?" in b.label for b in at.sidebar.button)


def test_run_research_retries_without_fetch_on_groq_tool_use_failed(monkeypatch) -> None:
    calls = []

    class BrokenFetchAgent:
        def invoke(self, payload, config=None):
            raise RuntimeError(
                "Error code: 400 - {'error': {'code': 'tool_use_failed', 'message': 'did not match schema'}}"
            )

    class SearchOnlyAgent:
        def invoke(self, payload, config=None):
            return {"messages": [AIMessage(content="Recovered via web_search only [1].")]}

    def fake_builder(settings, *, include_fetch: bool = True):
        calls.append(include_fetch)
        return BrokenFetchAgent() if include_fetch else SearchOnlyAgent()

    import research_assistant.agent as agent_mod

    monkeypatch.setattr(agent_mod, "build_research_agent", fake_builder)

    settings = Settings(groq_api_key="gsk_test_key")
    result = run_research("Compare LangGraph and CrewAI", settings=settings)

    assert calls == [True, False]
    assert result.ok
    assert result.answer == "Recovered via web_search only [1]."


def test_run_research_falls_back_to_summary_model_on_429(monkeypatch) -> None:
    import research_assistant.agent as agent_mod
    from research_assistant.tools import SearchResult

    class RateLimitedAgent:
        def invoke(self, payload, config=None):
            raise RuntimeError(
                "Error code: 429 - {'error': {'message': 'Rate limit reached for model openai/gpt-oss-120b', 'code': 'rate_limit_exceeded'}}"
            )

    class FakeSummaryModel:
        def __init__(self, **kwargs):
            self.model = kwargs["model"]

        def invoke(self, messages):
            assert self.model == "openai/gpt-oss-20b"
            assert any("Ubuntu 22.04" in m.content for m in messages if hasattr(m, "content"))
            return AIMessage(content="## Summary\nInstall NVIDIA drivers via apt [1].")

    monkeypatch.setattr(
        agent_mod,
        "run_web_search",
        lambda query, max_results=4: (
            [
                SearchResult(
                    title="Ubuntu NVIDIA Guide",
                    url="https://ubuntu.com/server/docs/nvidia-drivers-installation",
                    snippet="Use ubuntu-drivers install on Ubuntu 22.04.",
                    provider="tavily",
                )
            ],
            "tavily",
            None,
        ),
    )
    monkeypatch.setattr(agent_mod, "ChatGroq", FakeSummaryModel)

    settings = Settings(
        groq_api_key="gsk_test_key",
        groq_model="openai/gpt-oss-120b",
        groq_summary_model="openai/gpt-oss-20b",
    )
    result = run_research(
        "Install NVIDIA drivers on Ubuntu 22.04",
        settings=settings,
        agent_override=RateLimitedAgent(),
    )

    assert result.ok
    assert result.model_name == "openai/gpt-oss-20b"
    assert "Install NVIDIA drivers via apt [1]." in result.answer
    assert len(result.sources) == 1
    assert result.sources[0]["url"] == "https://ubuntu.com/server/docs/nvidia-drivers-installation"


def test_run_research_summarizes_when_model_call_limit_exceeded(monkeypatch) -> None:
    import research_assistant.agent as agent_mod

    class LimitReachedAgent:
        def invoke(self, payload, config=None):
            return {
                "messages": [
                    HumanMessage(content="Test query"),
                    AIMessage(
                        content="",
                        tool_calls=[{"id": "c1", "name": "web_search", "args": {"query": "Test"}}],
                    ),
                    ToolMessage(
                        content=(
                            "Search Provider: duckduckgo\n\n"
                            "[1] Title: Test Source\n"
                            "URL: https://example.com/source\n"
                            "Snippet: Verified detail."
                        ),
                        tool_call_id="c1",
                        name="web_search",
                    ),
                    AIMessage(content="Model call limit exceeded (5/5)."),
                ]
            }

    class FakeSummaryModel:
        def __init__(self, **kwargs):
            self.model = kwargs["model"]

        def invoke(self, messages):
            assert self.model == "openai/gpt-oss-20b"
            return AIMessage(content="## Summary\nSynthesized from gathered source [1].")

    monkeypatch.setattr(agent_mod, "ChatGroq", FakeSummaryModel)

    settings = Settings(
        groq_api_key="gsk_test_key",
        groq_model="openai/gpt-oss-120b",
        groq_summary_model="openai/gpt-oss-20b",
    )
    result = run_research("Test query", settings=settings, agent_override=LimitReachedAgent())

    assert result.ok
    assert result.model_name == "openai/gpt-oss-20b"
    assert "Synthesized from gathered source [1]." in result.answer
    assert len(result.sources) == 1


def test_build_research_agent_with_fallback_middleware_compiles() -> None:
    from research_assistant.agent import build_research_agent

    settings = Settings(
        groq_api_key="gsk_dummy",
        groq_model="openai/gpt-oss-120b",
        groq_summary_model="openai/gpt-oss-20b",
    )
    graph = build_research_agent(settings)
    assert graph is not None
