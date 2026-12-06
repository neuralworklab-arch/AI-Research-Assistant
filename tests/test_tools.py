"""Unit tests for web search fallback and webpage fetching tools."""

from __future__ import annotations

from unittest.mock import MagicMock

import httpx

from research_assistant import tools


def test_run_web_search_uses_duckduckgo_when_tavily_key_missing(monkeypatch) -> None:
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    mock_ddg = [
        tools.SearchResult(
            title="LangGraph Overview",
            url="https://langchain-ai.github.io/langgraph/",
            snippet="LangGraph builds stateful multi-actor applications.",
            provider="duckduckgo",
        )
    ]
    monkeypatch.setattr(tools, "search_duckduckgo", lambda query, max_results=5: mock_ddg)

    results, provider, note = tools.run_web_search("LangGraph overview")

    assert provider == "duckduckgo"
    assert note is None
    assert len(results) == 1
    assert results[0].url == "https://langchain-ai.github.io/langgraph/"


def test_run_web_search_falls_back_to_duckduckgo_when_tavily_fails(monkeypatch) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-fake-key")

    def boom(query: str, max_results: int = 5):
        raise RuntimeError("Tavily quota exceeded")

    mock_ddg = [
        tools.SearchResult(
            title="Fallback Result",
            url="https://example.com/fallback",
            snippet="Fallback snippet from DuckDuckGo.",
            provider="duckduckgo",
        )
    ]
    monkeypatch.setattr(tools, "search_tavily", boom)
    monkeypatch.setattr(tools, "search_duckduckgo", lambda query, max_results=5: mock_ddg)

    results, provider, note = tools.run_web_search("test fallback")

    assert provider == "duckduckgo"
    assert note is not None and "fell back to DuckDuckGo" in note
    assert results[0].title == "Fallback Result"


def test_run_web_search_empty_query_returns_gracefully() -> None:
    results, provider, note = tools.run_web_search("   ")
    assert results == []
    assert provider == "none"
    assert note == "Search query was empty."


def test_web_search_tool_formats_results(monkeypatch) -> None:
    monkeypatch.setattr(
        tools,
        "run_web_search",
        lambda query, max_results=5: (
            [
                tools.SearchResult(
                    title="Groq Docs",
                    url="https://console.groq.com/docs",
                    snippet="Fast inference on LPU.",
                    provider="tavily",
                )
            ],
            "tavily",
            None,
        ),
    )

    output = tools.web_search.invoke({"query": "Groq LPU"})
    assert "Search Provider: tavily" in output
    assert "[1] Title: Groq Docs" in output
    assert "URL: https://console.groq.com/docs" in output
    assert "Snippet: Fast inference on LPU." in output


def test_fetch_webpage_rejects_invalid_scheme() -> None:
    output = tools.fetch_webpage.invoke({"url": "file:///etc/passwd"})
    assert "invalid URL" in output


def test_fetch_webpage_extracts_and_truncates_html(monkeypatch) -> None:
    long_body = "Evidence sentence. " * 400
    html = (
        f"<html><head><title>Sample Article</title>"
        f"<script>alert('ignore');</script></head>"
        f"<body><main><p>{long_body}</p></main></body></html>"
    )

    mock_response = MagicMock()
    mock_response.text = html
    mock_response.headers = {"content-type": "text/html; charset=utf-8"}
    mock_response.raise_for_status = MagicMock()

    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = False
    mock_client.get.return_value = mock_response

    monkeypatch.setattr(httpx, "Client", lambda **kwargs: mock_client)

    output = tools.fetch_webpage.invoke({"url": "https://example.com/article"})
    assert "Title: Sample Article" in output
    assert "URL: https://example.com/article" in output
    assert "alert('ignore')" not in output
    excerpt_line = output.split("Excerpt: ", 1)[1]
    assert len(excerpt_line) <= tools.MAX_PAGE_CHARS
