"""Web search (Tavily with DuckDuckGo fallback) and webpage fetch tools."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from langchain.tools import tool
from pydantic import BaseModel, Field

MAX_SEARCH_RESULTS = 4
MAX_SNIPPET_CHARS = 350
MAX_PAGE_CHARS = 1500
REQUEST_TIMEOUT_SECONDS = 10.0


@dataclass(frozen=True)
class SearchResult:
    """Normalized web search result across providers."""

    title: str
    url: str
    snippet: str
    provider: str


def _truncate(text: str, limit: int) -> str:
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3].rstrip() + "..."


def _normalize_tavily_payload(raw: Any) -> list[SearchResult]:
    """Normalize TavilySearch output (dict, list, or JSON string) into SearchResult items."""
    data = raw
    if isinstance(raw, str):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return []

    items: list[dict[str, Any]] = []
    if isinstance(data, dict):
        raw_results = data.get("results", [])
        if isinstance(raw_results, list):
            items = [item for item in raw_results if isinstance(item, dict)]
    elif isinstance(data, list):
        items = [item for item in data if isinstance(item, dict)]

    results: list[SearchResult] = []
    for item in items:
        url = str(item.get("url") or "").strip()
        if not url:
            continue
        title = str(item.get("title") or url).strip()
        snippet = str(item.get("content") or item.get("snippet") or "").strip()
        results.append(
            SearchResult(
                title=_truncate(title, 180),
                url=url,
                snippet=_truncate(snippet, MAX_SNIPPET_CHARS),
                provider="tavily",
            )
        )
    return results


def search_tavily(query: str, max_results: int = MAX_SEARCH_RESULTS) -> list[SearchResult]:
    """Run web search via Tavily API."""
    from langchain_tavily import TavilySearch

    tavily = TavilySearch(max_results=max_results, topic="general")
    raw = tavily.invoke({"query": query})
    return _normalize_tavily_payload(raw)[:max_results]


def search_duckduckgo(query: str, max_results: int = MAX_SEARCH_RESULTS) -> list[SearchResult]:
    """Run web search via DuckDuckGo (`ddgs`) without requiring an API key."""
    from ddgs import DDGS

    raw_results = DDGS().text(query, max_results=max_results) or []
    results: list[SearchResult] = []
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        url = str(item.get("href") or item.get("url") or "").strip()
        if not url:
            continue
        title = str(item.get("title") or url).strip()
        snippet = str(item.get("body") or item.get("snippet") or "").strip()
        results.append(
            SearchResult(
                title=_truncate(title, 180),
                url=url,
                snippet=_truncate(snippet, MAX_SNIPPET_CHARS),
                provider="duckduckgo",
            )
        )
    return results[:max_results]


def run_web_search(
    query: str,
    max_results: int = MAX_SEARCH_RESULTS,
) -> tuple[list[SearchResult], str, str | None]:
    """Execute web search using Tavily when configured, falling back to DuckDuckGo.

    Returns:
        Tuple of (results, provider_used, fallback_warning_or_error).
    """
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return [], "none", "Search query was empty."

    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    tavily_error: str | None = None

    if tavily_key:
        try:
            tavily_results = search_tavily(cleaned_query, max_results=max_results)
            if tavily_results:
                return tavily_results, "tavily", None
            tavily_error = "Tavily returned no results"
        except Exception as exc:
            tavily_error = f"Tavily failed ({exc})"

    try:
        ddg_results = search_duckduckgo(cleaned_query, max_results=max_results)
        note = f"{tavily_error}; fell back to DuckDuckGo." if tavily_error else None
        return ddg_results, "duckduckgo", note
    except Exception as exc:
        err = f"DuckDuckGo search failed ({exc})."
        if tavily_error:
            err = f"{tavily_error}; {err}"
        return [], "none", err


def format_search_results(
    results: list[SearchResult],
    provider: str,
    note: str | None = None,
) -> str:
    """Format search results into a compact, machine-parseable string for the agent."""
    if not results:
        detail = f" ({note})" if note else ""
        return f"No web search results found{detail}."

    lines: list[str] = [f"Search Provider: {provider}"]
    if note:
        lines.append(f"Note: {note}")

    for idx, item in enumerate(results, start=1):
        lines.append(
            f"[{idx}] Title: {item.title}\n"
            f"URL: {item.url}\n"
            f"Snippet: {item.snippet or 'No snippet available.'}"
        )
    return "\n\n".join(lines)


@tool
def web_search(query: str) -> str:
    """Search the public web for up-to-date facts, articles, and citations.

    Use concise, specific search queries. Returns top results with Title, URL, and Snippet.
    """
    results, provider, note = run_web_search(query=query, max_results=MAX_SEARCH_RESULTS)
    return format_search_results(results, provider=provider, note=note)


class FetchWebpageInput(BaseModel):
    """Input schema for fetch_webpage."""

    url: str = Field(
        ...,
        description="Exact http:// or https:// URL from web_search results.",
    )


@tool(args_schema=FetchWebpageInput)
def fetch_webpage(url: str) -> str:
    """Fetch and extract readable text from a specific HTTP/HTTPS URL returned by web_search.

    Always pass `url` (e.g. "https://example.com/page"). Only call when snippets lack needed details.
    """
    target = (url or "").strip()
    parsed = urlparse(target)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return f"Error fetching webpage: invalid URL '{target}'. Only http/https URLs are supported."

    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; ResearchAssistantBot/0.1; +https://github.com)"
    }
    try:
        with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS, follow_redirects=True) as client:
            response = client.get(target, headers=headers)
            response.raise_for_status()
    except Exception as exc:
        return f"Error fetching webpage ({target}): {exc}"

    content_type = response.headers.get("content-type", "").lower()
    if "html" not in content_type and "text" not in content_type and content_type:
        return f"Error fetching webpage ({target}): unsupported content-type '{content_type}'."

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer"]):
        tag.decompose()

    title = soup.title.string.strip() if soup.title and soup.title.string else target
    body_text = re.sub(r"\s+", " ", soup.get_text(separator=" ")).strip()
    if not body_text:
        return f"Fetched {target} ({title}), but no readable text was extracted."

    excerpt = _truncate(body_text, MAX_PAGE_CHARS)
    return f"Title: {title}\nURL: {target}\nExcerpt: {excerpt}"
