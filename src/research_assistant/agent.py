"""LangGraph-backed Research Assistant agent pipeline."""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ModelFallbackMiddleware,
    ToolCallLimitMiddleware,
)
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_groq import ChatGroq

from research_assistant.config import Settings, load_settings
from research_assistant.prompts import RESEARCH_SYSTEM_PROMPT
from research_assistant.tools import (
    MAX_SEARCH_RESULTS,
    fetch_webpage,
    format_search_results,
    run_web_search,
    web_search,
)

_RESULT_BLOCK_RE = re.compile(
    r"(?:\[\d+\]\s*)?Title:\s*(?P<title>[^\n]+)\n"
    r"URL:\s*(?P<url>https?://[^\s\n]+)\n"
    r"(?:Snippet|Excerpt):\s*(?P<snippet>[^\n]+)",
    re.MULTILINE,
)


@dataclass(frozen=True)
class ResearchStep:
    """Single tool invocation captured from the agent execution trace."""

    tool_name: str
    tool_input: dict[str, Any]
    output_preview: str


@dataclass(frozen=True)
class ResearchResult:
    """Final output returned by `run_research`."""

    query: str
    answer: str = ""
    sources: list[dict[str, Any]] = field(default_factory=list)
    steps: list[ResearchStep] = field(default_factory=list)
    search_backend: str = "DuckDuckGo"
    model_name: str = ""
    tracing_enabled: bool = False
    error: str | None = None

    @property
    def ok(self) -> bool:
        """True when the run completed without an error."""
        return self.error is None


def _coerce_text(content: Any) -> str:
    """Normalize LangChain message content (string or content-part list) into text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(part for part in parts if part).strip()
    return str(content or "").strip()


def extract_steps_and_sources(
    messages: list[BaseMessage] | list[dict[str, Any]],
) -> tuple[list[ResearchStep], list[dict[str, Any]]]:
    """Extract tool call steps and deduplicated URLs observed in tool outputs."""
    pending_calls: dict[str, tuple[str, dict[str, Any]]] = {}
    steps: list[ResearchStep] = []
    sources: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    for msg in messages:
        if isinstance(msg, AIMessage):
            for call in msg.tool_calls or []:
                call_id = str(call.get("id") or "")
                name = str(call.get("name") or "unknown")
                args = dict(call.get("args") or {})
                if call_id:
                    pending_calls[call_id] = (name, args)
                else:
                    steps.append(ResearchStep(tool_name=name, tool_input=args, output_preview=""))
        elif isinstance(msg, ToolMessage):
            raw_text = _coerce_text(msg.content)
            call_id = str(getattr(msg, "tool_call_id", "") or "")
            tool_name, tool_args = pending_calls.pop(
                call_id, (str(getattr(msg, "name", "") or "tool"), {})
            )
            preview = raw_text[:400] + ("..." if len(raw_text) > 400 else "")
            steps.append(
                ResearchStep(tool_name=tool_name, tool_input=tool_args, output_preview=preview)
            )

            for match in _RESULT_BLOCK_RE.finditer(raw_text):
                url = match.group("url").strip().rstrip(".,)")
                if url in seen_urls:
                    continue
                seen_urls.add(url)
                sources.append(
                    {
                        "index": len(sources) + 1,
                        "title": match.group("title").strip(),
                        "url": url,
                        "snippet": match.group("snippet").strip(),
                    }
                )

    return steps, sources


def _extract_final_answer(messages: list[BaseMessage]) -> str:
    """Return the last non-empty AI response text from the agent state."""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            text = _coerce_text(msg.content)
            if text:
                return text
    return ""


def build_research_agent(settings: Settings, *, include_fetch: bool = True) -> Any:
    """Construct the bounded LangChain v1 / LangGraph research agent."""
    settings.validate()
    model = ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key,
        temperature=0.1,
    )
    tools = [web_search, fetch_webpage] if include_fetch else [web_search]
    middleware: list[Any] = [
        ModelCallLimitMiddleware(
            run_limit=settings.max_model_calls,
            exit_behavior="end",
        ),
        ToolCallLimitMiddleware(
            run_limit=settings.max_tool_calls,
            exit_behavior="continue",
        ),
    ]
    if settings.groq_summary_model and settings.groq_summary_model != settings.groq_model:
        fallback_model = ChatGroq(
            model=settings.groq_summary_model,
            api_key=settings.groq_api_key,
            temperature=0.1,
        )
        middleware.append(ModelFallbackMiddleware(fallback_model))

    return create_agent(
        model=model,
        tools=tools,
        system_prompt=RESEARCH_SYSTEM_PROMPT,
        middleware=middleware,
    )


MAX_HISTORY_MESSAGES = 8
MAX_HISTORY_MESSAGE_CHARS = 1500


def _build_conversation_messages(
    query: str,
    *,
    chat_history: list[dict[str, str]] | None = None,
    quoted_text: str | None = None,
) -> list[dict[str, str]]:
    """Build a bounded message list combining recent chat history and the current query."""
    messages: list[dict[str, str]] = []
    if chat_history:
        for item in chat_history[-MAX_HISTORY_MESSAGES:]:
            role = str(item.get("role") or "").strip().lower()
            content = str(item.get("content") or "").strip()
            if role not in {"user", "assistant"} or not content:
                continue
            if len(content) > MAX_HISTORY_MESSAGE_CHARS:
                content = content[: MAX_HISTORY_MESSAGE_CHARS - 3].rstrip() + "..."
            messages.append({"role": role, "content": content})

    clean_quote = " ".join((quoted_text or "").split()).strip()
    if clean_quote:
        if len(clean_quote) > 800:
            clean_quote = clean_quote[:797].rstrip() + "..."
        prompt_text = (
            "Regarding this excerpt from our previous conversation:\n"
            f'> "{clean_quote}"\n\n'
            f"Question: {query}"
        )
    else:
        prompt_text = query

    messages.append({"role": "user", "content": prompt_text})
    return messages


def _is_rate_limit_error(err_text: str) -> bool:
    lowered = err_text.lower()
    return "429" in lowered or "rate_limit_exceeded" in lowered or "rate limit reached" in lowered


def _is_schema_error(err_text: str) -> bool:
    return "tool_use_failed" in err_text or "did not match schema" in err_text


def _summarize_with_fallback_model(
    query: str,
    *,
    settings: Settings,
    conversation_messages: list[dict[str, str]],
    existing_sources: list[dict[str, Any]] | None = None,
    existing_steps: list[ResearchStep] | None = None,
) -> ResearchResult:
    """Perform direct search + single-shot summarization with the smaller fallback model."""
    sources = list(existing_sources or [])
    steps = list(existing_steps or [])

    if not sources:
        search_results, provider, note = run_web_search(query, max_results=MAX_SEARCH_RESULTS)
        formatted = format_search_results(search_results, provider=provider, note=note)
        preview = formatted[:400] + ("..." if len(formatted) > 400 else "")
        steps.append(
            ResearchStep(
                tool_name="web_search",
                tool_input={"query": query},
                output_preview=preview,
            )
        )
        for idx, item in enumerate(search_results, start=1):
            sources.append(
                {
                    "index": idx,
                    "title": item.title,
                    "url": item.url,
                    "snippet": item.snippet,
                }
            )
    else:
        formatted = "\n\n".join(
            f"[{src['index']}] Title: {src['title']}\nURL: {src['url']}\nSnippet: {src.get('snippet', '')}"
            for src in sources
        )

    summary_model_name = settings.groq_summary_model or settings.groq_model
    summary_llm = ChatGroq(
        model=summary_model_name,
        api_key=settings.groq_api_key,
        temperature=0.1,
    )

    llm_messages: list[BaseMessage] = [SystemMessage(content=RESEARCH_SYSTEM_PROMPT)]
    for item in conversation_messages[:-1]:
        if item["role"] == "user":
            llm_messages.append(HumanMessage(content=item["content"]))
        else:
            llm_messages.append(AIMessage(content=item["content"]))

    user_prompt = conversation_messages[-1]["content"]
    llm_messages.append(
        HumanMessage(
            content=(
                f"{user_prompt}\n\n"
                "Here is the gathered web evidence. Synthesize the final cited report directly "
                "using only these sources:\n\n"
                f"{formatted}"
            )
        )
    )

    try:
        response = summary_llm.invoke(llm_messages)
        answer = _coerce_text(getattr(response, "content", response))
    except Exception as exc:
        return ResearchResult(
            query=query,
            sources=sources,
            steps=steps,
            search_backend=settings.search_backend,
            model_name=summary_model_name,
            tracing_enabled=settings.tracing_enabled,
            error=f"Fallback summarization failed: {exc}",
        )

    if not answer:
        return ResearchResult(
            query=query,
            sources=sources,
            steps=steps,
            search_backend=settings.search_backend,
            model_name=summary_model_name,
            tracing_enabled=settings.tracing_enabled,
            error="Fallback summarization returned an empty response.",
        )

    return ResearchResult(
        query=query,
        answer=answer,
        sources=sources,
        steps=steps,
        search_backend=settings.search_backend,
        model_name=summary_model_name,
        tracing_enabled=settings.tracing_enabled,
    )


def run_research(
    query: str,
    settings: Settings | None = None,
    *,
    chat_history: list[dict[str, str]] | None = None,
    quoted_text: str | None = None,
    agent_override: Any | None = None,
) -> ResearchResult:
    """Run an end-to-end research query and return grounded output + observed sources."""
    cleaned_query = (query or "").strip()
    active_settings = settings or load_settings()

    if not cleaned_query:
        return ResearchResult(
            query="",
            search_backend=active_settings.search_backend,
            model_name=active_settings.groq_model,
            tracing_enabled=active_settings.tracing_enabled,
            error="Please enter a non-empty research question.",
        )

    conversation_messages = _build_conversation_messages(
        cleaned_query,
        chat_history=chat_history,
        quoted_text=quoted_text,
    )

    try:
        if agent_override is None:
            agent = build_research_agent(active_settings)
        else:
            agent = agent_override

        state = agent.invoke(
            {"messages": conversation_messages},
            config={"recursion_limit": active_settings.recursion_limit},
        )
    except ValueError as exc:
        return ResearchResult(
            query=cleaned_query,
            search_backend=active_settings.search_backend,
            model_name=active_settings.groq_model,
            tracing_enabled=active_settings.tracing_enabled,
            error=str(exc),
        )
    except Exception as exc:
        err_text = str(exc)
        if _is_rate_limit_error(err_text):
            return _summarize_with_fallback_model(
                cleaned_query,
                settings=active_settings,
                conversation_messages=conversation_messages,
            )
        if agent_override is None and _is_schema_error(err_text):
            try:
                fallback_agent = build_research_agent(active_settings, include_fetch=False)
                state = fallback_agent.invoke(
                    {"messages": conversation_messages},
                    config={"recursion_limit": active_settings.recursion_limit},
                )
            except Exception as fallback_exc:
                if _is_rate_limit_error(str(fallback_exc)):
                    return _summarize_with_fallback_model(
                        cleaned_query,
                        settings=active_settings,
                        conversation_messages=conversation_messages,
                    )
                return ResearchResult(
                    query=cleaned_query,
                    search_backend=active_settings.search_backend,
                    model_name=active_settings.groq_model,
                    tracing_enabled=active_settings.tracing_enabled,
                    error=f"Research run failed: {fallback_exc}",
                )
        else:
            return ResearchResult(
                query=cleaned_query,
                search_backend=active_settings.search_backend,
                model_name=active_settings.groq_model,
                tracing_enabled=active_settings.tracing_enabled,
                error=f"Research run failed: {exc}",
            )

    messages = list(state.get("messages", [])) if isinstance(state, dict) else []
    steps, sources = extract_steps_and_sources(messages)
    answer = _extract_final_answer(messages)

    if "model call limit" in answer.lower():
        return _summarize_with_fallback_model(
            cleaned_query,
            settings=active_settings,
            conversation_messages=conversation_messages,
            existing_sources=sources,
            existing_steps=steps,
        )

    if not answer:
        return ResearchResult(
            query=cleaned_query,
            sources=sources,
            steps=steps,
            search_backend=active_settings.search_backend,
            model_name=active_settings.groq_model,
            tracing_enabled=active_settings.tracing_enabled,
            error="The agent finished without generating a final summary.",
        )

    return ResearchResult(
        query=cleaned_query,
        answer=answer,
        sources=sources,
        steps=steps,
        search_backend=active_settings.search_backend,
        model_name=active_settings.groq_model,
        tracing_enabled=active_settings.tracing_enabled,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for quick end-to-end verification."""
    parser = argparse.ArgumentParser(description="Run the Research Assistant from the CLI.")
    parser.add_argument("query", nargs="*", help="Research question or topic")
    args = parser.parse_args(argv)
    query = " ".join(args.query).strip()

    result = run_research(query)
    if not result.ok:
        print(f"Error: {result.error}", file=sys.stderr)
        return 1

    print(result.answer)
    if result.sources:
        print("\nVerified Sources Observed in Tool Calls:")
        for src in result.sources:
            print(f"[{src['index']}] {src['title']} — {src['url']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
