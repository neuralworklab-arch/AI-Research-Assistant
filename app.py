"""Minimal Streamlit UI for Capstone Option 3: Research Assistant."""

from __future__ import annotations

import streamlit as st

from research_assistant.agent import ResearchResult, run_research
from research_assistant.config import load_settings

EXAMPLE_QUERIES = [
    "What are the key differences between LangGraph and CrewAI for multi-agent systems?",
    "Summarize recent open-weights LLM benchmarks on Groq hardware.",
    "What are best practices for evaluating RAG hallucinations in production?",
]

st.set_page_config(
    page_title="Research Assistant — Capstone Option 3",
    page_icon="🔎",
    layout="wide",
)

settings = load_settings()

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header("Configuration")
    st.markdown(f"**Model:** `{settings.groq_model}`")
    st.markdown(f"**Search:** {settings.search_backend}")
    st.markdown(
        f"**LangSmith Tracing:** {'ON (`' + settings.langsmith_project + '`)' if settings.tracing_enabled else 'OFF'}"
    )
    if not settings.groq_api_key or settings.groq_api_key == "your_groq_api_key_here":
        st.warning("Set `GROQ_API_KEY` in `.env` before running a query.")

    st.divider()
    st.subheader("Try an example")
    for idx, sample in enumerate(EXAMPLE_QUERIES):
        if st.button(sample, key=f"example_{idx}", use_container_width=True):
            st.session_state["query_input"] = sample

st.title("Research Assistant")
st.caption(
    "Searches the web, inspects evidence, and synthesizes a grounded report with verified citations."
)

question = st.text_input(
    "Ask a research question",
    key="query_input",
    placeholder="e.g., How does LangSmith tracing help debug multi-step LLM agents?",
)

run_clicked = st.button("Research", type="primary")


def _render_result(result: ResearchResult) -> None:
    if not result.ok:
        st.error(result.error or "An unknown error occurred.")
        return

    st.markdown(result.answer)

    if result.sources:
        with st.expander(f"Verified Sources Observed ({len(result.sources)})", expanded=True):
            for src in result.sources:
                st.markdown(f"**[{src['index']}] [{src['title']}]({src['url']})**")
                if src.get("snippet"):
                    st.caption(src["snippet"])

    if result.steps:
        with st.expander(f"Agent Steps & Tool Calls ({len(result.steps)})", expanded=False):
            for step_num, step in enumerate(result.steps, start=1):
                st.markdown(f"**Step {step_num}: `{step.tool_name}`**")
                st.json(step.tool_input)
                if step.output_preview:
                    st.text(step.output_preview)


if run_clicked:
    if not question.strip():
        st.warning("Please enter a research question first.")
    else:
        with st.spinner("Searching the web and synthesizing grounded findings..."):
            result = run_research(question, settings=settings)
        st.session_state.history.insert(0, result)

if st.session_state.history:
    latest: ResearchResult = st.session_state.history[0]
    _render_result(latest)

    if len(st.session_state.history) > 1:
        st.divider()
        st.subheader("Previous Queries (This Session)")
        for past_idx, past in enumerate(st.session_state.history[1:], start=1):
            with st.expander(f"{past_idx}. {past.query or '(empty)'}"):
                _render_result(past)
