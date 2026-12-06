# 🔎 AI Research Assistant

A multi-step **web research agent** that takes a question, searches the live web, reads promising pages, and writes a structured report where **every claim is backed by a verified inline citation** (`[1]`, `[2]`, …).

Built with **LangChain v1 + LangGraph**, **Groq**, **Tavily / DuckDuckGo**, **LangSmith** tracing and a minimal **Streamlit** UI.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![LangChain](https://img.shields.io/badge/LangChain-v1-green)
![LangGraph](https://img.shields.io/badge/LangGraph-agent-orange)
![Groq](https://img.shields.io/badge/LLM-Groq-black)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## ✨ Features

- **Reason/Act agent loop**: the model decides what evidence is missing, calls tools, and synthesizes the answer (not a single-shot prompt).
- **Two tools**: `web_search` (Tavily, with automatic DuckDuckGo fallback) and `fetch_webpage` (reads a page and extracts clean text).
- **Grounded answers only**: the prompt forbids facts or URLs that did not come from tool outputs, and reports gaps when evidence is insufficient.
- **Verified sources**: the sources list is extracted from URLs the tools actually returned, not from what the model claims.
- **Loop guardrails**: capped model calls, tool calls and graph recursion, so the agent cannot run away.
- **Observability**: every prompt, model call, tool call and latency is traced in LangSmith.
- **Two interfaces**: Streamlit web UI and a CLI.
- **Graceful failures**: clear error messages for empty queries, invalid URLs, missing API keys and network errors.

## 🧱 Tech Stack

| Layer | Technology |
|---|---|
| Agent orchestration | `langchain` (`create_agent`) + `langgraph` |
| LLM | `langchain-groq` (`ChatGroq`), default model `llama-3.3-70b-versatile` |
| Web search (primary) | `langchain-tavily` (`TavilySearch`) |
| Web search (fallback) | `ddgs` (DuckDuckGo), no key needed |
| Page reader | `httpx` + `beautifulsoup4` |
| Guardrails | `ModelCallLimitMiddleware`, `ToolCallLimitMiddleware` |
| Tracing | `langsmith` |
| UI / CLI | `streamlit`, `python -m research_assistant` |
| Config / tests | `python-dotenv`, `pytest` |

## 🏗️ How It Works

```
User question
     │
     ▼
Validate query + GROQ_API_KEY  ──(invalid)──►  Graceful error result
     │
     ▼
LangGraph agent loop (ChatGroq + tools)
  ├─ web_search(query)   → Tavily, or DuckDuckGo fallback (top 5, 500-char snippets)
  └─ fetch_webpage(url)  → httpx + BeautifulSoup (max 3,000 chars)
     │
     ▼
Cited Markdown report
     │
     ▼
Source verifier: collect URLs actually seen in tool outputs
     │
     ▼
Streamlit / CLI: report + verified sources + tool steps
```

Report structure: **Summary → Key Findings → Evidence Gaps & Caveats → Sources**.

## 🛡️ Guardrails & Risk Handling

| Risk | Mitigation |
|---|---|
| Runaway agent loops | Max 8 model calls, max 6 tool calls, recursion limit 16 |
| Hallucinated citations | Prompt forbids untooled URLs; sources are extracted from `ToolMessage` outputs |
| Context overflow | Search capped at 5 results with 500-char snippets; page text truncated to 3,000 chars |
| API / network failures | Tavily → DuckDuckGo fallback; actionable error messages |

## 📁 Project Structure

```
research-assistant/
├── app.py                      # Streamlit UI
├── src/research_assistant/
│   ├── __main__.py             # CLI entrypoint
│   ├── config.py               # .env loading and validation
│   ├── prompts.py              # Grounded system prompt
│   ├── tools.py                # web_search and fetch_webpage
│   └── agent.py                # Agent loop, guardrails, source verification
├── tests/
│   ├── test_tools.py
│   └── test_agent.py
├── requirements.txt
├── .env.example
└── .gitignore
```

## 🚀 Getting Started

### 1. Clone and install

```bash
git clone https://github.com/neuralworklab-arch/AI-Research-Assistant.git
cd AI-Research-Assistant
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
```

Then edit `.env`:

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | ✅ | Get one at [console.groq.com](https://console.groq.com) |
| `TAVILY_API_KEY` | optional | If unset, DuckDuckGo is used automatically |
| `GROQ_MODEL` | optional | Defaults to `llama-3.3-70b-versatile` |
| `LANGSMITH_TRACING` | optional | Set `true` to enable tracing |
| `LANGSMITH_API_KEY` | optional | Needed when tracing is enabled |
| `LANGSMITH_PROJECT` | optional | e.g. `capstone-research-assistant` |

> ⚠️ Never commit your `.env` file. It is already listed in `.gitignore`.

### 3. Run

**Web UI**
```bash
streamlit run app.py
```

**CLI**
```bash
python -m research_assistant "What are the latest developments in solid-state batteries?"
```

### 4. Run tests

```bash
pytest
```

The suite covers normal flows and failure cases (empty query, missing key, bad URL, search fallback).

## 🔭 Future Improvements

- Persistent history across sessions
- Export reports to PDF / Markdown
- Streaming responses in the UI
- Source quality scoring and deduplication by domain
- Support for more LLM providers

## 👤 Author

**Abdulsamad**, GitHub: [@neuralworklab-arch](https://github.com/neuralworklab-arch)

## 📄 License

Released under the [MIT License](LICENSE).
