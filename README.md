Live Demo https://neuralarch-research.streamlit.app/

# Research Assistant (Capstone Option 3)

A multi-step **Research Assistant** built with **LangChain v1 / LangGraph (`create_agent`)**, **Groq (`ChatGroq`)**, **Tavily Search with automatic DuckDuckGo fallback**, **LangSmith tracing**, and a minimal **Streamlit** UI.

It searches the web, gathers and inspects evidence, synthesizes findings, and cites verified URLs observed during the run.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the ASCII architecture diagrams and Phase 4 Architecture Review.

---

## Features

- **Multi-Turn Persistent Chat & Sidebar History**: Continue follow-up conversations in the same chat thread, switch between saved chats in the left sidebar (`Chat History`), start `+ New Chat`, or delete old chats (persisted locally via SQLite in `.research_assistant_chats.db`).
- **Highlight-to-Ask Selection Popup**: Highlight any word or sentence inside an assistant response to trigger a floating **💬 Ask Question** popup button and ask targeted follow-up questions about that exact excerpt.
- **Bounded Multi-Step Agent Loop & Rate-Limit Resilience**: Uses LangChain v1 `create_agent` (compiled on LangGraph) with `ModelCallLimitMiddleware`, `ToolCallLimitMiddleware`, `ModelFallbackMiddleware`, and automatic single-shot `openai/gpt-oss-20b` summarization fallback on Groq `429` TPM limits.
- **Web Search with Zero-Key Fallback**: Uses **Tavily** when `TAVILY_API_KEY` is configured and automatically falls back to **DuckDuckGo (`ddgs`)** when unset or unavailable.
- **Webpage Verification**: Optional `fetch_webpage` tool extracts readable page text (capped at 3,000 characters to avoid context overflow).
- **Grounded Citations**: Core prompt enforces strict evidence boundaries and `[n]` inline citations backed by tool-observed URLs.
- **LangSmith Tracing**: Pre-wired via `.env` (`LANGSMITH_TRACING=true` / `LANGCHAIN_TRACING_V2=true`).
- **Graceful Failure Handling**: Clear error reporting for empty queries, missing `GROQ_API_KEY`, invalid URLs, or search outages.

---

## Setup

### 1. Create a virtual environment & install dependencies

Using `uv`:
```bash
uv venv .venv --python python3
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python -e ".[dev]"
```

Or using `pip`:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e ".[dev]"
```

### 2. Configure environment variables

Copy `.env.example` to `.env` and add your keys (never commit `.env`):

```bash
cp .env.example .env
```

Required:
- `GROQ_API_KEY`: Your Groq API key.

Optional:
- `GROQ_MODEL`: Primary reasoning model (e.g. `openai/gpt-oss-120b`).
- `GROQ_SUMMARY_MODEL`: Smaller fallback/summarization model used on rate limits (defaults to `openai/gpt-oss-20b`).
- `TAVILY_API_KEY`: Optional. If omitted, searches automatically use DuckDuckGo.
- `LANGSMITH_API_KEY` / `LANGCHAIN_API_KEY` and `LANGSMITH_TRACING=true` / `LANGCHAIN_TRACING_V2=true`: Enables LangSmith tracing for project `capstone-research-assistant`.

---

## Running the App

### Streamlit UI
```bash
.venv/bin/streamlit run app.py
```

### CLI Smoke Run
```bash
.venv/bin/python -m research_assistant "What are the main tradeoffs between LangGraph and CrewAI?"
```

### Automated Tests
```bash
.venv/bin/pytest -v
```

---

## Deploying to Streamlit Community Cloud

1. Push this repository (without `.env` or `.venv`) to GitHub.
2. Open [share.streamlit.io](https://share.streamlit.io), click **New app**, select your repository, branch `main`, and main file path `app.py`.
3. Under **Advanced settings → Secrets**, add your keys in TOML format:
   ```toml
   GROQ_API_KEY = "gsk_your_groq_key"
   GROQ_MODEL = "openai/gpt-oss-120b"
   GROQ_SUMMARY_MODEL = "openai/gpt-oss-20b"
   TAVILY_API_KEY = ""
   LANGCHAIN_TRACING_V2 = "true"
   LANGSMITH_TRACING = "true"
   LANGSMITH_API_KEY = ""
   LANGCHAIN_API_KEY = ""
   LANGSMITH_PROJECT = "capstone-research-assistant"
   LANGCHAIN_PROJECT = "capstone-research-assistant"
   ```
4. Click **Deploy** and update the live app URL below once deployed.

- **Live App:** *(Add your Streamlit URL here after deploying)*

---

## Project Structure

```text
research-assistant/
├── app.py                        # Minimal Streamlit UI
├── ARCHITECTURE.md               # ASCII system & sequence diagrams + design review
├── pyproject.toml                # Package metadata & dependencies
├── requirements.txt              # Frozen dependencies for reproducibility
├── .env.example                  # Template for API keys & LangSmith tracing
├── .gitignore                    # Keeps .env and caches out of Git
├── src/
│   └── research_assistant/
│       ├── __init__.py
│       ├── config.py             # Env loading, validation, LangSmith setup
│       ├── prompts.py            # Core grounded research & citation prompt
│       ├── tools.py              # web_search (Tavily + DDG fallback) & fetch_webpage
│       └── agent.py              # create_agent + ChatGroq pipeline & source verifier
└── tests/
    ├── test_tools.py             # Search fallback, formatting, webpage fetch tests
    └── test_agent.py             # Orchestration & graceful failure-case tests
```

---

## Next Improvements

- Add structured JSON/Pydantic output mode for programmatic downstream consumers.
- Persist research reports and citations to SQLite or Markdown exports.
- Add domain/date filtering controls in the Streamlit sidebar.
- Deploy to Streamlit Community Cloud with secrets configured in the dashboard.
