# Research Assistant — High-Level Architecture

> **Capstone Option 3** · Multi-step web research agent that gathers evidence, synthesizes findings, and cites verified sources.

---

## 1. High-Level System Architecture & Data Flow

```text
+------------------------------------------------------------------------------+
|                            PRESENTATION LAYER                                |
|                                                                              |
|   +-------------------------------+    +---------------------------------+   |
|   |   Streamlit UI (app.py)       |    |   CLI Entrypoint (agent.py)     |   |
|   |   - Query input & Run button  |    |   - python -m research_assistant|   |
|   |   - Report, Sources & Steps   |    |   - Terminal smoke testing      |   |
|   +---------------+---------------+    +----------------+----------------+   |
+-------------------|-------------------------------------|--------------------+
                    |                                     |
                    v                                     v
+------------------------------------------------------------------------------+
|                   CORE PIPELINE (src/research_assistant)                      |
|                                                                              |
|   +----------------------------------------------------------------------+   |
|   |  Config & Validation (config.py)                                     |   |
|   |  - Loads .env, validates query & GROQ_API_KEY, sets LangSmith flags  |   |
|   +------------------+--------------------------------+------------------+   |
|                      |                                |                      |
|         [Invalid key / empty]                    [Valid config]              |
|                      |                                |                      |
|                      v                                v                      |
|   +-------------------------+      +-------------------------------------+   |
|   | Graceful Error Result   |      | Core Prompt (prompts.py)            |   |
|   +-------------------------+      | - Role, evidence boundary, [n] cite |   |
|                                    +------------------+------------------+   |
|                                                       |                      |
|                                                       v                      |
|   +----------------------------------------------------------------------+   |
|   |  LangGraph Agent Loop (agent.py: create_agent + ChatGroq)            |   |
|   |  - Guardrail Middleware: ModelCallLimit(8) & ToolCallLimit(6)        |   |
|   |  - Recursion limit: 16                                               |   |
|   +----+------------------------+-------------------------+--------------+   |
|        |                        |                         |                  |
|        | (1) LLM calls          | (2) Tool calls          | (3) Final state  |
|        v                        v                         v                  |
|   +----------------+   +--------------------+   +------------------------+   |
|   | Groq API       |   | Tool Layer         |   | Source Verifier        |   |
|   | (ChatGroq)     |   | (tools.py)         |   | - Extracts tool URLs   |   |
|   +----------------+   +----+----------+----+   | - Builds ResearchResult|   |
|                             |          |        +-----------+------------+   |
|                             |          |                    |                |
|        +--------------------+          +----------+         |                |
|        v                                          v         v                |
|   +-------------------------------+    +--------------------+                |
|   | web_search(query)             |    | fetch_webpage(url) |                |
|   | 1. Tavily API (if key set)    |    | - httpx (10s)      |                |
|   | 2. DuckDuckGo (auto fallback) |    | - BS4 text extract |                |
|   | -> Top 5, 500-char snippets   |    | -> Max 3,000 chars |                |
|   +-------------------------------+    +--------------------+                |
+------------------------------------------------------------------------------+
                                     |
                                     | (Async trace spans: prompts, tools, timings)
                                     v
+------------------------------------------------------------------------------+
|                              OBSERVABILITY                                   |
|   LangSmith Tracing (LANGSMITH_TRACING=true / LANGCHAIN_TRACING_V2=true)     |
+------------------------------------------------------------------------------+
```

---

## 2. Agent Reason / Act Loop (Sequence Flow)

```text
User       Streamlit / CLI     Agent (LangGraph)       ChatGroq      web_search / fetch     LangSmith
 |                |                    |                   |                  |                 |
 |-- Query ------>|                    |                   |                  |                 |
 |                |-- Validate ------->|                   |                  |                 |
 |                |   (key & query)    |                   |                  |                 |
 |                |                    |-- Start trace ---------------------------------------->|
 |                |                    |                   |                  |                 |
 |   +== Loop (bounded: max 8 model calls, max 6 tool calls, recursion_limit=16) ============+  |
 |   |            |                    |                   |                  |              |  |
 |   |            |                    |-- Prompt + msgs ->|                  |              |  |
 |   |            |                    |<-- Tool call(s) --|                  |              |  |
 |   |            |                    |                   |                  |              |  |
 |   |            |                    |-- web_search(q) or fetch_webpage --->|              |  |
 |   |            |                    |<-- Normalized snippets / excerpt ----|              |  |
 |   |            |                    |-- Log model & tool spans -------------------------->|  |
 |   +=======================================================================================+  |
 |                |                    |                   |                  |                 |
 |                |                    |-- Prompt + evidence                  |                 |
 |                |                    |   gathered ------>|                  |                 |
 |                |                    |<-- Cited report --|                  |                 |
 |                |<-- Final state ----|                   |                  |                 |
 |                |                    |                   |                  |                 |
 |                |-- Extract & verify |                   |                  |                 |
 |                |   observed URLs    |                   |                  |                 |
 |<-- Render -----|                    |                   |                  |                 |
 |   Report +     |                    |                   |                  |                 |
 |   Sources +    |                    |                   |                  |                 |
 |   Steps        |                    |                   |                  |                 |
```

---

## 3. Architecture Review Breakdown (Phase 4 Checklist)

### Inputs & Outputs
- **Inputs**:
  - `query` (`str`): Natural-language research question or topic.
  - Runtime config from `.env`: `GROQ_API_KEY` (required), `GROQ_MODEL`, optional `TAVILY_API_KEY`, optional LangSmith tracing env vars.
- **Outputs (`ResearchResult`)**:
  - `answer` (`str`): Grounded Markdown report (`Summary`, `Key Findings` with `[n]` citations, `Evidence Gaps & Caveats`, `Sources`).
  - `sources` (`list[dict]`): Deduplicated sources actually observed in tool outputs (`title`, `url`, `snippet`, `provider`).
  - `steps` (`list[ResearchStep]`): Sequence of tool calls and outputs for transparency.
  - `error` (`str | None`): Graceful error message if validation or execution fails.

### Components
| Component | Module | Responsibility |
| --- | --- | --- |
| **Config Loader** | `config.py` | Loads `.env`, configures LangSmith tracing flags, validates `GROQ_API_KEY`. |
| **Core Prompt** | `prompts.py` | Enforces researcher role, strict evidence boundary, citation format, and insufficient-evidence behavior. |
| **Search & Fetch Tools** | `tools.py` | `web_search` (Tavily primary with DuckDuckGo fallback) and `fetch_webpage` (HTTP + HTML extraction with character caps). |
| **Agent Loop** | `agent.py` | Builds `create_agent` with `ChatGroq`, call-limit middleware, and extracts verified sources from `ToolMessage` outputs. |
| **User Interface** | `app.py` | Minimal Streamlit app: input box, Run button, rendered report, source links, and expandable tool trace. |

### Data Flow
1. User submits a query in Streamlit (or CLI).
2. `config.py` checks environment configuration and enables LangSmith tracing if configured.
3. `agent.py` starts a bounded `create_agent` ReAct loop on LangGraph with `RESEARCH_SYSTEM_PROMPT`.
4. `ChatGroq` issues targeted `web_search` calls (and optional `fetch_webpage` calls for deeper evidence).
5. Tool results return normalized, truncated text with explicit URLs back into the graph state.
6. Once enough evidence is gathered (or the call budget is reached), `ChatGroq` synthesizes the final cited Markdown answer.
7. Post-processing extracts all URLs actually seen in tool outputs so the UI displays verified sources alongside the report.

### State and Memory
- **Per-run state**: Stored transiently in LangGraph `messages` state during a single research execution.
- **Session state**: Stored in Streamlit `st.session_state.history` for the active browser session so users can review previous runs without a database.

### Riskiest Parts & Mitigations
1. **Runaway Agent Loops / Excessive Tool Calls**: Mitigated with `ModelCallLimitMiddleware(run_limit=8)`, `ToolCallLimitMiddleware(run_limit=6)`, `recursion_limit=16`, and tight tool docstrings.
2. **Hallucinated Citations**: Mitigated by strict prompt instructions forbidding uncited or invented URLs, plus extracting tool-observed URLs directly from `ToolMessage` results.
3. **Context Overflow**: Mitigated by capping `web_search` to 5 results (500-char snippets) and truncating `fetch_webpage` text to 3,000 characters.
4. **Search Key / Network Failures**: Mitigated by automatic Tavily → DuckDuckGo fallback and graceful error returns on empty inputs, missing keys, or timeouts.
