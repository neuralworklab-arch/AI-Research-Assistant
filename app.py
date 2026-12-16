"""Multi-turn Streamlit Chat UI for Capstone Option 3: Research Assistant."""

from __future__ import annotations

import os
import sys
from dataclasses import asdict
from pathlib import Path

import streamlit as st

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from research_assistant.agent import run_research
from research_assistant.config import load_settings
from research_assistant.storage import ChatMessage, ChatStore

EXAMPLE_QUERIES = [
    "What are the key differences between LangGraph and CrewAI for multi-agent systems?",
    "Summarize recent open-weights LLM benchmarks on Groq hardware.",
    "What are best practices for evaluating RAG hallucinations in production?",
]

_SELECTION_POPUP_CSS = """
#ra-ask-float-btn {
    position: fixed;
    z-index: 999999;
    display: none;
    align-items: center;
    gap: 6px;
    padding: 6px 12px;
    border-radius: 999px;
    border: 1px solid rgba(59, 130, 246, 0.45);
    background: #1d4ed8;
    color: #ffffff;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 12.5px;
    font-weight: 600;
    line-height: 1.2;
    cursor: pointer;
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.35);
    transition: transform 0.12s ease, background 0.12s ease;
    user-select: none;
}
#ra-ask-float-btn:hover {
    background: #2563eb;
    transform: translateY(-1px);
}
.ra-assistant-marker {
    display: none;
}
"""

_SELECTION_POPUP_JS = """
export default function(component) {
    const { setTriggerValue, data } = component;

    let btn = document.getElementById("ra-ask-float-btn");
    if (!btn) {
        btn = document.createElement("button");
        btn.id = "ra-ask-float-btn";
        btn.type = "button";
        btn.textContent = "💬 Ask Question";
        document.body.appendChild(btn);
    }

    let pendingText = "";

    const hideButton = () => {
        btn.style.display = "none";
        pendingText = "";
    };

    const findAssistantContainer = (node) => {
        if (!node) return null;
        const el = node.nodeType === Node.TEXT_NODE ? node.parentElement : node;
        if (!el || typeof el.closest !== "function") return null;
        const chatMsg = el.closest('[data-testid="stChatMessage"]');
        if (!chatMsg) return null;
        return chatMsg.querySelector(".ra-assistant-marker") ? chatMsg : null;
    };

    const updateSelectionPopup = () => {
        const sel = window.getSelection();
        if (!sel || sel.isCollapsed || sel.rangeCount === 0) {
            hideButton();
            return;
        }
        const text = sel.toString().trim();
        if (text.length < 2) {
            hideButton();
            return;
        }
        const anchorMsg = findAssistantContainer(sel.anchorNode);
        const focusMsg = findAssistantContainer(sel.focusNode);
        if (!anchorMsg && !focusMsg) {
            hideButton();
            return;
        }

        const range = sel.getRangeAt(0);
        let rect = range.getBoundingClientRect();
        if ((!rect || (rect.width === 0 && rect.height === 0)) && range.getClientRects().length > 0) {
            rect = range.getClientRects()[0];
        }
        if (!rect || (rect.width === 0 && rect.height === 0)) {
            hideButton();
            return;
        }

        pendingText = text;
        btn.style.display = "inline-flex";
        const btnWidth = btn.offsetWidth || 130;
        const left = Math.min(
            window.innerWidth - btnWidth - 10,
            Math.max(10, rect.left + rect.width / 2 - btnWidth / 2)
        );
        const top = rect.top > 48 ? rect.top - 40 : Math.min(window.innerHeight - 44, rect.bottom + 8);
        btn.style.left = `${left}px`;
        btn.style.top = `${top}px`;
    };

    const onMouseUp = () => setTimeout(updateSelectionPopup, 15);
    const onKeyUp = () => setTimeout(updateSelectionPopup, 15);
    const onScroll = () => hideButton();

    const onBtnMouseDown = (e) => {
        e.preventDefault();
        e.stopPropagation();
    };

    const onBtnClick = (e) => {
        e.preventDefault();
        e.stopPropagation();
        if (!pendingText) return;
        const selected = pendingText;
        hideButton();
        const sel = window.getSelection();
        if (sel) sel.removeAllRanges();
        setTriggerValue("ask_payload", { text: selected, nonce: Date.now() });
        setTimeout(() => {
            const textarea = document.querySelector('textarea[data-testid="stChatInputTextArea"]');
            if (textarea) textarea.focus();
        }, 180);
    };

    document.addEventListener("mouseup", onMouseUp);
    document.addEventListener("keyup", onKeyUp);
    window.addEventListener("scroll", onScroll, true);
    btn.addEventListener("mousedown", onBtnMouseDown);
    btn.addEventListener("click", onBtnClick);

    if (data && data.focus_nonce) {
        setTimeout(() => {
            const textarea = document.querySelector('textarea[data-testid="stChatInputTextArea"]');
            if (textarea) textarea.focus();
        }, 120);
    }

    return () => {
        document.removeEventListener("mouseup", onMouseUp);
        document.removeEventListener("keyup", onKeyUp);
        window.removeEventListener("scroll", onScroll, true);
        btn.removeEventListener("mousedown", onBtnMouseDown);
        btn.removeEventListener("click", onBtnClick);
    };
}
"""


@st.cache_resource
def _get_selection_popup_component():
    return st.components.v2.component(
        "ra_selection_ask_popup",
        css=_SELECTION_POPUP_CSS,
        js=_SELECTION_POPUP_JS,
        isolate_styles=False,
    )


def get_chat_store() -> ChatStore:
    """Return the SQLite chat history store."""
    return ChatStore()


def _ensure_active_session(store: ChatStore) -> str:
    """Ensure a valid active chat session exists and return its ID."""
    active_id = st.session_state.get("active_session_id")
    if active_id and store.get_session(active_id) is not None:
        return active_id

    sessions = store.list_sessions()
    if sessions:
        st.session_state["active_session_id"] = sessions[0].id
        return sessions[0].id

    created = store.create_session()
    st.session_state["active_session_id"] = created.id
    return created.id


def _render_assistant_details(sources: list[dict], steps: list[dict]) -> None:
    if sources:
        with st.expander(f"Verified Sources Observed ({len(sources)})", expanded=False):
            for src in sources:
                st.markdown(f"**[{src['index']}] [{src['title']}]({src['url']})**")
                if src.get("snippet"):
                    st.caption(src["snippet"])

    if steps:
        with st.expander(f"Agent Steps & Tool Calls ({len(steps)})", expanded=False):
            for step_num, step in enumerate(steps, start=1):
                st.markdown(f"**Step {step_num}: `{step['tool_name']}`**")
                st.json(step.get("tool_input", {}))
                if step.get("output_preview"):
                    st.text(step["output_preview"])


def _render_message(msg: ChatMessage) -> None:
    with st.chat_message(msg.role):
        if msg.role == "user":
            if msg.quoted_text:
                preview = msg.quoted_text.replace("\n", " ").strip()
                if len(preview) > 220:
                    preview = preview[:217].rstrip() + "..."
                st.caption(f"Asking about selected text: “{preview}”")
            st.markdown(msg.content)
        else:
            st.markdown('<span class="ra-assistant-marker"></span>', unsafe_allow_html=True)
            if msg.error:
                st.error(msg.error)
            else:
                st.markdown(msg.content)
                _render_assistant_details(msg.sources, msg.steps)


def _sync_streamlit_secrets() -> None:
    """Copy top-level Streamlit Cloud secrets into os.environ when present."""
    try:
        for key, value in st.secrets.items():
            if isinstance(value, (str, int, float, bool)) and str(key) not in os.environ:
                os.environ[str(key)] = str(value)
    except Exception:
        pass


def main() -> None:
    st.set_page_config(
        page_title="Research Assistant — Capstone Option 3",
        page_icon="🔎",
        layout="wide",
    )

    _sync_streamlit_secrets()
    settings = load_settings()
    store = get_chat_store()
    active_session_id = _ensure_active_session(store)
    messages = store.get_messages(active_session_id)

    with st.sidebar:
        if st.button("＋ New Chat", type="primary", use_container_width=True):
            # Reuse an empty session if the current one has no messages yet.
            if messages:
                new_sess = store.create_session()
                st.session_state["active_session_id"] = new_sess.id
            st.session_state.pop("quoted_text", None)
            st.rerun()

        st.subheader("Chat History")
        sessions = store.list_sessions()
        if not sessions:
            st.caption("No chats yet.")
        else:
            for sess in sessions:
                is_active = sess.id == active_session_id
                col_title, col_del = st.columns([0.82, 0.18], gap="small")
                with col_title:
                    label = f"💬 {sess.title}" if is_active else sess.title
                    if st.button(
                        label,
                        key=f"select_chat_{sess.id}",
                        type="primary" if is_active else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state["active_session_id"] = sess.id
                        st.session_state.pop("quoted_text", None)
                        st.rerun()
                with col_del:
                    if st.button("🗑️", key=f"delete_chat_{sess.id}", help="Delete chat"):
                        store.delete_session(sess.id)
                        if is_active:
                            st.session_state.pop("active_session_id", None)
                            st.session_state.pop("quoted_text", None)
                        st.rerun()

        st.divider()
        with st.expander("Configuration", expanded=False):
            st.markdown(f"**Model:** `{settings.groq_model}`")
            st.markdown(f"**Fallback / Summary Model:** `{settings.groq_summary_model}`")
            st.markdown(f"**Search:** {settings.search_backend}")
            tracing_label = (
                f"ON (`{settings.langsmith_project}`)" if settings.tracing_enabled else "OFF"
            )
            st.markdown(f"**LangSmith Tracing:** {tracing_label}")
            if not settings.groq_api_key or settings.groq_api_key == "your_groq_api_key_here":
                st.warning("Set `GROQ_API_KEY` in `.env` before running a query.")

    st.title("Research Assistant")
    st.caption(
        "Multi-turn web research agent with verified citations. Highlight any text in a response to ask a follow-up question."
    )

    if not messages:
        st.info("Ask any research question below, or start with an example:")
        cols = st.columns(len(EXAMPLE_QUERIES))
        for idx, sample in enumerate(EXAMPLE_QUERIES):
            with cols[idx]:
                if st.button(sample, key=f"example_{idx}", use_container_width=True):
                    st.session_state["pending_prompt"] = sample
                    st.rerun()

    for msg in messages:
        _render_message(msg)

    # Mount the text-selection floating "Ask Question" popup listener.
    selection_popup = _get_selection_popup_component()
    popup_result = selection_popup(
        data={"focus_nonce": st.session_state.get("last_ask_nonce")},
        on_ask_payload_change=lambda: None,
    )
    ask_payload = getattr(popup_result, "ask_payload", None)
    if isinstance(ask_payload, dict) and ask_payload.get("text"):
        nonce = ask_payload.get("nonce")
        if nonce != st.session_state.get("last_ask_nonce"):
            st.session_state["last_ask_nonce"] = nonce
            st.session_state["quoted_text"] = str(ask_payload["text"]).strip()
            st.rerun()

    quoted_text = st.session_state.get("quoted_text", "").strip()
    if quoted_text:
        preview = quoted_text.replace("\n", " ")
        if len(preview) > 180:
            preview = preview[:177].rstrip() + "..."
        q_col, exp_col, clr_col = st.columns([0.7, 0.18, 0.12], gap="small")
        with q_col:
            st.info(f"**Asking about selected text:** “{preview}”")
        with exp_col:
            if st.button("Explain this", key="explain_selected_btn", use_container_width=True):
                st.session_state["pending_prompt"] = "Explain this part in more detail with sources."
                st.rerun()
        with clr_col:
            if st.button("✕", key="clear_quote_btn", help="Clear selected text", use_container_width=True):
                st.session_state.pop("quoted_text", None)
                st.rerun()

    typed_prompt = st.chat_input("Ask a research question or follow-up in this chat...")
    pending_prompt = st.session_state.pop("pending_prompt", None)
    prompt = (typed_prompt or pending_prompt or "").strip()

    if prompt:
        active_quote = st.session_state.pop("quoted_text", None)
        prior_history = [
            {"role": m.role, "content": m.content}
            for m in messages
            if not m.error and m.content.strip()
        ]

        user_msg = store.add_message(
            active_session_id,
            role="user",
            content=prompt,
            quoted_text=active_quote,
        )
        _render_message(user_msg)

        with st.chat_message("assistant"):
            with st.spinner("Searching the web and synthesizing grounded findings..."):
                result = run_research(
                    prompt,
                    settings=settings,
                    chat_history=prior_history,
                    quoted_text=active_quote,
                )

            step_dicts = [asdict(step) for step in result.steps]
            store.add_message(
                active_session_id,
                role="assistant",
                content=result.answer if result.ok else "",
                sources=result.sources,
                steps=step_dicts,
                error=result.error,
            )

        st.rerun()


if __name__ == "__main__":
    main()
