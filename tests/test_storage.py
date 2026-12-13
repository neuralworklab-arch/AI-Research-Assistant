"""Unit tests for persistent SQLite chat storage."""

from __future__ import annotations

from research_assistant.storage import ChatStore, DEFAULT_SESSION_TITLE


def test_chat_store_creates_lists_and_auto_titles_sessions(tmp_path) -> None:
    store = ChatStore(db_path=tmp_path / "chats.db")
    session = store.create_session()
    assert session.title == DEFAULT_SESSION_TITLE

    store.add_message(session.id, role="user", content="How does LangGraph handle cycles and state?")
    store.add_message(
        session.id,
        role="assistant",
        content="LangGraph models workflows as cyclic state graphs [1].",
        sources=[{"index": 1, "title": "LangGraph Docs", "url": "https://langchain-ai.github.io/langgraph/"}],
        steps=[{"tool_name": "web_search", "tool_input": {"query": "LangGraph cycles"}, "output_preview": "ok"}],
    )

    sessions = store.list_sessions()
    assert len(sessions) == 1
    assert sessions[0].title == "How does LangGraph handle cycles and state?"

    msgs = store.get_messages(session.id)
    assert len(msgs) == 2
    assert msgs[0].role == "user"
    assert msgs[1].role == "assistant"
    assert msgs[1].sources[0]["url"] == "https://langchain-ai.github.io/langgraph/"
    assert msgs[1].steps[0]["tool_name"] == "web_search"


def test_chat_store_preserves_quoted_text_and_deletes_cascade(tmp_path) -> None:
    store = ChatStore(db_path=tmp_path / "chats.db")
    s1 = store.create_session()
    s2 = store.create_session()

    store.add_message(
        s1.id,
        role="user",
        content="Can you clarify this?",
        quoted_text="cyclic state graphs",
    )
    store.add_message(s2.id, role="user", content="Second chat topic")

    msgs_s1 = store.get_messages(s1.id)
    assert len(msgs_s1) == 1
    assert msgs_s1[0].quoted_text == "cyclic state graphs"

    store.delete_session(s1.id)
    assert store.get_session(s1.id) is None
    assert store.get_messages(s1.id) == []
    assert len(store.list_sessions()) == 1
    assert store.list_sessions()[0].id == s2.id
