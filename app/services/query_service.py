import json
from typing import AsyncGenerator

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from app.config.config import GEMINI_API_KEY, GEMINI_MODEL
from app.graph.rag_graph import build_rag_graph
from app.graph.nodes import build_sources
from app.db.redis_connection import (
    create_session,
    get_chat_history,
    append_to_history,
)
from app.utils.tables import extract_markdown_tables

SYSTEM_PROMPT = """\
You are an expert insurance policy assistant. Answer questions based ONLY on \
the provided context from insurance policy documents.

Rules:
- Only use information present in the context. Do not fabricate facts.
- When the context contains numerical/tabular data (rates, premiums, ages, \
surrender values, etc.), present it as a **markdown table**.
- Be precise, concise, and helpful.
- If you are unsure or the context is insufficient, say so honestly.\
"""


def _build_messages(
    question: str, context_chunks: list, chat_history: list
) -> list:
    """Assemble the LangChain message list for the LLM."""
    messages = [SystemMessage(content=SYSTEM_PROMPT)]

    for msg in chat_history:
        cls = HumanMessage if msg["role"] == "user" else AIMessage
        messages.append(cls(content=msg["content"]))

    context_parts = []
    for i, chunk in enumerate(context_chunks):
        meta = chunk.get("metadata", {})
        title = meta.get("section_title", f"Section {i + 1}")
        context_parts.append(f"[{title}]\n{chunk['text']}")

    context_text = "\n\n---\n\n".join(context_parts)
    messages.append(HumanMessage(content=f"Context:\n{context_text}\n\nQuestion: {question}"))
    return messages


def _sse(event_type: str, payload) -> str:
    """Format a single SSE data line."""
    return f"data: {json.dumps({'type': event_type, **payload} if isinstance(payload, dict) else {'type': event_type, 'content': payload})}\n\n"


async def query_rag_stream(
    question: str,
    session_id: str | None,
    collection,
) -> AsyncGenerator[str, None]:
    """Run the RAG pipeline and yield SSE events.

    Event sequence:
        1. session  – {session_id, new_session}
        2. token*   – streamed answer tokens
        3. tables   – extracted table JSON (if any)
        4. sources  – retrieval source metadata
        5. done     – signals end of stream
    """

    # ── session handling ──────────────────────────────────────────────
    new_session = False
    if session_id is None:
        session_id = await create_session()
        new_session = True
        chat_history = []
    else:
        chat_history = await get_chat_history(session_id)
        if chat_history is None:
            # expired / invalid → transparent new session
            session_id = await create_session()
            new_session = True
            chat_history = []

    yield _sse("session", {"session_id": session_id, "new_session": new_session})

    try:
        # ── run LangGraph (retrieve + grade) ──────────────────────────────
        graph = build_rag_graph(collection)

        initial_state = {
            "question": question,
            "search_question": question,
            "chat_history": chat_history,
            "retrieved_docs": [],
            "has_relevant_docs": False,
            "answer": "",
            "sources": [],
        }

        result = await graph.ainvoke(initial_state)

        # ── fallback path ─────────────────────────────────────────────────
        if not result.get("has_relevant_docs"):
            fallback_msg = result.get("answer", "I don't have knowledge on that topic.")
            yield _sse("token", fallback_msg)
            yield _sse("sources", {"sources": []})
            yield _sse("done", {})

            await append_to_history(session_id, "user", question)
            await append_to_history(session_id, "assistant", fallback_msg)
            return

        # ── stream LLM generation ─────────────────────────────────────────
        sources = build_sources(result)
        messages = _build_messages(question, result["retrieved_docs"], chat_history)

        llm = ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            google_api_key=GEMINI_API_KEY,
            streaming=True,
        )

        full_answer = ""
        async for chunk in llm.astream(messages):
            token = chunk.content
            # content can be a list of dicts (e.g. [{"type":"text","text":"..."}])
            if isinstance(token, list):
                token = "".join(
                    part["text"] for part in token
                    if isinstance(part, dict) and "text" in part
                )
            if token:
                full_answer += token
                yield _sse("token", token)

        # ── extract tables (if any) ───────────────────────────────────
        tables = extract_markdown_tables(full_answer)
        if tables:
            yield _sse("tables", {"tables": tables})

        yield _sse("sources", {"sources": sources})
        yield _sse("done", {})

        # ── persist to session history ────────────────────────────────
        await append_to_history(session_id, "user", question)
        await append_to_history(session_id, "assistant", full_answer)

    except Exception as e:
        import traceback
        traceback.print_exc()
        yield _sse("error", {"message": str(e)})
