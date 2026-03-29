from typing import List, Dict

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

from app.retrieval.retriever import retrieve_chunks
from app.graph.state import RAGState
from app.config.config import GEMINI_API_KEY, GEMINI_MODEL

# Chroma L2 distance threshold – chunks above this are considered irrelevant.
RELEVANCE_THRESHOLD = 1.5


def rewrite_query_node(state: RAGState) -> dict:
    """Rewrite follow-up questions into standalone queries using chat history."""
    question = state["question"]
    chat_history = state.get("chat_history", [])

    if not chat_history:
        return {"search_question": question}

    history_text = "\n".join(
        f"{msg['role']}: {msg['content']}" for msg in chat_history[-6:]
    )

    rewrite_prompt = (
        "Given the conversation history and a follow-up question, rewrite the "
        "follow-up as a standalone question that can be understood without the "
        "history. If the question is already self-contained, return it as-is. "
        "Only return the rewritten question, nothing else.\n\n"
        f"Conversation history:\n{history_text}\n\n"
        f"Follow-up question: {question}\n\nStandalone question:"
    )

    llm = ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GEMINI_API_KEY,
    )
    response = llm.invoke([HumanMessage(content=rewrite_prompt)])
    content = response.content
    if isinstance(content, list):
        content = "".join(
            part["text"] for part in content
            if isinstance(part, dict) and "text" in part
        )
    rewritten = content.strip() if content else question

    return {"search_question": rewritten}


def retrieve_node(state: RAGState, collection) -> dict:
    """Retrieve relevant chunks from ChromaDB."""
    search_q = state.get("search_question", state["question"])
    chunks = retrieve_chunks(collection, search_q)
    return {"retrieved_docs": chunks}


def grade_relevance_node(state: RAGState) -> dict:
    """Filter out docs with high distance (low relevance)."""
    docs = state.get("retrieved_docs", [])

    if not docs:
        return {"has_relevant_docs": False, "retrieved_docs": []}

    relevant = [
        d for d in docs
        if d.get("distance", float("inf")) < RELEVANCE_THRESHOLD
    ]

    if not relevant:
        return {"has_relevant_docs": False, "retrieved_docs": []}

    return {"has_relevant_docs": True, "retrieved_docs": relevant}


def build_sources(state: RAGState) -> List[Dict]:
    """Extract source metadata from retrieved docs for the response."""
    sources = []
    for doc in state.get("retrieved_docs", []):
        meta = doc.get("metadata", {})
        sources.append({
            "section_title": meta.get("section_title", ""),
            "summary": meta.get("summary", ""),
            "distance": doc.get("distance"),
        })
    return sources
