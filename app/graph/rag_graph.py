from langgraph.graph import StateGraph, END

from app.graph.state import RAGState
from app.graph.nodes import rewrite_query_node, retrieve_node, grade_relevance_node

FALLBACK_MESSAGE = (
    "I don't have knowledge on that topic based on the documents I've been provided."
)


def build_rag_graph(collection):
    """Build and compile the LangGraph RAG workflow.

    Nodes:
        rewrite   → rewrite follow-up questions using chat history
        retrieve  → query ChromaDB
        grade     → filter by relevance threshold
        generate  → placeholder (actual streaming done at service layer)
        fallback  → "I don't know" response

    The graph is intentionally modular — add nodes (hallucination
    checker, etc.) by inserting edges without touching existing nodes.
    """

    def rewrite(state: RAGState) -> dict:
        return rewrite_query_node(state)

    def retrieve(state: RAGState) -> dict:
        return retrieve_node(state, collection)

    def grade(state: RAGState) -> dict:
        return grade_relevance_node(state)

    def route_after_grade(state: RAGState) -> str:
        return "generate" if state.get("has_relevant_docs") else "fallback"

    def generate(state: RAGState) -> dict:
        # Actual LLM streaming is handled by the service layer.
        # This node just signals that generation should proceed.
        return {"answer": "__STREAM__"}

    def fallback(state: RAGState) -> dict:
        return {"answer": FALLBACK_MESSAGE, "sources": []}

    graph = StateGraph(RAGState)
    graph.add_node("rewrite", rewrite)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade", grade)
    graph.add_node("generate", generate)
    graph.add_node("fallback", fallback)

    graph.set_entry_point("rewrite")
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges(
        "grade",
        route_after_grade,
        {"generate": "generate", "fallback": "fallback"},
    )
    graph.add_edge("generate", END)
    graph.add_edge("fallback", END)

    return graph.compile()
