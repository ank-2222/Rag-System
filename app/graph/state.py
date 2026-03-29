from typing import TypedDict, List, Dict


class RAGState(TypedDict):
    question: str
    search_question: str
    chat_history: list
    retrieved_docs: List[Dict]
    has_relevant_docs: bool
    answer: str
    sources: List[Dict]
