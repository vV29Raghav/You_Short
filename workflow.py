import logging
import os
import sqlite3
from typing import TypedDict

import httpx
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy, default_retry_on

from rag import create_question_rewriter, create_rag_chain, get_vector_store

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

RELEVANCE_THRESHOLD = 0.52
MAX_HISTORY_MESSAGES = 10
CHECKPOINT_DB = os.getenv("CHECKPOINT_DB", "checkpoints.sqlite")


class RAGState(TypedDict):
    """Shared state passed across nodes in the RAG workflow."""

    question: str
    standalone_question: str
    chat_history: list
    retrieved_docs: list
    video_id: str | None
    has_relevant_context: bool
    answer: str
    sources: list


def should_retry(exc: Exception) -> bool:
    """Retry transient network/5xx errors as well as 429 rate-limit errors."""
    error_text = str(exc)
    if "429" in error_text or "RESOURCE_EXHAUSTED" in error_text:
        return True
    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429:
        return True
    return default_retry_on(exc)


def rewrite_question(state: RAGState) -> dict:
    """Rewrite follow-up questions into standalone search queries using history."""
    print("\nRewriting question...")
    rewriter = create_question_rewriter()
    rewritten = rewriter.invoke({
        "chat_history": state.get("chat_history", []),
        "question": state["question"],
    })
    standalone_question = rewritten.strip() or state["question"]
    print("Rewritten question:", standalone_question)
    return {"standalone_question": standalone_question}


def retrieve_documents(state: RAGState) -> dict:
    """Fetch transcript chunks from ChromaDB above the relevance threshold."""
    print("\nRetrieving documents...")
    vector_store = get_vector_store()
    search_filter = {"video_id": state["video_id"]} if state.get("video_id") else None

    results = vector_store.similarity_search_with_relevance_scores(
        state["standalone_question"],
        k=5,
        filter=search_filter,
    )
    retrieved_docs = [doc for doc, score in results if score >= RELEVANCE_THRESHOLD]

    print("Retrieved documents:", len(retrieved_docs))
    return {"retrieved_docs": retrieved_docs}


def check_relevance(state: RAGState) -> dict:
    """Record whether any retrieved chunks passed the relevance filter."""
    print("\nChecking retrieval relevance...")
    has_context = bool(state.get("retrieved_docs"))
    if has_context:
        print("Relevant documents found.")
    else:
        print("No sufficiently relevant documents found.")
    return {"has_relevant_context": has_context}


def route_after_retrieval(state: RAGState) -> str:
    """Route to answer generation when context exists, otherwise fallback."""
    return "generate_answer" if state["has_relevant_context"] else "fallback"


def generate_answer(state: RAGState) -> dict:
    """Generate an answer grounded in the retrieved transcript chunks."""
    rag_chain = create_rag_chain()
    context = "\n\n".join(doc.page_content for doc in state.get("retrieved_docs", []))

    try:
        answer = rag_chain.invoke({
            "context": context,
            "question": state["question"],
            "chat_history": state.get("chat_history", []),
        })
        return {"answer": answer}
    except Exception:
        logger.exception("Answer generation failed")
        raise


def fallback(state: RAGState) -> dict:
    """Return a safe response and clear sources when no relevant chunks match."""
    return {
        "answer": (
            "I couldn't find sufficiently relevant "
            "information in the indexed video transcripts."
        ),
        "sources": [],
    }


def update_chat_history(state: RAGState) -> dict:
    """Append the latest turn and keep only the most recent messages."""
    latest_turn = [
        HumanMessage(content=state["question"]),
        AIMessage(content=state["answer"]),
    ]
    current_history = state.get("chat_history", [])
    return {"chat_history": (current_history + latest_turn)[-MAX_HISTORY_MESSAGES:]}


def create_youtube_timestamp_url(video_id: str, start_time: float) -> str:
    """Build a direct YouTube watch URL pointing to the chunk's start time."""
    return f"https://www.youtube.com/watch?v={video_id}&t={int(start_time)}s"


def extract_chunk_text(content) -> str:
    """Normalize streamed message content (string or content-part list) to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


def create_sources(state: RAGState) -> dict:
    """Format retrieved chunks into source entries with YouTube timestamp links."""
    sources = []
    for doc in state.get("retrieved_docs", []):
        video_id = doc.metadata.get("video_id")
        if not video_id:
            continue

        start_time = doc.metadata.get("start") or 0
        duration = doc.metadata.get("duration") or 0
        sources.append({
            "video_id": video_id,
            "start_time": start_time,
            "duration": duration,
            "url": create_youtube_timestamp_url(video_id, start_time),
            "content": doc.page_content,
        })

    return {"sources": sources}


def create_workflow_builder() -> StateGraph:
    """Create the uncompiled RAG state graph with retry policies configured."""
    retry_policy = RetryPolicy(max_attempts=3, retry_on=should_retry)
    builder = StateGraph(RAGState)

    builder.add_node("rewrite_question", rewrite_question, retry_policy=retry_policy)
    builder.add_node("retrieve_documents", retrieve_documents, retry_policy=retry_policy)
    builder.add_node("check_relevance", check_relevance)
    builder.add_node("generate_answer", generate_answer, retry_policy=retry_policy)
    builder.add_node("fallback", fallback)
    builder.add_node("update_chat_history", update_chat_history)
    builder.add_node("create_sources", create_sources)

    builder.add_edge(START, "rewrite_question")
    builder.add_edge("rewrite_question", "retrieve_documents")
    builder.add_edge("retrieve_documents", "check_relevance")
    builder.add_conditional_edges(
        "check_relevance",
        route_after_retrieval,
        {
            "generate_answer": "generate_answer",
            "fallback": "fallback",
        },
    )
    builder.add_edge("generate_answer", "create_sources")
    builder.add_edge("create_sources", "update_chat_history")
    builder.add_edge("fallback", "update_chat_history")
    builder.add_edge("update_chat_history", END)
    return builder


def build_rag_workflow():
    """Compile the RAG workflow with a synchronous SQLite checkpointer."""
    builder = create_workflow_builder()
    # LangGraph executes nodes on worker threads, so disable SQLite's thread check.
    connection = sqlite3.connect(CHECKPOINT_DB, check_same_thread=False)
    checkpointer = SqliteSaver(connection)
    checkpointer.setup()
    return builder.compile(checkpointer=checkpointer)


def build_async_rag_workflow(checkpointer):
    """Compile the RAG workflow with an async checkpointer for web requests."""
    return create_workflow_builder().compile(checkpointer=checkpointer)


rag_workflow = build_rag_workflow()
