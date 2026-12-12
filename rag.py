import os
import time

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

CHROMA_COLLECTION = "youtube_qa"
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
CHROMA_HOST = os.getenv("CHROMA_HOST")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))
CHROMA_SSL = os.getenv("CHROMA_SSL", "false").lower() == "true"
EMBEDDING_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-2.5-flash"

embeddings = GoogleGenerativeAIEmbeddings(
    model=EMBEDDING_MODEL,
    google_api_key=os.getenv("GEMINI_API_KEY"),
)


def get_vector_store() -> Chroma:
    """Connect to a remote Chroma server if configured, otherwise local ChromaDB."""
    if CHROMA_HOST:
        return Chroma(
            collection_name=CHROMA_COLLECTION,
            embedding_function=embeddings,
            host=CHROMA_HOST,
            port=CHROMA_PORT,
            ssl=CHROMA_SSL,
        )
    return Chroma(
        collection_name=CHROMA_COLLECTION,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )


def merge_transcript_snippets(
    transcript: list[dict],
    video_id: str,
    target_chars: int = 1000,
    overlap_snippets: int = 2,
) -> list[Document]:
    """Merge short transcript snippets into richer chunks while keeping timestamps."""
    non_empty = [
        snippet for snippet in transcript
        if snippet.get("text", "").strip()
    ]
    if not non_empty:
        return []

    merged_docs = []
    start_idx = 0
    total = len(non_empty)

    while start_idx < total:
        end_idx = start_idx
        char_count = 0
        texts = []

        while end_idx < total:
            text = non_empty[end_idx]["text"].strip()
            projected = char_count + len(text) + (1 if texts else 0)
            if texts and projected > target_chars:
                break
            texts.append(text)
            char_count = projected
            end_idx += 1

        first = non_empty[start_idx]
        last = non_empty[end_idx - 1]
        first_start = float(first.get("start") or 0)
        last_end = float(last.get("start") or 0) + float(last.get("duration") or 0)

        merged_docs.append(
            Document(
                page_content=" ".join(texts),
                metadata={
                    "video_id": video_id,
                    "start": first_start,
                    "duration": round(max(0.0, last_end - first_start), 3),
                },
            )
        )

        if end_idx >= total:
            break

        step = max(1, (end_idx - start_idx) - overlap_snippets)
        start_idx += step

    return merged_docs


def add_documents_with_retry(vector_store, documents, ids, max_retries: int = 5) -> None:
    """Insert document batches into ChromaDB with exponential backoff on rate limits."""
    for attempt in range(max_retries):
        try:
            vector_store.add_documents(documents=documents, ids=ids)
            return
        except Exception as exc:
            error_message = str(exc)
            is_rate_limit = "429" in error_message or "RESOURCE_EXHAUSTED" in error_message
            if not is_rate_limit or attempt == max_retries - 1:
                raise

            wait_time = 2 ** (attempt + 1)
            print(f"Rate limit reached. Retrying in {wait_time} seconds...")
            time.sleep(wait_time)


def create_vector_store(
    transcript: list[dict],
    video_id: str,
    replace_existing: bool = False,
) -> Chroma:
    """Merge, chunk, and index any missing chunks for a video into ChromaDB."""
    documents = merge_transcript_snippets(transcript, video_id)
    if not documents:
        raise ValueError("Transcript is empty.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise ValueError("Transcript is empty.")

    print("Total chunks to embed:", len(chunks))

    chunk_ids = [f"{video_id}_{i}" for i in range(len(chunks))]
    vector_store = get_vector_store()

    if replace_existing:
        vector_store.delete(where={"video_id": video_id})

    # Skip chunks already present so interrupted indexing can resume safely.
    existing_docs = vector_store.get(where={"video_id": video_id}, include=[])
    existing_ids = set(existing_docs["ids"])

    missing_chunks = []
    missing_ids = []
    for chunk, chunk_id in zip(chunks, chunk_ids):
        if chunk_id not in existing_ids:
            missing_chunks.append(chunk)
            missing_ids.append(chunk_id)

    if not missing_chunks:
        print("Video already fully indexed.")
        return vector_store

    print("Total chunks:", len(chunks))
    print("Already indexed:", len(existing_ids))
    print("Remaining chunks:", len(missing_chunks))

    batch_size = 20
    for start in range(0, len(missing_chunks), batch_size):
        batch_chunks = missing_chunks[start : start + batch_size]
        batch_ids = missing_ids[start : start + batch_size]
        add_documents_with_retry(vector_store, batch_chunks, batch_ids)

        embedded_count = min(start + batch_size, len(missing_chunks))
        print(f"Embedded {embedded_count}/{len(missing_chunks)} remaining chunks")

    print("Video indexing completed successfully!")
    return vector_store


def create_retriever(vector_store: Chroma, video_id: str):
    """Create an MMR retriever scoped to a single video."""
    return vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 3,
            "fetch_k": 10,
            "lambda_mult": 0.5,
            "filter": {"video_id": video_id},
        },
    )


def create_all_videos_retriever(vector_store: Chroma):
    """Create a similarity retriever across all indexed videos."""
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5},
    )


def create_rag_chain():
    """Build the streaming QA chain that answers strictly from retrieved context."""
    model = ChatGoogleGenerativeAI(
        model=CHAT_MODEL,
        streaming=True,
        timeout=60,
        max_retries=2,
        google_api_key=os.getenv("GEMINI_API_KEY"),
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an educational video assistant.\n\n"
            "Answer the user's question using only the provided context.\n\n"
            "If the answer is not available in the context, clearly say that "
            "the video does not provide this information.",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "Context:\n{context}\n\nQuestion:\n{question}"),
    ])

    return prompt | model | StrOutputParser()


def create_question_rewriter():
    """Build a chain that turns follow-up questions into standalone queries."""
    model = ChatGoogleGenerativeAI(
        model=CHAT_MODEL,
        google_api_key=os.getenv("GEMINI_API_KEY"),
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a question rewriting assistant.\n\n"
            "Convert the user's latest question into a standalone question using "
            "the conversation history to resolve references such as it, they, "
            "this, or that.\n\n"
            "Do not answer the question. If the question is already clear, "
            "return it without changing its meaning.",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "Latest question: {question}"),
    ])

    return prompt | model | StrOutputParser()


def get_video_ids(vector_store: Chroma) -> list[str]:
    """Return sorted unique video IDs currently stored in ChromaDB."""
    result = vector_store.get(include=["metadatas"])
    video_ids = {
        metadata["video_id"]
        for metadata in (result.get("metadatas") or [])
        if metadata and "video_id" in metadata
    }
    return sorted(video_ids)
