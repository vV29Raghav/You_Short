import logging
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag import create_vector_store, get_vector_store, get_video_ids
from transcript import extract_video_id, get_transcript
from workflow import extract_chunk_text, rag_workflow

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY is missing from .env")

THREAD_FILE = Path("current_thread.txt")
SUMMARY_MODEL = "gemini-2.5-flash"

model = ChatGoogleGenerativeAI(model=SUMMARY_MODEL, google_api_key=api_key)
parser = StrOutputParser()
splitter = RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=300)

map_prompt = ChatPromptTemplate.from_template(
    "You are an expert educational summarizer.\n\n"
    "Summarize this section of a YouTube transcript in {language}.\n\n"
    "Preserve:\n"
    "- Important concepts\n"
    "- Explanations\n"
    "- Technical terms\n"
    "- Practical examples\n\n"
    "Do not invent information.\n\n"
    "Transcript:\n{chunk}"
)
reduce_prompt = ChatPromptTemplate.from_template(
    "You are an expert educational summarizer.\n\n"
    "Combine the following section summaries into one complete and "
    "well-structured video summary in {language}.\n\n"
    "Include:\n"
    "1. Main topic\n"
    "2. Detailed explanation\n"
    "3. Five key takeaways\n"
    "4. Important technical terms\n"
    "5. Practical examples\n"
    "6. Conclusion\n\n"
    "Avoid repetition and do not invent information.\n\n"
    "Section summaries:\n{summaries}"
)

map_chain = map_prompt | model | parser
reduce_chain = reduce_prompt | model | parser


def summarize_transcript(transcript: list[dict], language: str) -> str:
    """Summarize a transcript using a map-reduce pass over chunked text."""
    transcript_text = " ".join(snippet["text"] for snippet in transcript)
    chunks = splitter.split_text(transcript_text)
    if not chunks:
        raise ValueError("Transcript is empty.")

    print(f"\nTotal chunks: {len(chunks)}")
    chunk_summaries = []
    for index, chunk in enumerate(chunks, start=1):
        print(f"Summarizing chunk {index}/{len(chunks)}...")
        summary = map_chain.invoke({"chunk": chunk, "language": language})
        chunk_summaries.append(summary)

    print("\nCombining summaries...")
    return reduce_chain.invoke({
        "summaries": "\n\n".join(chunk_summaries),
        "language": language,
    })


def connect_vector_store():
    """Return a handle to the existing ChromaDB collection."""
    return get_vector_store()


def index_videos_from_input(transcript_cache: dict[str, list[dict]] | None = None):
    """Prompt for YouTube URLs and index their transcripts until the user types 'done'."""
    vector_store = None

    while True:
        url = input("\nEnter YouTube URL (or type 'done' to finish): ").strip()
        if url.lower() == "done":
            return vector_store

        if not url:
            print("Please enter a valid URL.")
            continue

        try:
            video_id = extract_video_id(url)
            print("\nExtracting transcript...")
            transcript = get_transcript(video_id)
            print("Transcript extracted successfully!")
            print("Transcript snippets:", len(transcript))

            if transcript_cache is not None:
                transcript_cache[video_id] = transcript

            print("\nCreating vector store...")
            vector_store = create_vector_store(transcript, video_id)
            print("Video processing completed!")
        except Exception as exc:
            print("Something went wrong:", exc)


def select_single_video(video_ids: list[str]) -> str | None:
    """Display available video IDs and return the user's selection."""
    print("\nAvailable videos:")
    for index, vid in enumerate(video_ids, start=1):
        print(f"{index}. {vid}")

    selected = input("\nSelect video number: ").strip()
    if not selected.isdigit():
        print("Invalid selection.")
        return None

    selected_index = int(selected) - 1
    if not (0 <= selected_index < len(video_ids)):
        print("Invalid selection.")
        return None

    return video_ids[selected_index]


def select_video_scope(video_ids: list[str]) -> tuple[bool, str | None]:
    """Ask whether to query one video or all videos; return (ok, selected_video_id)."""
    print("\n========== Q&A MODE ==========")
    print("1. Ask about a specific video")
    print("2. Ask across all videos")

    choice = input("\nEnter your choice: ").strip()
    if choice == "2":
        print("\nSearching across all videos...")
        return True, None

    if choice != "1":
        print("Invalid choice.")
        return False, None

    selected_id = select_single_video(video_ids)
    if selected_id is None:
        return False, None

    print("\nSearching within selected video...")
    return True, selected_id


def load_transcript_for_video(
    vector_store,
    video_id: str,
    transcript_cache: dict[str, list[dict]] | None = None,
) -> list[dict]:
    """Return transcript chunks from cache, YouTube, or stored ChromaDB documents."""
    if transcript_cache and video_id in transcript_cache:
        return transcript_cache[video_id]

    try:
        return get_transcript(video_id)
    except Exception:
        stored = vector_store.get(
            where={"video_id": video_id},
            include=["documents", "metadatas"],
        )
        entries = list(zip(
            stored.get("ids") or [],
            stored.get("documents") or [],
            stored.get("metadatas") or [],
        ))
        entries.sort(key=lambda item: (
            (item[2] or {}).get("start") or 0,
            int(item[0].rsplit("_", 1)[-1]) if "_" in item[0] and item[0].rsplit("_", 1)[-1].isdigit() else 0,
        ))
        chunks = [
            {
                "text": doc,
                "start": (meta or {}).get("start") or 0,
                "duration": (meta or {}).get("duration") or 0,
            }
            for _, doc, meta in entries
            if doc and doc.strip()
        ]
        if not chunks:
            raise ValueError(f"No transcript found for video '{video_id}'.")
        return chunks


def run_summarization_flow(
    vector_store,
    video_ids: list[str],
    transcript_cache: dict[str, list[dict]] | None = None,
) -> None:
    """Interactively summarize a selected indexed video."""
    print("\n========== SUMMARIZE VIDEO ==========")
    selected_id = select_single_video(video_ids)
    if selected_id is None:
        return

    language = input("\nEnter summary language (default: English): ").strip() or "English"
    try:
        transcript = load_transcript_for_video(vector_store, selected_id, transcript_cache)
        summary = summarize_transcript(transcript, language)
        print("\n========== SUMMARY ==========")
        print(summary)
    except Exception:
        logging.exception("Summarization failed")
        print("\nSomething went wrong while generating the summary.")


def load_or_create_thread_id() -> str:
    """Resume the last conversation thread ID or create and persist a new one."""
    if THREAD_FILE.exists():
        thread_id = THREAD_FILE.read_text().strip()
        if thread_id:
            return thread_id

    thread_id = str(uuid.uuid4())
    THREAD_FILE.write_text(thread_id)
    return thread_id


def create_new_thread_config() -> dict:
    """Generate a fresh thread ID, save it to disk, and return a LangGraph config."""
    thread_id = str(uuid.uuid4())
    THREAD_FILE.write_text(thread_id)
    return {"configurable": {"thread_id": thread_id}}


def display_sources(sources: list[dict]) -> None:
    """Print source timestamps, links, and transcript snippets for an answer."""
    if not sources:
        print("\nNo relevant sources found.")
        return

    print("\n========== SOURCES ==========")
    for index, source in enumerate(sources, start=1):
        start_time = source["start_time"]
        minutes, seconds = divmod(int(start_time), 60)

        print(f"\nSource {index}")
        print("Video ID:", source["video_id"])
        print(f"Timestamp: {minutes:02d}:{seconds:02d}")
        print("Duration:", source["duration"])
        print("Watch here:", source["url"])
        print("\nTranscript chunk:")
        print(source["content"][:500])
        print("-" * 50)


def ask_question(question: str, video_id: str | None, config: dict) -> None:
    """Stream the RAG workflow output for one question and print its sources."""
    input_state = {"question": question, "video_id": video_id}
    final_result = {}
    streamed_answer = False

    print("\n========== ANSWER ==========")
    for mode, chunk in rag_workflow.stream(
        input_state,
        config=config,
        stream_mode=["messages", "updates"],
    ):
        if mode == "messages":
            message_chunk, metadata = chunk
            if metadata.get("langgraph_node") == "generate_answer":
                token_text = extract_chunk_text(message_chunk.content)
                if token_text:
                    print(token_text, end="", flush=True)
                    streamed_answer = True
        elif mode == "updates":
            for node_output in chunk.values():
                if isinstance(node_output, dict):
                    final_result.update(node_output)

    # Fallback responses do not go through the LLM, so print them when nothing streamed.
    if not streamed_answer and final_result.get("answer"):
        print(final_result["answer"], end="")

    print()
    display_sources(final_result.get("sources", []))


def run_qa_loop(video_id: str | None) -> None:
    """Run the interactive Q&A loop with persistent threads and error recovery."""
    thread_id = load_or_create_thread_id()
    config = {"configurable": {"thread_id": thread_id}}
    print("\nConversation session loaded:", thread_id[:8])

    while True:
        question = input("\nAsk a question (type 'exit' to stop): ").strip()

        if question.lower() == "new":
            config = create_new_thread_config()
            print("\nNew conversation started!")
            continue

        if question.lower() == "exit":
            print("Exiting application...")
            break

        if not question:
            print("Please enter a question.")
            continue

        try:
            ask_question(question, video_id, config)
        except Exception:
            logging.exception("LangGraph workflow failed")
            print("\nSomething went wrong while processing your question.")
            print("Please try again.")


def main() -> None:
    transcript_cache: dict[str, list[dict]] = {}
    vector_store = index_videos_from_input(transcript_cache)
    if vector_store is None:
        print("\nConnecting to existing ChromaDB...")
        vector_store = connect_vector_store()

    video_ids = get_video_ids(vector_store)
    if not video_ids:
        print("No indexed videos found.")
        return

    print("\n========== MODE ==========")
    print("1. Summarize a video")
    print("2. Ask questions (Q&A)")

    mode = input("\nEnter your choice: ").strip()
    if mode == "1":
        run_summarization_flow(vector_store, video_ids, transcript_cache)
        follow_up = input("\nContinue to Q&A mode? (y/n): ").strip().lower()
        if follow_up not in {"y", "yes"}:
            return
    elif mode != "2":
        print("Invalid choice.")
        return

    ok, selected_video_id = select_video_scope(video_ids)
    if not ok:
        return

    run_qa_loop(selected_video_id)


if __name__ == "__main__":
    main()
