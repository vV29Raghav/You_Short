import asyncio
import base64
from contextlib import asynccontextmanager, closing
import hashlib
import hmac
import json
import logging
import os
import secrets
import sqlite3
import threading
import time
import uuid

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel, Field
from youtube_transcript_api import YouTubeTranscriptApiException

from main import load_transcript_for_video, summarize_transcript
from rag import create_vector_store, get_vector_store, get_video_ids
from transcript import extract_video_id, get_transcript
from workflow import CHECKPOINT_DB, build_async_rag_workflow, extract_chunk_text

logger = logging.getLogger(__name__)

APP_STATE_DB = os.getenv("APP_STATE_DB", "app_state.sqlite")
TOKEN_TTL_SECONDS = int(os.getenv("AUTH_TOKEN_TTL_SECONDS", "86400"))
API_ACCESS_KEY = os.getenv("API_ACCESS_KEY") or None

_env_secret = os.getenv("API_AUTH_SECRET")
if _env_secret:
    AUTH_SECRET = _env_secret.encode("utf-8")
else:
    AUTH_SECRET = secrets.token_bytes(32)
    logger.warning("API_AUTH_SECRET is not set; using an ephemeral per-process signing key.")


class SqliteAppStore:
    """Shared SQLite store for rate limits and async background jobs across workers."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=10.0, check_same_thread=False)

    def _init_db(self) -> None:
        with self._lock, closing(self._connect()) as conn, conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS rate_limits ("
                "client_key TEXT NOT NULL, "
                "ts REAL NOT NULL)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_rate_limits_key_ts "
                "ON rate_limits (client_key, ts)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS jobs ("
                "job_id TEXT PRIMARY KEY, "
                "user_id TEXT NOT NULL, "
                "kind TEXT NOT NULL, "
                "status TEXT NOT NULL, "
                "result_json TEXT, "
                "error TEXT, "
                "created_at REAL NOT NULL, "
                "updated_at REAL NOT NULL)"
            )

    def check_rate_limit(self, client_key: str, max_requests: int) -> None:
        if max_requests <= 0:
            return
        now = time.time()
        window_start = now - 60.0
        with self._lock, closing(self._connect()) as conn, conn:
            conn.execute(
                "DELETE FROM rate_limits WHERE client_key = ? AND ts < ?",
                (client_key, window_start),
            )
            count = conn.execute(
                "SELECT COUNT(*) FROM rate_limits WHERE client_key = ?",
                (client_key,),
            ).fetchone()[0]
            if count >= max_requests:
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit exceeded. Please try again shortly.",
                )
            conn.execute(
                "INSERT INTO rate_limits (client_key, ts) VALUES (?, ?)",
                (client_key, now),
            )

    def create_job(self, user_id: str, kind: str) -> str:
        job_id = str(uuid.uuid4())
        now = time.time()
        with self._lock, closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO jobs (job_id, user_id, kind, status, created_at, updated_at) "
                "VALUES (?, ?, ?, 'queued', ?, ?)",
                (job_id, user_id, kind, now, now),
            )
        return job_id

    def update_job(
        self,
        job_id: str,
        status: str,
        result: dict | None = None,
        error: str | None = None,
    ) -> None:
        now = time.time()
        result_json = json.dumps(result) if result is not None else None
        with self._lock, closing(self._connect()) as conn, conn:
            conn.execute(
                "UPDATE jobs SET status = ?, result_json = ?, error = ?, updated_at = ? "
                "WHERE job_id = ?",
                (status, result_json, error, now, job_id),
            )

    def get_job(self, job_id: str, user_id: str) -> dict | None:
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT job_id, kind, status, result_json, error, created_at, updated_at "
                "FROM jobs WHERE job_id = ? AND user_id = ?",
                (job_id, user_id),
            ).fetchone()
        if not row:
            return None
        return {
            "job_id": row[0],
            "kind": row[1],
            "status": row[2],
            "result": json.loads(row[3]) if row[3] else None,
            "error": row[4],
            "created_at": row[5],
            "updated_at": row[6],
        }


app_store = SqliteAppStore(APP_STATE_DB)
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "30"))


def _b64_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64_decode(encoded: str) -> bytes:
    padding = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode(encoded + padding)


def create_access_token(user_id: str, ttl_seconds: int = TOKEN_TTL_SECONDS) -> str:
    """Create an HMAC-SHA256 signed bearer token bound to a specific user_id."""
    payload = {"sub": user_id, "exp": int(time.time()) + ttl_seconds}
    payload_b64 = _b64_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signature = hmac.new(AUTH_SECRET, payload_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_b64}.{_b64_encode(signature)}"


def verify_access_token(token: str) -> str:
    """Validate token signature and expiration; return the authenticated user_id."""
    try:
        payload_b64, sig_b64 = token.split(".", 1)
        expected_sig = hmac.new(AUTH_SECRET, payload_b64.encode("ascii"), hashlib.sha256).digest()
        provided_sig = _b64_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, provided_sig):
            raise ValueError("Invalid token signature")

        payload = json.loads(_b64_decode(payload_b64))
        if int(payload.get("exp", 0)) < int(time.time()):
            raise ValueError("Token expired")

        user_id = str(payload.get("sub", "")).strip()
        if not user_id:
            raise ValueError("Missing subject")
        return user_id
    except Exception as exc:
        raise HTTPException(status_code=401, detail="Invalid or expired bearer token.") from exc


def _client_ip(request: Request) -> str:
    if os.getenv("TRUST_PROXY_HEADERS", "false").lower() == "true":
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            first_ip = forwarded.split(",")[0].strip()
            if first_ip:
                return first_ip
    return request.client.host if request.client else "unknown"


def get_current_user(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
) -> str:
    """Authenticate requests via signed Bearer token or configured X-API-Key."""
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
        return verify_access_token(token)

    if API_ACCESS_KEY and x_api_key and hmac.compare_digest(x_api_key, API_ACCESS_KEY):
        return f"apikey:{hashlib.sha256(x_api_key.encode('utf-8')).hexdigest()[:12]}"

    raise HTTPException(status_code=401, detail="Authentication required.")


def enforce_user_rate_limit(
    request: Request,
    user_id: str,
    bucket: str = "write",
    max_requests: int | None = None,
) -> None:
    limit = RATE_LIMIT_PER_MINUTE if max_requests is None else max_requests
    app_store.check_rate_limit(f"{bucket}:{user_id}:{_client_ip(request)}", limit)


class TokenRequest(BaseModel):
    api_key: str | None = None
    user_id: str | None = None


class IndexVideoRequest(BaseModel):
    url: str = Field(min_length=1)
    replace_existing: bool = False
    background: bool = False


class SummarizeRequest(BaseModel):
    url: str | None = None
    video_id: str | None = None
    language: str = "English"
    background: bool = False


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)
    video_id: str | None = None
    thread_id: str | None = None
    stream: bool = True


def _scoped_thread_id(user_id: str, thread_id: str | None) -> tuple[str, str]:
    clean_thread = (thread_id or "").strip() or str(uuid.uuid4())
    return clean_thread, f"{user_id}:{clean_thread}"


def _format_sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


def _run_index_sync(url: str, replace_existing: bool) -> dict:
    video_id = extract_video_id(url)
    transcript = get_transcript(video_id)
    create_vector_store(transcript, video_id, replace_existing=replace_existing)
    return {"video_id": video_id, "snippets": len(transcript)}


def _run_summarize_sync(url: str | None, video_id: str | None, language: str) -> dict:
    target_id = video_id
    if not target_id and url:
        target_id = extract_video_id(url)
    if not target_id:
        raise ValueError("Provide either 'video_id' or 'url'.")

    vector_store = get_vector_store()
    transcript = load_transcript_for_video(vector_store, target_id)
    summary = summarize_transcript(transcript, language)
    return {"video_id": target_id, "language": language, "summary": summary}


async def _execute_background_job(job_id: str, fn, *args) -> None:
    app_store.update_job(job_id, "running")
    try:
        result = await asyncio.to_thread(fn, *args)
        app_store.update_job(job_id, "completed", result=result)
    except Exception as exc:
        logger.exception("Background job %s failed", job_id)
        app_store.update_job(job_id, "failed", error=str(exc))


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with AsyncSqliteSaver.from_conn_string(CHECKPOINT_DB) as checkpointer:
        app.state.workflow = build_async_rag_workflow(checkpointer)
        app.state.background_tasks = set()
        yield
        for task in list(app.state.background_tasks):
            task.cancel()


app = FastAPI(title="You_Short — YouTube Video Summarizer & RAG API", lifespan=lifespan)

cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "*").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=cors_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/auth/token")
def issue_token(
    request: Request,
    body: TokenRequest | None = None,
    x_api_key: str | None = Header(default=None),
):
    """Issue a signed bearer token for an API key holder or public guest session."""
    app_store.check_rate_limit(f"auth:{_client_ip(request)}", RATE_LIMIT_PER_MINUTE)

    provided_key = x_api_key or (body.api_key if body else None)
    if API_ACCESS_KEY:
        if not provided_key or not hmac.compare_digest(provided_key, API_ACCESS_KEY):
            raise HTTPException(status_code=401, detail="Invalid API key.")
        requested_user = body.user_id.strip() if body and body.user_id else None
        user_id = requested_user or f"user_{uuid.uuid4().hex[:12]}"
    else:
        user_id = f"guest_{uuid.uuid4().hex[:12]}"

    token = create_access_token(user_id)
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in": TOKEN_TTL_SECONDS,
        "user_id": user_id,
    }


@app.get("/videos")
def list_videos(request: Request, user_id: str = Depends(get_current_user)):
    enforce_user_rate_limit(request, user_id)
    return {"videos": get_video_ids(get_vector_store())}


@app.post("/videos/index")
async def index_video(
    body: IndexVideoRequest,
    request: Request,
    user_id: str = Depends(get_current_user),
):
    enforce_user_rate_limit(request, user_id)
    if body.background:
        job_id = app_store.create_job(user_id, "index")
        task = asyncio.create_task(
            _execute_background_job(job_id, _run_index_sync, body.url, body.replace_existing)
        )
        request.app.state.background_tasks.add(task)
        task.add_done_callback(request.app.state.background_tasks.discard)
        return JSONResponse(status_code=202, content={"job_id": job_id, "status": "queued"})

    try:
        return await asyncio.to_thread(_run_index_sync, body.url, body.replace_existing)
    except (ValueError, YouTubeTranscriptApiException) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Video indexing failed")
        raise HTTPException(status_code=500, detail="Failed to index video.") from exc


@app.post("/videos/summarize")
async def summarize_video(
    body: SummarizeRequest,
    request: Request,
    user_id: str = Depends(get_current_user),
):
    enforce_user_rate_limit(request, user_id)
    if body.background:
        job_id = app_store.create_job(user_id, "summarize")
        task = asyncio.create_task(
            _execute_background_job(job_id, _run_summarize_sync, body.url, body.video_id, body.language)
        )
        request.app.state.background_tasks.add(task)
        task.add_done_callback(request.app.state.background_tasks.discard)
        return JSONResponse(status_code=202, content={"job_id": job_id, "status": "queued"})

    try:
        return await asyncio.to_thread(_run_summarize_sync, body.url, body.video_id, body.language)
    except (ValueError, YouTubeTranscriptApiException) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Video summarization failed")
        raise HTTPException(status_code=500, detail="Failed to summarize video.") from exc


@app.get("/jobs/{job_id}")
def get_job_status(
    job_id: str,
    request: Request,
    user_id: str = Depends(get_current_user),
):
    # Use a higher polling budget so frontend status checks don't exhaust the LLM quota limit.
    poll_limit = max(RATE_LIMIT_PER_MINUTE * 10, 300) if RATE_LIMIT_PER_MINUTE > 0 else 0
    enforce_user_rate_limit(request, user_id, bucket="poll", max_requests=poll_limit)
    job = app_store.get_job(job_id, user_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


@app.post("/chat/new")
def new_chat(request: Request, user_id: str = Depends(get_current_user)):
    enforce_user_rate_limit(request, user_id)
    return {"thread_id": str(uuid.uuid4())}


@app.get("/chat/{thread_id}")
async def get_chat_history(
    thread_id: str,
    request: Request,
    user_id: str = Depends(get_current_user),
):
    """Return persisted conversation turns for a user's thread."""
    enforce_user_rate_limit(request, user_id)
    _, scoped_thread_id = _scoped_thread_id(user_id, thread_id)
    snapshot = await request.app.state.workflow.aget_state(
        {"configurable": {"thread_id": scoped_thread_id}}
    )
    raw_messages = (snapshot.values or {}).get("chat_history", []) if snapshot else []
    messages = [
        {"role": getattr(msg, "type", "unknown"), "content": msg.content}
        for msg in raw_messages
    ]
    return {"thread_id": thread_id, "messages": messages}


@app.post("/chat")
async def chat(
    body: ChatRequest,
    request: Request,
    user_id: str = Depends(get_current_user),
):
    enforce_user_rate_limit(request, user_id)
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    public_thread_id, scoped_thread_id = _scoped_thread_id(user_id, body.thread_id)
    config = {"configurable": {"thread_id": scoped_thread_id}}
    input_state = {"question": question, "video_id": body.video_id}
    async_workflow = request.app.state.workflow

    if not body.stream:
        try:
            result = await async_workflow.ainvoke(input_state, config=config)
            return {
                "thread_id": public_thread_id,
                "answer": result.get("answer", ""),
                "sources": result.get("sources", []),
            }
        except Exception as exc:
            logger.exception("Chat request failed")
            raise HTTPException(status_code=500, detail="Failed to answer question.") from exc

    async def event_stream():
        final_result = {}
        streamed_answer = False
        try:
            async for mode, chunk in async_workflow.astream(
                input_state,
                config=config,
                stream_mode=["messages", "updates"],
            ):
                if mode == "messages":
                    message_chunk, metadata = chunk
                    if metadata.get("langgraph_node") == "generate_answer":
                        token_text = extract_chunk_text(message_chunk.content)
                        if token_text:
                            streamed_answer = True
                            yield _format_sse("token", {"content": token_text})
                elif mode == "updates":
                    for node_output in chunk.values():
                        if isinstance(node_output, dict):
                            final_result.update(node_output)

            if not streamed_answer and final_result.get("answer"):
                yield _format_sse("answer", {"content": final_result["answer"]})

            yield _format_sse("sources", {"sources": final_result.get("sources", [])})
            yield _format_sse("done", {"thread_id": public_thread_id})
        except Exception:
            logger.exception("Streaming chat request failed")
            yield _format_sse("error", {"detail": "Failed to answer question."})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
