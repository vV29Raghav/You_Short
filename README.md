# You_Short

An AI-powered YouTube video summarizer and conversational RAG Q&A application built with Python, FastAPI, LangChain, LangGraph, Gemini, ChromaDB, SQLite, and React.

## Features

- **YouTube Transcript Extraction:** Extracts transcripts with language fallback and translation support (`transcript.py`).
- **AI Summarization:** Generates structured summaries using a Map-Reduce pipeline (`main.py`).
- **RAG Question Answering:** Merges transcript snippets with timestamp metadata in ChromaDB and streams grounded answers (`rag.py`, `workflow.py`).
- **Conversation Persistence & Reset:** Stores per-user conversation threads in SQLite (`checkpoints.sqlite`) with follow-up question rewriting and reset support.
- **Production FastAPI Backend:** HMAC-SHA256 signed bearer tokens, per-user session/job isolation, SQLite rate limiting, SSE token streaming, and background jobs (`api.py`).
- **Interactive React Frontend:** Video library with thumbnails, live indexing progress, streaming Q&A with clickable YouTube timestamp player, and Summary Studio (`frontend/`).

## Project Structure

```text
You_Short/
├── api.py
├── main.py
├── workflow.py
├── rag.py
├── transcript.py
├── test_workflow.py
├── tests/
├── frontend/
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Setup & Run

### 1. Backend

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a `.env` file from `.env.example` and set `GEMINI_API_KEY` (plus `API_AUTH_SECRET` for production).

Run the API server:

```powershell
.\venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Or run the interactive CLI:

```powershell
.\venv\Scripts\python.exe main.py
```

### 2. Frontend

```powershell
cd frontend
npm install
npm run dev
```

### 3. Run with Docker

Make sure Docker Desktop is running and `.env` is configured, then build and start both services:

```powershell
docker compose up --build
```

- **Frontend UI:** `http://localhost:3000`
- **Backend API & Docs:** `http://localhost:8000/docs`
- Persistent data (`chroma_db`, `checkpoints.sqlite`, `app_state.sqlite`) is stored in the `you_short_data` Docker volume.

## Tests

```powershell
# Backend unit & integration tests (358 tests)
.\venv\Scripts\python.exe -m unittest -v test_workflow.py

# Frontend API client tests (57 tests)
cd frontend
npm test
```
