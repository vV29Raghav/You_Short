# YouTube Summarizer & Intelligent Q&A

An AI-powered YouTube video summarization and question-answering application built using Python, LangChain, Gemini, ChromaDB, and LangGraph.

The application extracts YouTube transcripts, generates concise summaries, and allows users to ask questions about video content using Retrieval-Augmented Generation (RAG).

## Features

- **YouTube Transcript Extraction:** Extracts transcript data from YouTube videos.
- **AI Summarization:** Uses a Map-Reduce approach to summarize long transcripts.
- **RAG-based Question Answering:** Retrieves relevant transcript chunks before generating answers.
- **Vector Database:** Stores transcript embeddings in ChromaDB.
- **Semantic Search:** Finds relevant content using embedding similarity.
- **Conversation Memory:** Maintains conversation history for follow-up questions.
- **Question Rewriting:** Converts follow-up questions into standalone questions.
- **Source References:** Displays relevant transcript chunks with YouTube timestamps and links.
- **LangGraph Workflow:** Manages the RAG pipeline through nodes and conditional routing.
- **Retry Handling:** Retries selected failed workflow operations.
- **Streaming Responses:** Displays generated answers progressively.
- **Conversation Reset:** Supports starting a fresh conversation.

## Technologies Used

- Python
- LangChain
- LangGraph
- Google Gemini API
- ChromaDB
- YouTube Transcript API
- SQLite
- Python-dotenv

## Architecture

1. Accept a YouTube URL.
2. Extract the video's transcript.
3. Split the transcript into manageable chunks.
4. Generate a summary using Map-Reduce.
5. Generate embeddings for transcript chunks.
6. Store embeddings and metadata in ChromaDB.
7. Accept a user question.
8. Rewrite the question using conversation history.
9. Retrieve relevant transcript chunks.
10. Generate an answer using Gemini.
11. Display the answer with source references and timestamps.

## Project Structure

```text
Python-Build-APP/
├── main.py
├── rag.py
├── transcript.py
├── workflow.py
├── test_workflow.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Setup Instructions

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Python-Build-APP
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure environment variables

Create a `.env` file:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Never commit your actual API key.

### 6. Run the application

```bash
python main.py
```

## Future Improvements

- Web-based user interface.
- Support for multiple languages.
- Improved transcript retrieval and evaluation.
- Export summaries into PDF or text files.
- User authentication and saved video libraries.
- Deployment using cloud infrastructure.

## Learning Outcomes

This project provided practical experience with:

- Large Language Models (LLMs)
- Retrieval-Augmented Generation (RAG)
- Embeddings and vector databases
- LangChain and LangGraph
- Conversational AI
- Workflow orchestration
- Error handling and retry mechanisms

---

**Note:** This project is developed as a hands-on learning project to understand and implement modern AI application development concepts.