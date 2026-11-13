# Local Document Q&A — RAG with Ollama and ChromaDB

A local document question-answering application built using **Python, Flask, LangChain, Ollama, and ChromaDB**.

The application implements a Retrieval-Augmented Generation (RAG) pipeline that allows users to ask questions about their own PDF and TXT documents through a simple web interface.

Instead of sending entire documents to an LLM, the application retrieves relevant text chunks from a local vector database and uses them as context to generate answers.

## Technologies Used

- **Python** – Application logic
- **Flask** – Web application and HTTP endpoints
- **LangChain** – Document processing and RAG workflow
- **Ollama** – Local LLM and embedding inference
- **Mistral** – Answer generation
- **nomic-embed-text** – Text embedding model
- **ChromaDB** – Persistent vector database
- **PyPDF** – PDF document loading
- **HTML, CSS, JavaScript** – Web interface

## Features

- Ingest PDF and TXT documents.
- Split documents into overlapping text chunks.
- Generate embeddings locally using Ollama.
- Store document vectors in ChromaDB.
- Retrieve the three most relevant chunks for a question.
- Generate context-based answers using Mistral.
- Ask questions through a browser-based interface.
- Display a loading indicator while processing queries.

## How It Works

The application has two main stages.

### 1. Document Ingestion

The `ingest.py` script:

1. Loads PDF and TXT files from the `docs/` directory.
2. Splits documents into chunks.
3. Uses a chunk size of 1,000 characters and overlap of 200 characters.
4. Generates embeddings using `nomic-embed-text`.
5. Stores the resulting vectors in ChromaDB.

### 2. Retrieval and Answer Generation

When a user submits a question:

1. Flask receives the question through the `/query` endpoint.
2. The question is converted into an embedding.
3. ChromaDB retrieves the three most relevant document chunks.
4. Retrieved content is inserted into an LLM prompt.
5. Mistral generates an answer using the retrieved context.
6. Flask returns the answer as JSON.
7. The browser displays the response.

## Project Structure

```text
RAG_OLLAMA_CHROMADB/
│
├── app.py                 # Flask application
├── config.py              # Document and database paths
├── ingest.py              # Document ingestion pipeline
├── rag_logic.py           # Retrieval and generation logic
├── requirement.txt        # Python dependencies
│
├── docs/                  # User-provided PDF and TXT files
├── db/
│   └── chroma_db/          # Persistent vector database
│
├── templates/
│   └── index.html         # Web interface
│
└── static/
    └── style.css          # Interface styling
```

## How to Run Locally

### Prerequisites

- Python 3.10+
- Git
- Ollama installed and running

### 1. Clone the repository

```bash
git clone https://github.com/ikraamasayed/RAG_OLLAMA_CHROMADB.git
cd RAG_OLLAMA_CHROMADB
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirement.txt
```

### 4. Download the required Ollama models

```bash
ollama pull nomic-embed-text
ollama pull mistral
```

Ensure Ollama is running before proceeding.

### 5. Add documents

Create a `docs/` directory in the project root and place your PDF or TXT files inside it.

Supported formats:
- `.pdf`
- `.txt`

### 6. Build the vector database

```bash
python ingest.py
```

This processes the documents and stores their embeddings in `db/chroma_db/`.

### 7. Start the Flask application

```bash
python app.py
```

### 8. Open the application

Visit:

http://127.0.0.1:5000/

Enter a question about the documents you indexed and submit it to receive an answer.

## Keyboard Shortcuts

This is a web application — no custom keyboard shortcuts in the backend.  
Frontend (browser) standard shortcuts apply:
- `Enter` in search box → Submit query
- `Tab` → Navigate form fields
- `Ctrl+L` → Focus address bar
- `F5` / `Ctrl+R` → Reload page

## What I Learned

- Understanding Retrieval-Augmented Generation architecture.
- Loading and processing PDF and text documents.
- Document chunking and overlap strategies.
- Generating text embeddings using Ollama.
- Working with ChromaDB as a persistent vector store.
- Implementing semantic similarity retrieval.
- Connecting retrieved context to a local LLM.
- Building a Flask application around an AI pipeline.
- Connecting frontend requests to Python backend logic.

## Potential Improvements

- Add document upload and management functionality.
- Implement document deduplication and re-indexing.
- Display source filenames and page-level citations.
- Improve retrieval quality using metadata filtering and reranking.
- Add conversation history.
- Improve API validation and exception handling.
- Secure frontend rendering of generated answers.
- Add automated tests using Pytest.
- Introduce configurable model settings.
- Add Docker support and deployment documentation.

## Contributor Assessment

**Would a new contributor understand this project today?**

**Yes.** This is one of the better-documented repos in the portfolio.

**Strengths:**
- Clear architecture explanation with two-stage breakdown
- Complete run instructions with all prerequisites
- Project structure diagram
- Honest status assessment ("functional prototype / learning project")
- Specific improvement ideas with technical depth

**Gaps for contributors:**
- No `CONTRIBUTING.md` or contribution guidelines
- No issue templates or PR templates
- No `.env.example` (though config is minimal — mostly paths in `config.py`)
- No automated tests — adding `pytest` + `TestClient` would be high value
- `requirement.txt` not `requirements.txt` (naming inconsistency)
- No Dockerfile for easy deployment
- Frontend is minimal — could use a `static/` and `templates/` structure guide

**Recommended first steps for a new contributor:**
1. Add `CONTRIBUTING.md` with code style, test instructions
2. Add `pytest` tests for ingestion pipeline and query endpoint
3. Create `.env.example` for any future config (Ollama host, model names)
4. Rename `requirement.txt` → `requirements.txt`
5. Add Dockerfile + docker-compose.yml
6. Improve frontend: show source citations, add conversation history

## Development Status

**Status: Functional prototype / learning project.**

The repository contains the document ingestion, vector retrieval, LLM generation, and Flask interface components. Reproducible setup, source attribution, automated testing, and production hardening remain future improvements.

**Author:** [Ikraama Sayed](https://github.com/ikraamasayed)