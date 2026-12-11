# Local Document Q&A (RAG with Ollama and ChromaDB)

Ask questions about your own PDF and TXT files through a small web page, with everything running on your machine. Documents are split into chunks, embedded locally, stored in ChromaDB, and the three closest chunks are given to a local model to write the answer.

No cloud API key and no data leaving the machine.

## Stack

- Python, Flask
- LangChain for loading, splitting and prompting
- Ollama for both the embedding model (`nomic-embed-text`) and the chat model (`mistral`)
- ChromaDB as the local vector store
- PyPDF for PDF loading
- HTML, CSS and a little JavaScript for the page

## How it works

**1. Ingest** (`ingest.py`)

1. Loads every `.txt` and `.pdf` under `docs/`.
2. Splits them into 1,000-character chunks with 200 characters of overlap.
3. Embeds each chunk with `nomic-embed-text` through Ollama.
4. Writes the vectors to `db/chroma_db`.

**2. Ask** (`app.py` and `rag_logic.py`)

1. The page posts the question to `/query`.
2. The retriever pulls the 3 most similar chunks.
3. Those chunks plus the question go into a prompt for `mistral`.
4. The answer comes back as JSON and is shown on the page.

## Files

```
app.py               # Flask app: "/" renders the page, "/query" answers
rag_logic.py         # retrieve top 3 chunks, build the prompt, call Ollama
ingest.py            # load docs/, chunk, embed, persist to ChromaDB
query.py             # command-line version of the same query flow
config.py            # DOCS_PATH ("docs") and DB_PATH (db/chroma_db)
templates/index.html # the page
static/style.css
requirement.txt
```

## Setup

You need [Ollama](https://ollama.com) installed and running, plus the two models:

```bash
ollama pull nomic-embed-text
ollama pull mistral
```

Then:

```bash
git clone https://github.com/ikraamasayed/RAG_OLLAMA_CHROMADB.git
cd RAG_OLLAMA_CHROMADB
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirement.txt

mkdir docs                      # the folder is git-ignored, create it yourself
cp /path/to/your/files.pdf docs/

python ingest.py                # builds db/chroma_db
python app.py                   # open http://127.0.0.1:5000
```

Ingest again whenever you add or change documents.

## Status

Working prototype. Ingest, retrieval, generation and the web page all function; what it does not have is source citations in the answer, conversation history, any tests, or a way to change the models from the page (they are set in `rag_logic.py`).

Known rough edges:

- `query.py`, the command-line variant, uses a Windows-style path (`db\chroma_db`). Change it if you are on macOS or Linux, or just use the Flask app.
- `requirement.txt` lists some packages the app does not import (langgraph, langchain-openai) and is named without the plural.
- Retrieval is fixed at `k=3` and there is no relevance filtering, so an off-topic question still gets an answer built from whatever was closest.

## License

MIT, see `LICENSE`.

**Author:** [Ikrama Sayed](https://github.com/ikraamasayed)
