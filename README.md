# 🔮 LocalRAG — Private AI Knowledge Base

A fully **local** Retrieval-Augmented Generation system. Ask questions about your documents with **no data leaving your machine**.

| Component | Tech | Where |
|-----------|------|-------|
| Vector Store | [Qdrant](https://qdrant.tech) | Docker container |
| LLM + Embeddings | [Ollama](https://ollama.com) | Native macOS (Metal GPU) |
| Ingestion / Query | [LlamaIndex](https://llamaindex.ai) | Backend |
| API | FastAPI | Docker container |
| UI | Vanilla HTML/CSS/JS | Docker (Nginx) |

---

## Prerequisites

1. **Docker Desktop** installed and running
2. **Ollama** desktop app running natively on macOS

### Pull required Ollama models (one-time setup)

```bash
ollama pull llama3.2          # ~2 GB  – chat / reasoning
ollama pull nomic-embed-text  # ~274 MB – text embeddings
```

> Models are cached locally. Once pulled, they load instantly on subsequent runs.

---

## Quick Start

```bash
cd /Users/lokesh/Desktop/LocalRAG

# Build and start all services
docker compose up --build -d

# Tail logs
docker compose logs -f

# Stop everything
docker compose down
```

That's it! Open **http://localhost** in your browser.

---

## Usage

### 1. Upload Documents
- Drag and drop **PDF, TXT, DOCX, or MD** files onto the upload zone
- Pick a collection name (or use the default `local_rag`)
- Watch the progress ring as documents are chunked and embedded

### 2. Ask Questions
- Type any question in the chat box at the bottom
- Hit **Enter** or click ▶ to send
- See the AI's streamed answer with **source cards** showing which document passages were used

### 3. Manage Collections
- Switch the active collection from the header dropdown
- View vector counts and delete collections from the left panel

---

## Configuration

Edit `backend/.env` to change models, chunk size, etc.:

```ini
OLLAMA_BASE_URL=http://host.docker.internal:11434
QDRANT_URL=http://qdrant:6333
EMBED_MODEL=nomic-embed-text   # change to mxbai-embed-large, etc.
LLM_MODEL=llama3.2             # change to mistral, phi3, etc.
CHUNK_SIZE=512
CHUNK_OVERLAP=50
```

After changing `.env`:
```bash
docker compose restart backend
```

---

## Service URLs

| Service | URL |
|---------|-----|
| Frontend UI | http://localhost |
| Backend API | http://localhost:8000 |
| Qdrant Dashboard | http://localhost:6333/dashboard |
| API Docs (Swagger) | http://localhost:8000/docs |

---

## Project Structure

```
LocalRAG/
├── docker-compose.yml
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── .env
│   ├── api.py          # FastAPI app
│   └── ingest.py       # LlamaIndex ingestion pipeline
├── frontend/
│   ├── Dockerfile
│   ├── nginx.conf
│   └── index.html      # Single-page UI
└── README.md
```
