"""
api.py – FastAPI backend for LocalRAG.

Endpoints:
  POST   /upload               – Upload & ingest documents
  POST   /query                – RAG query with streaming SSE
  GET    /collections          – List all Qdrant collections
  DELETE /collection/{name}    – Delete a collection
  GET    /health               – Health check (Qdrant + Ollama)
"""

import os
import time
import uuid
import json
import logging
import asyncio
from pathlib import Path
from typing import AsyncGenerator

import httpx
from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel

from ingest import get_qdrant_client, ingest_file, get_query_engine

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
OLLAMA_BASE_URL   = os.getenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434")
DEFAULT_COLLECTION = os.getenv("COLLECTION_NAME", "local_rag")
UPLOAD_DIR        = Path(os.getenv("UPLOAD_DIR", "/app/uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="LocalRAG API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Models ────────────────────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str
    collection: str = DEFAULT_COLLECTION


class HealthResponse(BaseModel):
    status: str
    qdrant: str
    ollama: str


# ── Health ────────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse)
async def health():
    qdrant_status = "ok"
    ollama_status = "ok"

    try:
        client = get_qdrant_client()
        client.get_collections()
    except Exception as e:
        qdrant_status = f"error: {e}"

    try:
        async with httpx.AsyncClient(timeout=5) as hx:
            resp = await hx.get(f"{OLLAMA_BASE_URL}/api/tags")
            if resp.status_code != 200:
                ollama_status = f"http {resp.status_code}"
    except Exception as e:
        ollama_status = f"error: {e}"

    overall = "ok" if qdrant_status == "ok" and ollama_status == "ok" else "degraded"
    return HealthResponse(status=overall, qdrant=qdrant_status, ollama=ollama_status)


# ── Upload & Ingest ───────────────────────────────────────────────────────────
@app.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    collection: str = Form(default=DEFAULT_COLLECTION),
):
    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed: {ALLOWED_EXTENSIONS}",
        )

    # Save upload to disk
    save_path = UPLOAD_DIR / f"{uuid.uuid4().hex}_{file.filename}"
    content = await file.read()
    save_path.write_bytes(content)

    # Run ingestion in a thread pool (blocking LlamaIndex calls)
    try:
        result = await asyncio.get_event_loop().run_in_executor(
            None, ingest_file, str(save_path), collection
        )
    except Exception as e:
        logger.exception("Ingestion failed")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")

    return JSONResponse({"status": "ingested", **result})


# ── Query (Streaming SSE) ─────────────────────────────────────────────────────
@app.post("/query")
async def query_documents(req: QueryRequest):
    """Stream the RAG answer as Server-Sent Events (SSE)."""

    async def event_stream() -> AsyncGenerator[str, None]:
        try:
            loop = asyncio.get_event_loop()
            
            # Check if collection exists & has vectors
            client = get_qdrant_client()
            use_rag = True
            try:
                info = client.get_collection(req.collection)
                if (info.points_count or 0) == 0:
                    use_rag = False
            except Exception as e:
                # 404 means collection doesn't exist
                if "404" in str(e) or "Not found" in str(e):
                    use_rag = False
                else:
                    raise e

            if not use_rag:
                # Direct Ollama generation (no RAG)
                llm = os.getenv("LLM_MODEL", "llama3.2")
                async with httpx.AsyncClient(timeout=300.0) as hx:
                    async with hx.stream(
                        "POST", 
                        f"{OLLAMA_BASE_URL}/api/generate", 
                        json={"model": llm, "prompt": req.query, "stream": True}
                    ) as resp:
                        async for line in resp.aiter_lines():
                            if line:
                                try:
                                    data = json.loads(line)
                                    if "response" in data:
                                        yield f"data: {data['response']}\n\n"
                                except Exception:
                                    pass
                yield "event: done\ndata: [DONE]\n\n"
                return

            # Otherwise, use LlamaIndex RAG
            engine = await loop.run_in_executor(
                None, get_query_engine, req.collection
            )

            t0 = time.time()
            # Get streaming response
            streaming_resp = await loop.run_in_executor(
                None, engine.query, req.query
            )
            t1 = time.time()

            # Stream tokens
            source_nodes = []
            for token in streaming_resp.response_gen:
                yield f"data: {token}\n\n"
            t2 = time.time()

            # Emit metrics for RAG
            metrics = {
                "retrieval_ms": round((t1 - t0) * 1000),
                "generation_ms": round((t2 - t1) * 1000)
            }
            yield f"event: metrics\ndata: {json.dumps(metrics)}\n\n"

            # After full response, emit source nodes
            try:
                nodes = streaming_resp.source_nodes
                sources = []
                for n in nodes:
                    sources.append({
                        "filename": n.metadata.get("filename", "unknown"),
                        "score": round(float(n.score or 0), 3),
                        "excerpt": n.text[:200].replace("\n", " "),
                    })
                if sources:
                    yield f"event: sources\ndata: {json.dumps(sources)}\n\n"
            except Exception:
                pass

            yield "event: done\ndata: [DONE]\n\n"

        except Exception as e:
            logger.exception("Query failed")
            yield f"event: error\ndata: {str(e)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ── Collections ───────────────────────────────────────────────────────────────
@app.get("/collections")
async def list_collections():
    try:
        client = get_qdrant_client()
        cols = client.get_collections().collections
        result = []
        for c in cols:
            info = client.get_collection(c.name)
            result.append({
                "name": c.name,
                "points_count": info.points_count or 0,
                "vectors_count": info.vectors_count or 0,
            })
        return {"collections": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/collection/{name}")
async def delete_collection(name: str):
    try:
        client = get_qdrant_client()
        client.delete_collection(name)
        return {"status": "deleted", "collection": name}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
