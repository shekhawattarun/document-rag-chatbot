"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : app/main.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Defines the FastAPI application and REST endpoints for document upload, indexing, querying, citations, health checks, and chat history.

Project Flow:
    Document Upload -> Text Extraction/OCR -> Chunking -> Embeddings ->
    FAISS Vector Store -> Top-K Retrieval -> Grounded LLM Response ->
    Source Citations

Notes:
    This module is part of the initial reference implementation of the
    Document-Aware AI Chatbot. The solution is designed to answer questions
    using retrieved evidence from uploaded documents rather than relying on
    unsupported external knowledge.
===============================================================================
"""

import shutil
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.ingestion.loaders import SUPPORTED
from app.llm.ollama import OllamaError
from app.memory.chat_memory import memory
from app.rag.pipeline import pipeline
from app.vectorstore.store import store

s = get_settings()
app = FastAPI(title=s.app_name, version="1.0.0")


class Query(BaseModel):
    question: str = Field(min_length=1)
    conversation_id: str = "default"


@app.get("/")
def root():
    return {"name": s.app_name, "docs": "/docs"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "indexed_chunks": store().size,
        "embedding_model": s.embedding_model,
        "ollama_model": s.ollama_model,
    }


@app.post("/api/documents/upload")
async def upload(files: list[UploadFile] = File(...)):
    result = []
    for item in files:
        filename = Path(item.filename or "unnamed").name
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED:
            raise HTTPException(400, f"Unsupported type: {ext}")

        document_id = str(uuid4())
        target = s.uploads_path / f"{document_id}_{filename}"

        try:
            with target.open("wb") as f:
                shutil.copyfileobj(item.file, f)
            _, count = pipeline().ingest(target, filename, document_id)
            result.append(
                {"document_id": document_id, "filename": filename, "chunks_added": count}
            )
        except Exception as e:
            target.unlink(missing_ok=True)
            raise HTTPException(400, f"Failed to ingest {filename}: {e}") from e
        finally:
            await item.close()

    return {"uploaded": result, "total_chunks": store().size}


@app.get("/api/documents")
def documents():
    return store().documents()


@app.delete("/api/documents")
def clear_documents():
    store().clear()
    for p in s.uploads_path.glob("*"):
        if p.is_file() and p.name != ".gitkeep":
            p.unlink(missing_ok=True)
    return {"status": "cleared"}


@app.post("/api/chat/query")
def ask(q: Query):
    try:
        answer, sources = pipeline().answer(q.question.strip(), q.conversation_id)
        return {
            "answer": answer,
            "conversation_id": q.conversation_id,
            "sources": sources,
            "retrieval_count": len(sources),
        }
    except OllamaError as e:
        raise HTTPException(503, str(e)) from e


@app.get("/api/chat/history/{conversation_id}")
def history(conversation_id: str):
    return {
        "conversation_id": conversation_id,
        "messages": memory().get(conversation_id),
    }


@app.delete("/api/chat/history/{conversation_id}")
def clear_history(conversation_id: str):
    memory().clear(conversation_id)
    return {"status": "cleared", "conversation_id": conversation_id}
