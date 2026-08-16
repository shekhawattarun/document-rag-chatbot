"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : app/main.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Defines the FastAPI application and REST endpoints for document upload,
    indexing, querying, citations, health checks, document listing, index
    cleanup, and conversation history.

Duplicate Filename Behavior:
    Re-uploading the same normalized filename replaces its previous indexed
    document and removes older physical upload copies after successful
    ingestion. Different filenames remain independent documents.

Project Flow:
    Client -> FastAPI -> Ingestion/RAG Services -> Local AI Components ->
    API Response
===============================================================================
"""
import shutil
from pathlib import Path
from uuid import uuid4
import time

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.core.logging import get_logger
from app.ingestion.loaders import SUPPORTED
from app.llm.ollama import OllamaError
from app.memory.chat_memory import memory
from app.rag.pipeline import pipeline
from app.vectorstore.store import store


logger = get_logger(__name__)
s = get_settings()

app = FastAPI(
    title=s.app_name,
    version="1.0.0",
)


class Query(BaseModel):
    question: str = Field(min_length=1)
    conversation_id: str = "default"


def _normalized_filename(filename: str) -> str:
    return filename.strip().casefold()


def _stored_original_filename(path: Path) -> str:
    """
    Uploaded files are stored as:
        <document_uuid>_<original_filename>

    Return the original filename portion for duplicate cleanup.
    """
    name = path.name

    if "_" not in name:
        return name

    return name.split("_", 1)[1]


def _remove_older_upload_copies(
    filename: str,
    keep_path: Path,
) -> int:
    """
    Remove previous physical upload copies for the same normalized filename.

    This runs only after the replacement document has been successfully
    indexed, preserving the previous file if ingestion fails before that point.
    """
    logical_name = _normalized_filename(
        filename
    )

    removed = 0

    for path in s.uploads_path.glob("*"):
        if not path.is_file():
            continue

        if path == keep_path:
            continue

        original_name = _stored_original_filename(
            path
        )

        if _normalized_filename(original_name) == logical_name:
            path.unlink(
                missing_ok=True
            )
            removed += 1

    if removed:
        logger.info(
            "Older upload copies removed | file=%s | removed_files=%s",
            filename,
            removed,
        )

    return removed


@app.get("/")
def root():
    logger.info("Root endpoint requested")
    return {
        "name": s.app_name,
        "docs": "/docs",
    }


@app.get("/health")
def health():
    logger.info(
        "Health check requested | indexed_chunks=%s | model=%s",
        store().size,
        s.ollama_model,
    )

    return {
        "status": "ok",
        "indexed_chunks": store().size,
        "embedding_model": s.embedding_model,
        "ollama_model": s.ollama_model,
    }


@app.post("/api/documents/upload")
async def upload(
    files: list[UploadFile] = File(...),
):
    request_started = time.perf_counter()

    logger.info(
        "Document upload request started | files=%s",
        len(files),
    )

    result = []

    for item in files:
        filename = Path(
            item.filename or "unnamed"
        ).name

        ext = Path(
            filename
        ).suffix.lower()

        if ext not in SUPPORTED:
            logger.warning(
                "Upload rejected | file=%s | type=%s | "
                "reason=unsupported_type",
                filename,
                ext,
            )

            raise HTTPException(
                400,
                f"Unsupported type: {ext}",
            )

        document_id = str(
            uuid4()
        )

        target = (
            s.uploads_path
            / f"{document_id}_{filename}"
        )

        logger.info(
            "File ingestion starting | document_id=%s | "
            "file=%s | type=%s",
            document_id,
            filename,
            ext,
        )

        try:
            with target.open("wb") as file_handle:
                shutil.copyfileobj(
                    item.file,
                    file_handle,
                )

            _, count = pipeline().ingest(
                target,
                filename,
                document_id,
            )

            removed_upload_files = (
                _remove_older_upload_copies(
                    filename,
                    target,
                )
            )

            result.append(
                {
                    "document_id": document_id,
                    "filename": filename,
                    "chunks_added": count,
                    "replacement": (
                        removed_upload_files > 0
                    ),
                }
            )

            logger.info(
                "File ingestion completed | document_id=%s | "
                "file=%s | chunks=%s | replacement=%s",
                document_id,
                filename,
                count,
                removed_upload_files > 0,
            )

        except Exception as exc:
            target.unlink(
                missing_ok=True
            )

            logger.exception(
                "File ingestion failed | document_id=%s | file=%s",
                document_id,
                filename,
            )

            raise HTTPException(
                400,
                f"Failed to ingest {filename}: {exc}",
            ) from exc

        finally:
            await item.close()

    logger.info(
        "Document upload request completed | files=%s | "
        "total_chunks=%s | duration_ms=%.2f",
        len(result),
        store().size,
        (time.perf_counter() - request_started) * 1000,
    )

    return {
        "uploaded": result,
        "total_chunks": store().size,
    }


@app.get("/api/documents")
def documents():
    docs = store().documents()

    logger.info(
        "Documents endpoint completed | documents=%s",
        len(docs),
    )

    return docs


@app.delete("/api/documents")
def clear_documents():
    logger.info(
        "Document index clear requested | existing_chunks=%s",
        store().size,
    )

    store().clear()

    for path in s.uploads_path.glob("*"):
        if (
            path.is_file()
            and path.name != ".gitkeep"
        ):
            path.unlink(
                missing_ok=True
            )

    logger.info(
        "Document index clear completed"
    )

    return {
        "status": "cleared"
    }


@app.post("/api/chat/query")
def ask(q: Query):
    started = time.perf_counter()

    logger.info(
        "Chat query received | conversation_id=%s | "
        "question_chars=%s",
        q.conversation_id,
        len(q.question),
    )

    try:
        answer, sources = pipeline().answer(
            q.question.strip(),
            q.conversation_id,
        )

        logger.info(
            "Chat query completed | conversation_id=%s | "
            "sources=%s | answer_chars=%s | duration_ms=%.2f",
            q.conversation_id,
            len(sources),
            len(answer),
            (time.perf_counter() - started) * 1000,
        )

        return {
            "answer": answer,
            "conversation_id": q.conversation_id,
            "sources": sources,
            "retrieval_count": len(sources),
        }

    except OllamaError as exc:
        logger.exception(
            "Chat query failed | conversation_id=%s | "
            "reason=ollama_error",
            q.conversation_id,
        )

        raise HTTPException(
            503,
            str(exc),
        ) from exc


@app.get("/api/chat/history/{conversation_id}")
def history(
    conversation_id: str,
):
    messages = memory().get(
        conversation_id
    )

    logger.info(
        "Chat history endpoint completed | conversation_id=%s | "
        "messages=%s",
        conversation_id,
        len(messages),
    )

    return {
        "conversation_id": conversation_id,
        "messages": messages,
    }


@app.delete("/api/chat/history/{conversation_id}")
def clear_history(
    conversation_id: str,
):
    memory().clear(
        conversation_id
    )

    logger.info(
        "Chat history endpoint cleared | conversation_id=%s",
        conversation_id,
    )

    return {
        "status": "cleared",
        "conversation_id": conversation_id,
    }
