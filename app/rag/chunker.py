"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : app/rag/chunker.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Cleans extracted document text and splits it into overlapping chunks for
    embedding and semantic retrieval. Logs chunk size, overlap, input length,
    generated chunk count, and processing duration without logging raw content.

Project Flow:
    Extracted Text -> Cleaning -> Overlapping Chunking -> Embeddings ->
    Vector Indexing -> Retrieval
===============================================================================
"""
import re
import time

from app.core.logging import get_logger


logger = get_logger(__name__)


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    started = time.perf_counter()

    logger.info(
        "Chunking started | input_chars=%s | chunk_size=%s | overlap=%s",
        len(text),
        size,
        overlap,
    )

    if size <= 0 or overlap < 0 or overlap >= size:
        logger.error(
            "Invalid chunk configuration | chunk_size=%s | overlap=%s",
            size,
            overlap,
        )
        raise ValueError("Require size > overlap >= 0")

    text = clean_text(text)

    if not text:
        logger.warning("Chunking skipped | reason=empty_text_after_cleaning")
        return []

    if len(text) <= size:
        elapsed_ms = (time.perf_counter() - started) * 1000
        logger.info(
            "Chunking completed | chunks=1 | cleaned_chars=%s | duration_ms=%.2f",
            len(text),
            elapsed_ms,
        )
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        hard_end = min(start + size, len(text))
        end = hard_end

        if hard_end < len(text):
            lower = start + int(size * 0.55)
            candidates = [
                text.rfind("\n\n", lower, hard_end),
                text.rfind(". ", lower, hard_end),
                text.rfind("? ", lower, hard_end),
                text.rfind("! ", lower, hard_end),
            ]
            best = max(candidates)
            if best > start:
                end = best + 1

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= len(text):
            break

        start = max(end - overlap, start + 1)

    elapsed_ms = (time.perf_counter() - started) * 1000
    logger.info(
        "Chunking completed | chunks=%s | cleaned_chars=%s | duration_ms=%.2f",
        len(chunks),
        len(text),
        elapsed_ms,
    )

    return chunks
