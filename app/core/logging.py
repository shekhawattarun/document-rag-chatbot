"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : app/core/logging.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Provides centralized structured application logging for the Document-Aware
    RAG chatbot. It configures consistent timestamped console logs and exposes
    a reusable logger factory for ingestion, OCR, chunking, embeddings, FAISS,
    retrieval, LLM generation, API handling, and conversation-memory events.

Logging Principles:
    - INFO    : Normal lifecycle and performance events.
    - WARNING : Recoverable situations such as empty text or no retrieval hits.
    - ERROR   : Failures in OCR, embedding, vector search, or LLM calls.
    - Sensitive document text, prompts, credentials, vectors, and secrets are
      intentionally not written to logs.

Project Flow:
    Document Upload -> Extraction/OCR -> Chunking -> Embeddings ->
    FAISS Vector Store -> Retrieval -> Grounded LLM Response -> Citations
===============================================================================
"""
import logging
import sys
from functools import lru_cache


LOG_FORMAT = (
    "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)


@lru_cache
def get_logger(name: str) -> logging.Logger:
    """
    Return a consistently configured application logger.

    The handler is attached once per logger name so repeated imports do not
    produce duplicate log lines.
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        logger.addHandler(handler)

    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger
