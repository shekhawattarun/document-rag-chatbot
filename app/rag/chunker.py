"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : app/rag/chunker.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Cleans extracted document text and splits it into overlapping chunks suitable for embedding and retrieval.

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

import re


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Require size > overlap >= 0")

    text = clean_text(text)
    if not text:
        return []
    if len(text) <= size:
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

    return chunks
