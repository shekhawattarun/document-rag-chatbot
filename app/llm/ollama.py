"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : app/llm/ollama.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Integrates with the locally running Ollama chat API for grounded answer generation without requiring an external API key.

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

import requests
from app.core.config import get_settings


class OllamaError(RuntimeError):
    pass


def generate(messages: list[dict[str, str]]) -> str:
    s = get_settings()
    try:
        r = requests.post(
            f"{s.ollama_base_url.rstrip('/')}/api/chat",
            json={
                "model": s.ollama_model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": 0.1},
            },
            timeout=120,
        )
        r.raise_for_status()
        return r.json()["message"]["content"].strip()
    except (requests.RequestException, KeyError, TypeError) as e:
        raise OllamaError(
            f"Ollama unavailable. Start Ollama and install model '{s.ollama_model}'."
        ) from e
