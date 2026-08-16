"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : app/llm/ollama.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Integrates with the locally running Ollama chat API for grounded answer
    generation using Gemma 3 4B. Logs model name, request/response size,
    latency, and failures while never logging complete prompts or generated
    sensitive content.

Project Flow:
    Retrieved Context + Question -> Ollama API -> Gemma 3 4B ->
    Grounded Answer
===============================================================================
"""
import time

import requests

from app.core.config import get_settings
from app.core.logging import get_logger


logger = get_logger(__name__)


class OllamaError(RuntimeError):
    pass


def generate(messages: list[dict[str, str]]) -> str:
    s = get_settings()
    started = time.perf_counter()

    logger.info(
        "Ollama generation started | model=%s | messages=%s",
        s.ollama_model,
        len(messages),
    )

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

        answer = r.json()["message"]["content"].strip()

        logger.info(
            "Ollama generation completed | model=%s | response_chars=%s | duration_ms=%.2f",
            s.ollama_model,
            len(answer),
            (time.perf_counter() - started) * 1000,
        )
        return answer

    except (requests.RequestException, KeyError, TypeError) as exc:
        logger.exception(
            "Ollama generation failed | model=%s | duration_ms=%.2f",
            s.ollama_model,
            (time.perf_counter() - started) * 1000,
        )
        raise OllamaError(
            f"Ollama unavailable. Start Ollama and install model '{s.ollama_model}'."
        ) from exc
