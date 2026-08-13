"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : tests/test_ollama.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Tests local Ollama integration including successful responses and graceful
    failure when the local LLM service cannot be reached.
===============================================================================
"""
from unittest.mock import Mock, patch
import requests
import pytest

from app.llm.ollama import generate, OllamaError


def test_generate_returns_ollama_message():
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {
        "message": {"content": "Grounded answer"}
    }

    with patch("app.llm.ollama.requests.post", return_value=response):
        result = generate([{"role": "user", "content": "Question"}])

    assert result == "Grounded answer"


def test_generate_raises_when_ollama_unavailable():
    with patch(
        "app.llm.ollama.requests.post",
        side_effect=requests.ConnectionError("offline"),
    ):
        with pytest.raises(OllamaError):
            generate([{"role": "user", "content": "Question"}])
