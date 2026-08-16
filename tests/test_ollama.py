"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : tests/test_ollama.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Performs REAL integration tests against the locally running Ollama API
    and the configured Gemma 3 4B model.

Important:
    NO requests/Ollama/model mocking is used.
===============================================================================
"""
import requests
from app.core.config import get_settings
from app.llm.ollama import generate


def test_real_ollama_api_is_running_and_model_exists():
    settings = get_settings()

    response = requests.get(
        f"{settings.ollama_base_url.rstrip('/')}/api/tags",
        timeout=20,
    )
    assert response.status_code == 200

    models = response.json().get("models", [])
    model_names = {
        model.get("name")
        for model in models
        if isinstance(model, dict)
    }

    assert settings.ollama_model in model_names, (
        f"Required model '{settings.ollama_model}' is not installed. "
        f"Installed: {sorted(name for name in model_names if name)}"
    )


def test_real_gemma_generates_expected_token():
    answer = generate(
        [
            {
                "role": "system",
                "content": (
                    "Return only the exact token FLEXIN-7842. "
                    "Do not add explanation or markdown."
                ),
            },
            {
                "role": "user",
                "content": "Return the requested token.",
            },
        ]
    )

    assert "FLEXIN-7842" in answer.strip().replace("`", "")


def test_real_gemma_uses_supplied_rag_context():
    answer = generate(
        [
            {
                "role": "system",
                "content": (
                    "Answer only from the supplied context. "
                    "Respond in one short sentence."
                ),
            },
            {
                "role": "user",
                "content": (
                    "CONTEXT: The internal project codename is ORION-917.\n"
                    "QUESTION: What is the internal project codename?"
                ),
            },
        ]
    )

    assert "ORION-917" in answer.upper()
