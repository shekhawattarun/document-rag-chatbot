"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : tests/conftest.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Provides shared pytest fixtures and reusable test setup for the RAG
    application unit test suite.
===============================================================================
"""
import pytest


@pytest.fixture
def sample_text():
    return (
        "Employees are entitled to 24 days of annual leave. "
        "Unused leave may be carried forward according to company policy."
    )
