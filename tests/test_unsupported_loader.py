"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : tests/test_unsupported_loader.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Verifies unsupported file extensions are rejected during ingestion.
===============================================================================
"""
import pytest
from app.ingestion.loaders import extract


def test_unsupported_file_type_rejected(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("a,b,c", encoding="utf-8")

    with pytest.raises(ValueError):
        extract(path)
