"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : tests/test_chunker.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Tests text cleaning, chunk creation, overlap rules, empty content handling,
    and validation of chunking parameters.
===============================================================================
"""
import pytest
from app.rag.chunker import clean_text, chunk_text


def test_clean_text_collapses_spaces_and_blank_lines():
    assert clean_text("A    B\n\n\nC") == "A B\n\nC"


def test_short_text_returns_single_chunk():
    assert chunk_text("hello world", 100, 10) == ["hello world"]


def test_empty_text_returns_no_chunks():
    assert chunk_text("   \n\n ", 100, 10) == []


def test_long_text_creates_multiple_chunks():
    chunks = chunk_text(" ".join(["Sentence."] * 200), 200, 40)
    assert len(chunks) > 1
    assert all(chunk.strip() for chunk in chunks)


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_text("hello", 100, 100)


def test_negative_overlap_rejected():
    with pytest.raises(ValueError):
        chunk_text("hello", 100, -1)


def test_zero_chunk_size_rejected():
    with pytest.raises(ValueError):
        chunk_text("hello", 0, 0)
