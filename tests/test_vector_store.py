"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : tests/test_vector_store.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Tests FAISS vector insertion, similarity search, document aggregation,
    persistence cleanup, and empty-index behavior.
===============================================================================
"""
import numpy as np
from app.vectorstore.store import Chunk, Store


def make_store(tmp_path, monkeypatch):
    from app.core import config

    config.get_settings.cache_clear()
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path))
    config.get_settings.cache_clear()

    return Store()


def test_store_add_and_search(tmp_path, monkeypatch):
    vector_store = make_store(tmp_path, monkeypatch)

    vectors = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype="float32",
    )

    chunks = [
        Chunk("d1", "a.txt", None, "d1:1", "alpha"),
        Chunk("d2", "b.txt", None, "d2:1", "beta"),
    ]

    vector_store.add(vectors, chunks)

    hits = vector_store.search(
        np.array([[1.0, 0.0]], dtype="float32"),
        2,
    )

    assert len(hits) == 2
    assert hits[0].chunk.text == "alpha"
    assert hits[0].score >= hits[1].score


def test_documents_aggregates_chunk_counts(tmp_path, monkeypatch):
    vector_store = make_store(tmp_path, monkeypatch)

    vectors = np.array(
        [
            [1.0, 0.0],
            [0.9, 0.1],
        ],
        dtype="float32",
    )

    chunks = [
        Chunk("d1", "a.txt", None, "d1:1", "one"),
        Chunk("d1", "a.txt", None, "d1:2", "two"),
    ]

    vector_store.add(vectors, chunks)

    docs = vector_store.documents()

    assert len(docs) == 1
    assert docs[0]["chunk_count"] == 2


def test_empty_store_search_returns_empty(tmp_path, monkeypatch):
    vector_store = make_store(tmp_path, monkeypatch)

    hits = vector_store.search(
        np.array([[1.0, 0.0]], dtype="float32"),
        5,
    )

    assert hits == []


def test_clear_removes_index_and_metadata(tmp_path, monkeypatch):
    vector_store = make_store(tmp_path, monkeypatch)

    vectors = np.array([[1.0, 0.0]], dtype="float32")
    chunks = [Chunk("d1", "a.txt", None, "d1:1", "alpha")]

    vector_store.add(vectors, chunks)
    vector_store.clear()

    assert vector_store.size == 0
