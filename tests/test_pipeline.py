"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : tests/test_pipeline.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Tests RAG pipeline behavior including ingestion, no-result fallback,
    relevance filtering, prompt construction, answer generation, and citations.
===============================================================================
"""
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from app.rag.pipeline import Pipeline, NOT_FOUND
from app.vectorstore.store import Hit, Chunk


def test_answer_returns_not_found_when_no_hits(monkeypatch):
    p = Pipeline()
    monkeypatch.setattr(p, "retrieve", lambda question, cid: [])

    answer, sources = p.answer("Unknown question", "c1")

    assert answer == NOT_FOUND
    assert sources == []


def test_answer_returns_citations(monkeypatch):
    p = Pipeline()

    hit = Hit(
        chunk=Chunk(
            document_id="d1",
            filename="policy.txt",
            page=None,
            chunk_id="d1:1",
            text="Employees receive 24 annual leave days.",
        ),
        score=0.91,
    )

    monkeypatch.setattr(
        p,
        "retrieve",
        lambda question, cid: [hit],
    )

    with patch(
        "app.rag.pipeline.generate",
        return_value="Employees receive 24 annual leave days. [Source 1]",
    ):
        answer, sources = p.answer("How much leave?", "c2")

    assert "24 annual leave days" in answer
    assert len(sources) == 1
    assert sources[0]["document"] == "policy.txt"
    assert sources[0]["score"] == 0.91


def test_retrieve_filters_low_scores(monkeypatch):
    p = Pipeline()
    p.s.min_relevance_score = 0.5
    p.s.top_k = 5

    fake_hits = [
        Hit(Chunk("d1", "a.txt", None, "d1:1", "a"), 0.8),
        Hit(Chunk("d2", "b.txt", None, "d2:1", "b"), 0.2),
    ]

    class FakeEmbeddings:
        def query(self, _text):
            return np.array([[1.0, 0.0]], dtype="float32")

    class FakeStore:
        def search(self, _q, _k):
            return fake_hits

    with patch("app.rag.pipeline.embeddings", return_value=FakeEmbeddings()),          patch("app.rag.pipeline.store", return_value=FakeStore()):
        hits = p.retrieve("question", "c3")

    assert len(hits) == 1
    assert hits[0].score == 0.8
