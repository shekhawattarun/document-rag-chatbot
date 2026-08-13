"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : tests/test_txt_loader.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Tests extraction of text from TXT files and validates page metadata.
===============================================================================
"""
from app.ingestion.loaders import extract


def test_txt_loader(tmp_path):
    path = tmp_path / "policy.txt"
    path.write_text("Annual leave is 24 days.", encoding="utf-8")

    pages = extract(path)

    assert len(pages) == 1
    assert "24 days" in pages[0].text
    assert pages[0].page is None


def test_empty_txt_returns_no_pages(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("   ", encoding="utf-8")

    assert extract(path) == []
