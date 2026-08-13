"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : tests/test_pdf_loader.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Tests PDF ingestion behavior by mocking the PDF reader so the unit test
    remains deterministic and does not require generating a real PDF file.
===============================================================================
"""
from unittest.mock import patch
from app.ingestion.loaders import extract


class FakePage:
    def __init__(self, text):
        self._text = text

    def extract_text(self):
        return self._text


class FakeReader:
    def __init__(self, *_args, **_kwargs):
        self.pages = [
            FakePage("Page one text"),
            FakePage("Page two text"),
        ]


def test_pdf_loader(tmp_path):
    path = tmp_path / "sample.pdf"
    path.write_bytes(b"%PDF")

    with patch("app.ingestion.loaders.PdfReader", FakeReader):
        pages = extract(path)

    assert len(pages) == 2
    assert pages[0].page == 1
    assert pages[1].page == 2
    assert pages[1].text == "Page two text"
