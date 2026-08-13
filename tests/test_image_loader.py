"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : tests/test_image_loader.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Tests image ingestion and OCR integration by mocking Tesseract output.
===============================================================================
"""
from unittest.mock import patch
from PIL import Image
from app.ingestion.loaders import extract


def test_image_loader_uses_ocr(tmp_path):
    path = tmp_path / "notice.png"
    Image.new("RGB", (20, 20)).save(path)

    with patch(
        "app.ingestion.loaders.pytesseract.image_to_string",
        return_value="Emergency contact number is 100.",
    ):
        pages = extract(path)

    assert len(pages) == 1
    assert pages[0].page == 1
    assert "Emergency contact" in pages[0].text
