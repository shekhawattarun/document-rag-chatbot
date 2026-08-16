"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : tests/test_image_loader.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Performs a REAL OCR integration test using the locally installed
    Tesseract executable. It creates an actual image containing known text,
    invokes the production image loader, and verifies OCR output.

Important:
    NO pytesseract/Tesseract mocking is used.
===============================================================================
"""
from pathlib import Path
import pytesseract
from PIL import Image, ImageDraw, ImageFont
from app.ingestion.loaders import extract


def _font(size: int = 52):
    candidates = [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def test_real_tesseract_ocr_reads_generated_image(tmp_path):
    assert pytesseract.get_tesseract_version() is not None

    image_path = tmp_path / "real_ocr_test.png"
    image = Image.new("RGB", (1400, 420), "white")
    draw = ImageDraw.Draw(image)
    font = _font()

    draw.text((70, 80), "RAG OCR TEST", fill="black", font=font)
    draw.text((70, 210), "FLEXIN 7842", fill="black", font=font)
    image.save(image_path)

    pages = extract(image_path)

    assert len(pages) == 1
    assert pages[0].page == 1

    normalized = " ".join(pages[0].text.upper().split())
    assert "RAG OCR TEST" in normalized
    assert "FLEXIN" in normalized
    assert "7842" in normalized
