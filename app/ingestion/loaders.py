"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : app/ingestion/loaders.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Extracts text from PDF, DOCX, TXT, and image documents; image documents are processed through Tesseract OCR.

Project Flow:
    Document Upload -> Text Extraction/OCR -> Chunking -> Embeddings ->
    FAISS Vector Store -> Top-K Retrieval -> Grounded LLM Response ->
    Source Citations

Notes:
    This module is part of the initial reference implementation of the
    Document-Aware AI Chatbot. The solution is designed to answer questions
    using retrieved evidence from uploaded documents rather than relying on
    unsupported external knowledge.
===============================================================================
"""

from dataclasses import dataclass
from pathlib import Path
from docx import Document
from PIL import Image
from pypdf import PdfReader
import pytesseract

SUPPORTED = {".pdf", ".docx", ".txt", ".png", ".jpg", ".jpeg"}


@dataclass
class ExtractedPage:
    text: str
    page: int | None


def extract(path: Path) -> list[ExtractedPage]:
    ext = path.suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported file type: {ext}")

    if ext == ".pdf":
        reader = PdfReader(str(path))
        return [
            ExtractedPage(page.extract_text() or "", i)
            for i, page in enumerate(reader.pages, start=1)
            if (page.extract_text() or "").strip()
        ]

    if ext == ".docx":
        doc = Document(str(path))
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        return [ExtractedPage(text, None)] if text.strip() else []

    if ext == ".txt":
        text = path.read_text(encoding="utf-8", errors="ignore")
        return [ExtractedPage(text, None)] if text.strip() else []

    text = pytesseract.image_to_string(Image.open(path))
    return [ExtractedPage(text, 1)] if text.strip() else []
