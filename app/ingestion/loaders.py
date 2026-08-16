"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : app/ingestion/loaders.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Extracts text from PDF, DOCX, TXT, and image documents. Image documents
    are processed through the locally installed Tesseract OCR engine.
    Structured logs capture document type, page counts, extracted character
    counts, OCR duration, and failures without logging document content.

Project Flow:
    Document Upload -> Text Extraction/OCR -> Chunking -> Embeddings ->
    FAISS Vector Store -> Top-K Retrieval -> Grounded LLM Response ->
    Source Citations
===============================================================================
"""
from dataclasses import dataclass
from pathlib import Path
import time

from docx import Document
from PIL import Image
from pypdf import PdfReader
import pytesseract

from app.core.logging import get_logger


logger = get_logger(__name__)

SUPPORTED = {".pdf", ".docx", ".txt", ".png", ".jpg", ".jpeg"}


@dataclass
class ExtractedPage:
    text: str
    page: int | None


def extract(path: Path) -> list[ExtractedPage]:
    ext = path.suffix.lower()
    started = time.perf_counter()

    logger.info(
        "Document extraction started | file=%s | type=%s",
        path.name,
        ext,
    )

    if ext not in SUPPORTED:
        logger.error(
            "Unsupported document type | file=%s | type=%s",
            path.name,
            ext,
        )
        raise ValueError(f"Unsupported file type: {ext}")

    try:
        if ext == ".pdf":
            reader = PdfReader(str(path))
            pages = []

            for page_number, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    pages.append(ExtractedPage(text, page_number))

            elapsed_ms = (time.perf_counter() - started) * 1000
            logger.info(
                "PDF extraction completed | file=%s | pages=%s | chars=%s | duration_ms=%.2f",
                path.name,
                len(pages),
                sum(len(item.text) for item in pages),
                elapsed_ms,
            )
            return pages

        if ext == ".docx":
            doc = Document(str(path))
            text = "\n".join(
                paragraph.text
                for paragraph in doc.paragraphs
                if paragraph.text.strip()
            )
            pages = [ExtractedPage(text, None)] if text.strip() else []

            elapsed_ms = (time.perf_counter() - started) * 1000
            logger.info(
                "DOCX extraction completed | file=%s | chars=%s | duration_ms=%.2f",
                path.name,
                len(text),
                elapsed_ms,
            )
            return pages

        if ext == ".txt":
            text = path.read_text(encoding="utf-8", errors="ignore")
            pages = [ExtractedPage(text, None)] if text.strip() else []

            elapsed_ms = (time.perf_counter() - started) * 1000
            logger.info(
                "TXT extraction completed | file=%s | chars=%s | duration_ms=%.2f",
                path.name,
                len(text),
                elapsed_ms,
            )
            return pages

        logger.info("OCR started | file=%s", path.name)
        text = pytesseract.image_to_string(Image.open(path))
        pages = [ExtractedPage(text, 1)] if text.strip() else []

        elapsed_ms = (time.perf_counter() - started) * 1000
        logger.info(
            "OCR completed | file=%s | chars=%s | duration_ms=%.2f",
            path.name,
            len(text),
            elapsed_ms,
        )
        return pages

    except Exception:
        logger.exception(
            "Document extraction failed | file=%s | type=%s",
            path.name,
            ext,
        )
        raise
