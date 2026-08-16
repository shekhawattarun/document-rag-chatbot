"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : app/rag/pipeline.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Orchestrates document ingestion, chunking, embeddings, FAISS indexing,
    conversation-aware retrieval, relevance filtering, context construction,
    grounded Ollama generation, and source citation creation. Stage-level logs
    expose retrieval counts, relevance decisions, timings, and final status.

Project Flow:
    Upload -> Extract/OCR -> Chunk -> Embed -> FAISS ->
    Query Embed -> Top-K Search -> Relevance Filter ->
    Grounded Prompt -> Gemma 3 4B -> Answer + Citations
===============================================================================
"""
from pathlib import Path
from uuid import uuid4
import time

from app.core.config import get_settings
from app.core.logging import get_logger
from app.ingestion.loaders import extract
from app.llm.ollama import generate
from app.memory.chat_memory import memory
from app.rag.chunker import chunk_text
from app.rag.services import embeddings
from app.vectorstore.store import Chunk, store


logger = get_logger(__name__)

NOT_FOUND = "I could not find this information in the uploaded documents."


class Pipeline:
    def __init__(self):
        self.s = get_settings()

    def ingest(
        self,
        path: Path,
        filename: str,
        document_id: str | None = None,
    ):
        started = time.perf_counter()
        document_id = document_id or str(uuid4())

        logger.info(
            "RAG ingestion started | document_id=%s | file=%s",
            document_id,
            filename,
        )

        chunks = []
        texts = []
        number = 0

        pages = extract(path)

        logger.info(
            "Extraction stage completed | document_id=%s | pages=%s",
            document_id,
            len(pages),
        )

        for page in pages:
            page_chunks = chunk_text(
                page.text,
                self.s.chunk_size,
                self.s.chunk_overlap,
            )

            logger.info(
                "Page chunking completed | document_id=%s | page=%s | chunks=%s",
                document_id,
                page.page,
                len(page_chunks),
            )

            for text in page_chunks:
                number += 1
                chunks.append(
                    Chunk(
                        document_id=document_id,
                        filename=filename,
                        page=page.page,
                        chunk_id=f"{document_id}:{number}",
                        text=text,
                    )
                )
                texts.append(text)

        if not chunks:
            logger.error(
                "RAG ingestion failed | document_id=%s | reason=no_extractable_text",
                document_id,
            )
            raise ValueError("No text could be extracted from this file.")

        logger.info(
            "Embedding stage starting | document_id=%s | chunks=%s",
            document_id,
            len(texts),
        )

        vectors = embeddings().documents(texts)
        store().add(vectors, chunks)

        logger.info(
            "RAG ingestion completed | document_id=%s | chunks=%s | duration_ms=%.2f",
            document_id,
            len(chunks),
            (time.perf_counter() - started) * 1000,
        )

        return document_id, len(chunks)

    def retrieve(self, question: str, cid: str):
        started = time.perf_counter()

        logger.info(
            "RAG retrieval started | conversation_id=%s | question_chars=%s | top_k=%s",
            cid,
            len(question),
            self.s.top_k,
        )

        history = memory().recent(
            cid,
            self.s.max_history_messages,
        )

        history_text = "\n".join(
            f"{m['role']}: {m['content']}"
            for m in history
        )

        search_text = (
            f"{history_text}\nCurrent question: {question}"
            if history_text
            else question
        )

        q = embeddings().query(search_text)
        raw_hits = store().search(q, self.s.top_k)

        hits = [
            hit
            for hit in raw_hits
            if hit.score >= self.s.min_relevance_score
        ]

        logger.info(
            "Relevance filtering completed | conversation_id=%s | retrieved=%s | accepted=%s | threshold=%.4f | duration_ms=%.2f",
            cid,
            len(raw_hits),
            len(hits),
            self.s.min_relevance_score,
            (time.perf_counter() - started) * 1000,
        )

        return hits

    def answer(self, question: str, cid: str):
        started = time.perf_counter()

        logger.info(
            "RAG answer started | conversation_id=%s | question_chars=%s",
            cid,
            len(question),
        )

        hits = self.retrieve(question, cid)

        if not hits:
            logger.warning(
                "No relevant document evidence | conversation_id=%s",
                cid,
            )

            memory().add(cid, "user", question)
            memory().add(cid, "assistant", NOT_FOUND)
            return NOT_FOUND, []

        context_blocks = []
        sources = []

        for rank, hit in enumerate(hits, start=1):
            page = (
                f", Page {hit.chunk.page}"
                if hit.chunk.page is not None
                else ""
            )

            context_blocks.append(
                f"[SOURCE {rank} | {hit.chunk.filename}{page} | "
                f"{hit.chunk.chunk_id}]\n{hit.chunk.text}"
            )

            sources.append(
                {
                    "rank": rank,
                    "document": hit.chunk.filename,
                    "page": hit.chunk.page,
                    "chunk_id": hit.chunk.chunk_id,
                    "score": round(hit.score, 4),
                    "excerpt": (
                        hit.chunk.text[:300]
                        + ("..." if len(hit.chunk.text) > 300 else "")
                    ),
                }
            )

        logger.info(
            "RAG context assembled | conversation_id=%s | sources=%s",
            cid,
            len(sources),
        )

        system = (
            "You are a document-grounded RAG assistant. "
            "Answer ONLY from the supplied document context. "
            "Never use outside knowledge. "
            "If evidence is insufficient, answer exactly: "
            "'I could not find this information in the uploaded documents.' "
            "Cite factual claims as [Source 1], [Source 2], etc. "
            "Never invent citations."
        )

        messages = [{"role": "system", "content": system}]
        messages.extend(
            memory().recent(
                cid,
                self.s.max_history_messages,
            )
        )

        messages.append(
            {
                "role": "user",
                "content": (
                    "DOCUMENT CONTEXT:\n\n"
                    + "\n\n".join(context_blocks)
                    + f"\n\nQUESTION:\n{question}"
                ),
            }
        )

        logger.info(
            "Grounded generation starting | conversation_id=%s | model=%s | sources=%s",
            cid,
            self.s.ollama_model,
            len(sources),
        )

        answer = generate(messages)

        memory().add(cid, "user", question)
        memory().add(cid, "assistant", answer)

        logger.info(
            "RAG answer completed | conversation_id=%s | answer_chars=%s | citations=%s | duration_ms=%.2f",
            cid,
            len(answer),
            len(sources),
            (time.perf_counter() - started) * 1000,
        )

        return answer, sources


_pipeline = Pipeline()


def pipeline():
    return _pipeline
