"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : app/rag/pipeline.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Orchestrates document ingestion, vector retrieval, context construction, grounded LLM generation, citations, and conversational context.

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

from pathlib import Path
from uuid import uuid4

from app.core.config import get_settings
from app.ingestion.loaders import extract
from app.llm.ollama import generate
from app.memory.chat_memory import memory
from app.rag.chunker import chunk_text
from app.rag.services import embeddings
from app.vectorstore.store import Chunk, store

NOT_FOUND = "I could not find this information in the uploaded documents."


class Pipeline:
    def __init__(self):
        self.s = get_settings()

    def ingest(self, path: Path, filename: str, document_id: str | None = None):
        document_id = document_id or str(uuid4())
        chunks = []
        texts = []
        number = 0

        for page in extract(path):
            for text in chunk_text(page.text, self.s.chunk_size, self.s.chunk_overlap):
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
            raise ValueError("No text could be extracted from this file.")

        store().add(embeddings().documents(texts), chunks)
        return document_id, len(chunks)

    def retrieve(self, question: str, cid: str):
        history = memory().recent(cid, self.s.max_history_messages)
        history_text = "\n".join(
            f"{m['role']}: {m['content']}" for m in history
        )
        search_text = (
            f"{history_text}\nCurrent question: {question}"
            if history_text else question
        )
        q = embeddings().query(search_text)
        return [
            h for h in store().search(q, self.s.top_k)
            if h.score >= self.s.min_relevance_score
        ]

    def answer(self, question: str, cid: str):
        hits = self.retrieve(question, cid)
        if not hits:
            memory().add(cid, "user", question)
            memory().add(cid, "assistant", NOT_FOUND)
            return NOT_FOUND, []

        context_blocks = []
        sources = []

        for rank, h in enumerate(hits, start=1):
            page = f", Page {h.chunk.page}" if h.chunk.page is not None else ""
            context_blocks.append(
                f"[SOURCE {rank} | {h.chunk.filename}{page} | "
                f"{h.chunk.chunk_id}]\n{h.chunk.text}"
            )
            sources.append(
                {
                    "rank": rank,
                    "document": h.chunk.filename,
                    "page": h.chunk.page,
                    "chunk_id": h.chunk.chunk_id,
                    "score": round(h.score, 4),
                    "excerpt": h.chunk.text[:300] + ("..." if len(h.chunk.text) > 300 else ""),
                }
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
        messages.extend(memory().recent(cid, self.s.max_history_messages))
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

        answer = generate(messages)
        memory().add(cid, "user", question)
        memory().add(cid, "assistant", answer)
        return answer, sources


_pipeline = Pipeline()


def pipeline():
    return _pipeline
