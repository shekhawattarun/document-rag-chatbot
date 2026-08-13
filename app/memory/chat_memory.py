"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : app/memory/chat_memory.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Maintains lightweight in-memory conversation history for follow-up questions and contextual retrieval.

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

from collections import defaultdict


class Memory:
    def __init__(self):
        self.data = defaultdict(list)

    def add(self, cid: str, role: str, content: str):
        self.data[cid].append({"role": role, "content": content})

    def get(self, cid: str):
        return list(self.data[cid])

    def recent(self, cid: str, n: int):
        return self.get(cid)[-n:]

    def clear(self, cid: str):
        self.data.pop(cid, None)


_memory = Memory()


def memory():
    return _memory
