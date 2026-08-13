"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : app/core/config.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Defines environment-driven application settings, model configuration, retrieval parameters, and storage paths.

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

from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Document RAG Chatbot"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "gemma3:4b"
    top_k: int = 5
    chunk_size: int = 700
    chunk_overlap: int = 100
    min_relevance_score: float = 0.25
    max_history_messages: int = 6
    storage_dir: str = "storage"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @property
    def storage_path(self) -> Path:
        return Path(self.storage_dir)

    @property
    def uploads_path(self) -> Path:
        return self.storage_path / "uploads"

    @property
    def faiss_path(self) -> Path:
        return self.storage_path / "index.faiss"

    @property
    def chunks_path(self) -> Path:
        return self.storage_path / "chunks.json"


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.storage_path.mkdir(parents=True, exist_ok=True)
    s.uploads_path.mkdir(parents=True, exist_ok=True)
    return s
