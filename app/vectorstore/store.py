"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : app/vectorstore/store.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Provides persistent FAISS vector storage, similarity search, metadata
    persistence, document aggregation, duplicate-file replacement, and index
    cleanup.

Duplicate Filename Rule:
    A normalized filename identifies one logical document. Re-uploading the
    same filename replaces the earlier document completely instead of adding
    duplicate entries.

    Example:
        project_orion_brief.docx  -> first upload
        Project_Orion_Brief.docx  -> replaces the previous logical document

    Filename comparison uses:
        filename.strip().casefold()

Consistency Rule:
    FAISS vector positions and metadata records must remain one-to-one:

        FAISS vector 0 <-> records[0]
        FAISS vector 1 <-> records[1]
        ...

    Therefore, document replacement rebuilds the FAISS IndexFlatIP with only
    the retained vectors before appending the new replacement vectors.

Security / Logging:
    Logs include filenames, counts, scores, dimensions, and timings.
    Raw document contents and embedding vectors are never logged.

Project Flow:
    Embeddings -> Replace/Add in FAISS -> Metadata Persistence ->
    Top-K Similarity Retrieval -> RAG Context
===============================================================================
"""
from dataclasses import asdict, dataclass
import json
from threading import RLock
import time

import faiss
import numpy as np

from app.core.config import get_settings
from app.core.logging import get_logger


logger = get_logger(__name__)


@dataclass
class Chunk:
    document_id: str
    filename: str
    page: int | None
    chunk_id: str
    text: str


@dataclass
class Hit:
    chunk: Chunk
    score: float


def _normalized_filename(filename: str) -> str:
    """
    Return a case-insensitive normalized logical filename.
    """
    return filename.strip().casefold()


class Store:
    def __init__(self):
        self.s = get_settings()
        self.lock = RLock()
        self.records: list[Chunk] = []
        self.index = None
        self._load()

    def _validate_consistency(self) -> None:
        """
        Ensure vector positions and metadata records remain exactly aligned.

        A mismatch makes retrieval metadata unreliable, so fail loudly instead
        of continuing with potentially incorrect citations.
        """
        vector_count = self.index.ntotal if self.index is not None else 0
        record_count = len(self.records)

        if vector_count != record_count:
            logger.error(
                "FAISS metadata consistency failure | vectors=%s | records=%s",
                vector_count,
                record_count,
            )
            raise RuntimeError(
                "FAISS index and chunk metadata are inconsistent: "
                f"vectors={vector_count}, records={record_count}. "
                "Clear and re-ingest documents once to rebuild a clean index."
            )

    def _load(self):
        started = time.perf_counter()

        if self.s.chunks_path.exists():
            raw = json.loads(
                self.s.chunks_path.read_text(encoding="utf-8")
            )
            self.records = [Chunk(**x) for x in raw]

        if self.s.faiss_path.exists():
            self.index = faiss.read_index(str(self.s.faiss_path))

        logger.info(
            "FAISS store loaded | records=%s | index_vectors=%s | duration_ms=%.2f",
            len(self.records),
            self.index.ntotal if self.index is not None else 0,
            (time.perf_counter() - started) * 1000,
        )

        self._validate_consistency()

    @property
    def size(self):
        return len(self.records)

    def _save(self):
        self._validate_consistency()

        self.s.chunks_path.write_text(
            json.dumps(
                [asdict(x) for x in self.records],
                indent=2,
            ),
            encoding="utf-8",
        )

        if self.index is not None:
            faiss.write_index(
                self.index,
                str(self.s.faiss_path),
            )
        else:
            self.s.faiss_path.unlink(missing_ok=True)

        logger.info(
            "FAISS store persisted | records=%s | index_vectors=%s",
            len(self.records),
            self.index.ntotal if self.index is not None else 0,
        )

    def _reconstruct_vectors(
        self,
        indices: list[int],
    ) -> np.ndarray | None:
        """
        Reconstruct selected vectors from the current flat FAISS index.

        IndexFlatIP supports vector reconstruction, allowing us to rebuild the
        index after removing a logical document without re-embedding all
        retained chunks.
        """
        if not indices:
            return None

        if self.index is None:
            raise RuntimeError(
                "Cannot reconstruct vectors because FAISS index is missing."
            )

        vectors = np.vstack(
            [
                np.asarray(
                    self.index.reconstruct(int(i)),
                    dtype="float32",
                )
                for i in indices
            ]
        )

        return np.asarray(vectors, dtype="float32")

    def replace_document(
        self,
        vectors: np.ndarray,
        chunks: list[Chunk],
    ) -> int:
        """
        Add a new logical document or replace an existing document with the
        same normalized filename.

        Returns:
            Number of old chunks removed.
        """
        if not chunks:
            logger.warning(
                "FAISS replace skipped | reason=no_chunks"
            )
            return 0

        vectors = np.asarray(
            vectors,
            dtype="float32",
        )

        if vectors.ndim != 2:
            raise ValueError(
                "Document vectors must be a two-dimensional array."
            )

        if vectors.shape[0] != len(chunks):
            raise ValueError(
                "Embedding/vector count must equal chunk metadata count."
            )

        logical_name = _normalized_filename(
            chunks[0].filename
        )

        if any(
            _normalized_filename(chunk.filename) != logical_name
            for chunk in chunks
        ):
            raise ValueError(
                "All chunks in one replacement operation must have "
                "the same logical filename."
            )

        started = time.perf_counter()

        with self.lock:
            self._validate_consistency()

            old_count = len(self.records)

            remove_indices = [
                i
                for i, record in enumerate(self.records)
                if _normalized_filename(record.filename) == logical_name
            ]

            keep_indices = [
                i
                for i in range(len(self.records))
                if i not in set(remove_indices)
            ]

            removed_count = len(remove_indices)

            if removed_count:
                logger.info(
                    "Duplicate filename detected | file=%s | old_chunks=%s",
                    chunks[0].filename,
                    removed_count,
                )

            retained_records = [
                self.records[i]
                for i in keep_indices
            ]

            retained_vectors = self._reconstruct_vectors(
                keep_indices
            )

            dimension = vectors.shape[1]

            if retained_vectors is not None:
                if retained_vectors.shape[1] != dimension:
                    raise ValueError(
                        "Embedding dimension mismatch during document "
                        "replacement."
                    )

                rebuilt_vectors = np.vstack(
                    [retained_vectors, vectors]
                ).astype("float32")
            else:
                rebuilt_vectors = vectors

            new_index = faiss.IndexFlatIP(dimension)
            new_index.add(rebuilt_vectors)

            self.index = new_index
            self.records = retained_records + chunks

            self._validate_consistency()
            self._save()

        logger.info(
            "FAISS document upsert completed | file=%s | removed_chunks=%s | "
            "added_chunks=%s | previous_records=%s | total_records=%s | "
            "total_vectors=%s | duration_ms=%.2f",
            chunks[0].filename,
            removed_count,
            len(chunks),
            old_count,
            len(self.records),
            self.index.ntotal if self.index is not None else 0,
            (time.perf_counter() - started) * 1000,
        )

        return removed_count

    def add(self, vectors: np.ndarray, chunks: list[Chunk]):
        """
        Backward-compatible entry point.

        All document additions now use replace-by-filename semantics so callers
        cannot accidentally create duplicate logical documents.
        """
        return self.replace_document(
            vectors,
            chunks,
        )

    def search(self, q: np.ndarray, k: int) -> list[Hit]:
        self._validate_consistency()

        if self.index is None or self.index.ntotal == 0:
            logger.warning(
                "FAISS search skipped | reason=empty_index"
            )
            return []

        started = time.perf_counter()
        requested_k = k
        k = min(
            k,
            self.index.ntotal,
        )

        logger.info(
            "FAISS search started | requested_top_k=%s | "
            "effective_top_k=%s | total_vectors=%s",
            requested_k,
            k,
            self.index.ntotal,
        )

        scores, ids = self.index.search(
            np.asarray(q, dtype="float32"),
            k,
        )

        hits = [
            Hit(
                self.records[int(i)],
                float(score),
            )
            for score, i in zip(
                scores[0],
                ids[0],
            )
            if i >= 0
        ]

        logger.info(
            "FAISS search completed | results=%s | top_score=%.4f | "
            "duration_ms=%.2f",
            len(hits),
            hits[0].score if hits else 0.0,
            (time.perf_counter() - started) * 1000,
        )

        for rank, hit in enumerate(hits, start=1):
            logger.info(
                "FAISS hit | rank=%s | file=%s | page=%s | "
                "chunk_id=%s | score=%.4f",
                rank,
                hit.chunk.filename,
                hit.chunk.page,
                hit.chunk.chunk_id,
                hit.score,
            )

        return hits

    def documents(self):
        """
        Return one document entry per normalized filename.

        Under normal operation there is only one document_id per filename
        because replacements remove prior chunks before the new version is
        inserted.
        """
        self._validate_consistency()

        out: dict[str, dict] = {}

        for record in self.records:
            key = _normalized_filename(
                record.filename
            )

            if key not in out:
                out[key] = {
                    "document_id": record.document_id,
                    "filename": record.filename,
                    "chunk_count": 0,
                }

            out[key]["chunk_count"] += 1

        logger.info(
            "Document metadata listed | documents=%s | chunks=%s",
            len(out),
            len(self.records),
        )

        return list(out.values())

    def clear(self):
        with self.lock:
            previous_size = self.size
            self.index = None
            self.records = []

            self.s.faiss_path.unlink(
                missing_ok=True
            )
            self.s.chunks_path.unlink(
                missing_ok=True
            )

        logger.info(
            "FAISS store cleared | removed_records=%s",
            previous_size,
        )


_store = None


def store() -> Store:
    global _store

    if _store is None:
        _store = Store()

    return _store
