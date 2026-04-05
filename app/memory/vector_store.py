"""
app/memory/vector_store.py

Dual-backend vector memory:
  - FAISS for fast similarity search (in-process, GPU-optional)
  - ChromaDB for persistent filtered queries

Stores embeddings of processed emails for:
  1. Duplicate detection
  2. Similar-email retrieval
  3. Conversation threading
  4. Pattern learning
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger
from sentence_transformers import SentenceTransformer

# ─── Data contracts ───────────────────────────────────────────────────────────

@dataclass
class MemoryRecord:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    text: str = ""
    metadata: dict = field(default_factory=dict)
    embedding: Optional[list[float]] = field(default=None, repr=False)
    timestamp: float = field(default_factory=time.time)
    source: str = "email"   # email | document | feedback


@dataclass
class SearchResult:
    record: MemoryRecord
    score: float            # cosine similarity 0–1
    distance: float         # L2 distance


# ─── Vector Store ─────────────────────────────────────────────────────────────

class VectorStore:
    """
    Hybrid FAISS + ChromaDB vector store for email memory.

    FAISS: ultra-fast nearest-neighbor search
    ChromaDB: persistent storage + metadata filtering
    """

    EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    FAISS_DIM = 384
    PERSIST_DIR = Path("data/vector_store")
    FAISS_INDEX_PATH = PERSIST_DIR / "faiss.index"
    METADATA_PATH = PERSIST_DIR / "metadata.jsonl"

    def __init__(self):
        self.PERSIST_DIR.mkdir(parents=True, exist_ok=True)

        # Embedding model
        self.embedder = SentenceTransformer(self.EMBED_MODEL)
        logger.info(f"VectorStore: embedding model={self.EMBED_MODEL}")

        # FAISS index
        self._init_faiss()

        # ChromaDB (persistent)
        self._init_chroma()

        # In-memory metadata lookup
        self._id_map: list[str] = []           # faiss idx → record id
        self._metadata: dict[str, dict] = {}   # record id → metadata

        # Load existing records
        self._load_metadata()

    # ── Public API ────────────────────────────────────────────────────────────

    def add(self, text: str, metadata: dict = None, source: str = "email") -> str:
        """Embed + store a record. Returns record ID."""
        embedding = self._embed(text)
        record_id = str(uuid.uuid4())
        meta = metadata or {}
        meta["source"] = source
        meta["timestamp"] = time.time()

        # FAISS
        self._faiss_index.add(np.array([embedding], dtype=np.float32))
        self._id_map.append(record_id)

        # ChromaDB
        try:
            self._chroma_collection.add(
                ids=[record_id],
                embeddings=[embedding.tolist()],
                documents=[text[:2000]],  # ChromaDB document limit
                metadatas=[meta],
            )
        except Exception as e:
            logger.warning(f"ChromaDB add failed: {e}")

        # Metadata cache
        self._metadata[record_id] = meta
        self._append_metadata(record_id, text, meta)

        return record_id

    def search(
        self,
        query: str,
        k: int = 5,
        filter_source: Optional[str] = None,
        min_score: float = 0.3,
    ) -> list[SearchResult]:
        """Search for similar records."""
        if self._faiss_index.ntotal == 0:
            return []

        embedding = self._embed(query)
        k = min(k, self._faiss_index.ntotal)

        distances, indices = self._faiss_index.search(
            np.array([embedding], dtype=np.float32), k
        )

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self._id_map):
                continue
            record_id = self._id_map[idx]
            meta = self._metadata.get(record_id, {})

            # Filter by source
            if filter_source and meta.get("source") != filter_source:
                continue

            # Convert L2 distance to cosine similarity approximation
            score = max(0.0, 1.0 - dist / 4.0)
            if score < min_score:
                continue

            results.append(SearchResult(
                record=MemoryRecord(
                    id=record_id,
                    text="",  # not stored in FAISS
                    metadata=meta,
                    timestamp=meta.get("timestamp", 0),
                ),
                score=score,
                distance=float(dist),
            ))

        return sorted(results, key=lambda r: r.score, reverse=True)

    def is_duplicate(self, text: str, threshold: float = 0.95) -> tuple[bool, Optional[str]]:
        """Check if a near-identical record already exists."""
        results = self.search(text, k=1, min_score=threshold)
        if results:
            return True, results[0].record.id
        return False, None

    def save(self):
        """Persist FAISS index to disk."""
        import faiss
        faiss.write_index(self._faiss_index, str(self.FAISS_INDEX_PATH))
        logger.info(f"FAISS index saved ({self._faiss_index.ntotal} vectors)")

    def stats(self) -> dict:
        return {
            "total_records": self._faiss_index.ntotal,
            "embed_model": self.EMBED_MODEL,
            "faiss_dim": self.FAISS_DIM,
        }

    # ── Internal ──────────────────────────────────────────────────────────────

    def _init_faiss(self):
        import faiss
        if self.FAISS_INDEX_PATH.exists():
            self._faiss_index = faiss.read_index(str(self.FAISS_INDEX_PATH))
            logger.info(f"FAISS: loaded {self._faiss_index.ntotal} vectors")
        else:
            self._faiss_index = faiss.IndexFlatL2(self.FAISS_DIM)
            logger.info("FAISS: new index created")

    def _init_chroma(self):
        try:
            import chromadb
            client = chromadb.PersistentClient(path=str(self.PERSIST_DIR / "chroma"))
            self._chroma_collection = client.get_or_create_collection(
                name="autopilot_inbox",
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(f"ChromaDB: {self._chroma_collection.count()} records")
        except Exception as e:
            logger.warning(f"ChromaDB unavailable: {e}")
            self._chroma_collection = None

    def _embed(self, text: str) -> np.ndarray:
        return self.embedder.encode(text, normalize_embeddings=True)

    def _append_metadata(self, record_id: str, text: str, meta: dict):
        record = {"id": record_id, "text": text[:200], **meta}
        with open(self.METADATA_PATH, "a") as f:
            f.write(json.dumps(record) + "\n")

    def _load_metadata(self):
        if not self.METADATA_PATH.exists():
            return
        with open(self.METADATA_PATH) as f:
            for line in f:
                try:
                    record = json.loads(line.strip())
                    self._metadata[record["id"]] = record
                except Exception:
                    pass
        logger.info(f"Loaded {len(self._metadata)} metadata records")
