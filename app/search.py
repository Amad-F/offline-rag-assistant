"""Hybrid retriever: vector search in LanceDB + BM25, merged with reciprocal rank fusion."""

import threading

from . import config
from .retrieval import BM25, reciprocal_rank_fusion

MODES = ("hybrid", "vector", "keyword")


class HybridRetriever:
    def __init__(self):
        self._lock = threading.Lock()
        self.table = None
        self.chunks: list[dict] = []
        self.bm25: BM25 | None = None

    def refresh(self) -> None:
        """Reload the table and rebuild the keyword index (call after re-indexing)."""
        from .indexer import open_table, read_rows

        table = open_table()
        rows = read_rows(table)
        chunks = [{"source": r["source"], "chunk_id": r["chunk_id"], "text": r["text"]} for r in rows]
        bm25 = BM25([c["text"] for c in chunks]) if chunks else None
        with self._lock:
            self.table, self.chunks, self.bm25 = table, chunks, bm25

    @property
    def sources(self) -> list[str]:
        return sorted({c["source"] for c in self.chunks})

    def search(self, query: str, k: int | None = None, mode: str = "hybrid") -> list[dict]:
        from .indexer import embed

        k = k or config.TOP_K
        with self._lock:
            table, chunks, bm25 = self.table, self.chunks, self.bm25
        if table is None or not chunks:
            return []

        by_key = {(c["source"], c["chunk_id"]): c for c in chunks}
        rankings = []

        if mode in ("hybrid", "vector"):
            hits = table.search(embed([query])[0]).limit(config.CANDIDATES).to_list()
            rankings.append([(h["source"], h["chunk_id"]) for h in hits])

        if mode in ("hybrid", "keyword") and bm25 is not None:
            idx = bm25.top_k(query, config.CANDIDATES)
            rankings.append([(chunks[i]["source"], chunks[i]["chunk_id"]) for i in idx])

        fused = reciprocal_rank_fusion(rankings)
        return [by_key[key] for key in fused[:k] if key in by_key]
