"""Hybrid BM25 + dense retrieval with Reciprocal Rank Fusion and cross-reference resolution."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from public_fiscal_mcp.corpus.manifest import read_chunks_jsonl
from public_fiscal_mcp.retrieval.bm25 import BM25Index, chunk_index_text
from public_fiscal_mcp.retrieval.embeddings import DenseIndex, Embedder, HashingEmbedder
from public_fiscal_mcp.retrieval.filters import (
    MetadataFilter,
    matches_filter,
    normalize_cfr_section,
)
from public_fiscal_mcp.schemas import CorpusModule, RegulatoryChunk


class RetrievedChunk(BaseModel):
    """Ranked chunk returned by ``HybridRetriever`` with per-channel scores."""

    model_config = ConfigDict(frozen=True)

    chunk: RegulatoryChunk
    rrf_score: float
    bm25_score: float | None = None
    bm25_rank: int | None = None
    dense_score: float | None = None
    dense_rank: int | None = None


def reciprocal_rank_fusion(
    bm25_hits: Sequence[tuple[int, float]],
    dense_hits: Sequence[tuple[int, float]],
    *,
    k: int = 60,
    bm25_weight: float = 1.0,
    dense_weight: float = 1.0,
) -> list[tuple[int, float]]:
    """Fuse two ranked lists using 1-indexed weighted Reciprocal Rank Fusion (RRF).

    Tie-breaking is deterministic by ``(-rrf_score, doc_index)``.
    """
    fused: dict[int, float] = defaultdict(float)
    for rank, (idx, _score) in enumerate(bm25_hits, start=1):
        fused[idx] += bm25_weight / (k + rank)
    for rank, (idx, _score) in enumerate(dense_hits, start=1):
        fused[idx] += dense_weight / (k + rank)
    ranked = sorted(fused.items(), key=lambda item: (-item[1], item[0]))
    return ranked


def load_corpus_chunks(processed_dir: Path) -> list[RegulatoryChunk]:
    """Load all normalized JSONL chunks from ``processed_dir`` in deterministic order."""
    if not processed_dir.exists():
        return []
    chunks: list[RegulatoryChunk] = []
    for jsonl_path in sorted(processed_dir.glob("*.jsonl")):
        chunks.extend(read_chunks_jsonl(jsonl_path))
    return chunks


class HybridRetriever:
    """Structure-aware hybrid retriever combining BM25, dense vectors, RRF, and strict filters."""

    def __init__(
        self,
        chunks: Sequence[RegulatoryChunk],
        *,
        embedder: Embedder | None = None,
        dense_index: DenseIndex | None = None,
    ) -> None:
        self._chunks: list[RegulatoryChunk] = list(chunks)
        self._embedder: Embedder = embedder or HashingEmbedder()
        self._bm25 = BM25Index(self._chunks)

        if dense_index is not None:
            if len(dense_index) != len(self._chunks):
                raise ValueError("dense_index length must match number of chunks.")
            self._dense = dense_index
        else:
            texts = [chunk_index_text(c) for c in self._chunks]
            vectors = self._embedder.embed_documents(texts) if texts else []
            self._dense = DenseIndex(vectors, model_name=self._embedder.model_name)

        self._by_cfr_section: dict[str, list[RegulatoryChunk]] = defaultdict(list)
        self._by_variable_code: dict[str, list[RegulatoryChunk]] = defaultdict(list)
        for chunk in self._chunks:
            section = chunk.metadata.hierarchy.section
            if section:
                self._by_cfr_section[section.lower()].append(chunk)
            var_code = chunk.metadata.hierarchy.variable_code
            if var_code:
                self._by_variable_code[var_code.lower()].append(chunk)

    @classmethod
    def from_processed_dir(
        cls,
        processed_dir: Path,
        *,
        embedder: Embedder | None = None,
    ) -> HybridRetriever:
        """Build a ``HybridRetriever`` directly from ``data/processed/*.jsonl``."""
        return cls(load_corpus_chunks(processed_dir), embedder=embedder)

    @property
    def chunks(self) -> tuple[RegulatoryChunk, ...]:
        """All indexed chunks in deterministic load order."""
        return tuple(self._chunks)

    @property
    def bm25_backend(self) -> str:
        """Active BM25 backend identifier."""
        return self._bm25.backend

    @property
    def dense_backend(self) -> str:
        """Active dense vector backend identifier."""
        return self._dense.backend

    def corpus_versions(self) -> dict[str, str]:
        """Return mapping of ``source_doc -> version_label`` across indexed chunks."""
        versions: dict[str, str] = {}
        for chunk in self._chunks:
            key = chunk.metadata.source_doc.value
            if key not in versions:
                versions[key] = chunk.metadata.version_label
        return versions

    def search(
        self,
        query: str,
        *,
        filters: MetadataFilter | None = None,
        top_k: int = 5,
        candidate_k: int = 30,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
    ) -> list[RetrievedChunk]:
        """Run strictly filtered hybrid search returning RRF-ranked chunks."""
        if not self._chunks or not query.strip() or top_k <= 0:
            return []

        allowed_indices: set[int] | None = None
        if filters is not None:
            allowed_indices = {
                idx for idx, chunk in enumerate(self._chunks) if matches_filter(chunk, filters)
            }
            if not allowed_indices:
                return []

        pool_k = max(candidate_k, top_k)
        bm25_hits = self._bm25.search(query, allowed_indices=allowed_indices, top_k=pool_k)
        query_vec = self._embedder.embed_query(query)
        dense_hits = self._dense.search(query_vec, allowed_indices=allowed_indices, top_k=pool_k)

        if not bm25_hits and not dense_hits:
            return []

        bm25_map: dict[int, tuple[int, float]] = {
            idx: (rank, score) for rank, (idx, score) in enumerate(bm25_hits, start=1)
        }
        dense_map: dict[int, tuple[int, float]] = {
            idx: (rank, score) for rank, (idx, score) in enumerate(dense_hits, start=1)
        }

        fused = reciprocal_rank_fusion(
            bm25_hits,
            dense_hits,
            k=rrf_k,
            bm25_weight=bm25_weight,
            dense_weight=dense_weight,
        )

        results: list[RetrievedChunk] = []
        for idx, rrf_score in fused[:top_k]:
            bm25_info = bm25_map.get(idx)
            dense_info = dense_map.get(idx)
            results.append(
                RetrievedChunk(
                    chunk=self._chunks[idx],
                    rrf_score=rrf_score,
                    bm25_score=bm25_info[1] if bm25_info else None,
                    bm25_rank=bm25_info[0] if bm25_info else None,
                    dense_score=dense_info[1] if dense_info else None,
                    dense_rank=dense_info[0] if dense_info else None,
                )
            )
        return results

    def lookup_cfr_section(self, section_id: str) -> list[RegulatoryChunk]:
        """Exact lookup for a 2 CFR Part 200 section or subsection."""
        parsed = normalize_cfr_section(section_id)
        if parsed is None:
            return []
        base, subsection = parsed
        matches = self._by_cfr_section.get(base.lower(), [])
        if subsection is None:
            return list(matches)
        sub_lower = subsection.lower()
        return [
            chunk
            for chunk in matches
            if (chunk.metadata.hierarchy.subsection or "").lower() == sub_lower
            or (chunk.metadata.hierarchy.subsection or "").lower().startswith(sub_lower)
        ]

    def lookup_ipeds_definition(
        self,
        variable_or_term: str,
        *,
        fiscal_year: int | None = None,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Look up an IPEDS variable code exactly first, then fall back to higher-ed hybrid search."""
        cleaned = variable_or_term.strip()
        if not cleaned:
            return []

        exact = self._by_variable_code.get(cleaned.lower(), [])
        if fiscal_year is not None:
            exact = [c for c in exact if c.metadata.fiscal_year == fiscal_year]
        if exact:
            return [
                RetrievedChunk(chunk=chunk, rrf_score=1.0, bm25_score=None, dense_score=None)
                for chunk in exact[:top_k]
            ]

        return self.search(
            cleaned,
            filters=MetadataFilter(module=CorpusModule.HIGHER_ED, fiscal_year=fiscal_year),
            top_k=top_k,
        )

    def resolve_cross_references(
        self,
        chunks: Sequence[RegulatoryChunk],
        *,
        max_refs: int = 4,
    ) -> list[tuple[str, RegulatoryChunk]]:
        """Resolve CFR cross-references declared in ``chunks`` without duplicating existing IDs."""
        if max_refs <= 0:
            return []
        seen_ids = {chunk.metadata.chunk_id for chunk in chunks}
        resolved: list[tuple[str, RegulatoryChunk]] = []

        for chunk in chunks:
            for ref_label in chunk.metadata.cross_references:
                if len(resolved) >= max_refs:
                    return resolved
                targets = self.lookup_cfr_section(ref_label)
                for target in targets:
                    if target.metadata.chunk_id in seen_ids:
                        continue
                    seen_ids.add(target.metadata.chunk_id)
                    resolved.append((ref_label, target))
                    break
        return resolved
