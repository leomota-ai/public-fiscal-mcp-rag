"""Hybrid retrieval package (BM25 + dense embeddings + RRF + strict metadata filters)."""

from public_fiscal_mcp.retrieval.bm25 import BM25Index, chunk_index_text, tokenize_regulatory
from public_fiscal_mcp.retrieval.embeddings import (
    DenseIndex,
    Embedder,
    HashingEmbedder,
    SentenceTransformerEmbedder,
)
from public_fiscal_mcp.retrieval.filters import (
    MetadataFilter,
    filter_to_dict,
    matches_filter,
    normalize_cfr_section,
)
from public_fiscal_mcp.retrieval.hybrid import (
    HybridRetriever,
    RetrievedChunk,
    load_corpus_chunks,
    reciprocal_rank_fusion,
)

__all__ = [
    "BM25Index",
    "DenseIndex",
    "Embedder",
    "HashingEmbedder",
    "HybridRetriever",
    "MetadataFilter",
    "RetrievedChunk",
    "SentenceTransformerEmbedder",
    "chunk_index_text",
    "filter_to_dict",
    "load_corpus_chunks",
    "matches_filter",
    "normalize_cfr_section",
    "reciprocal_rank_fusion",
    "tokenize_regulatory",
]
